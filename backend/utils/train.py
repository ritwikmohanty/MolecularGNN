"""Training loop for GNN models on MoleculeNet tasks.

Every run writes a JSON record to ``backend/experiments/runs/`` containing the
config, the git commit, the per-epoch validation curve and the final test
metric. No number should be quoted anywhere unless it traces back to one of
those files.
"""
from __future__ import annotations

import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    from torch.optim import Adam
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from sklearn.metrics import roc_auc_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

import numpy as np

from .dataset import DATASET_CONFIG
from .seeding import set_seed

CHECKPOINT_DIR = Path(__file__).parent.parent / 'checkpoints'
RUN_LOG_DIR = Path(__file__).parent.parent / 'experiments' / 'runs'


# --- metric helpers ---
def masked_loss(criterion, out, y, w):
    """Loss over measured labels only.

    Returns ``None`` when a batch has no measured label at all, so the caller
    can skip it instead of back-propagating a NaN (mean over an empty tensor).
    """
    mask = w > 0
    if mask.sum() == 0:
        return None
    return criterion(out[mask], y[mask])


def _rmse(preds: np.ndarray, targets: np.ndarray, weights: np.ndarray,
          target_mean=None, target_std=None) -> float:
    """RMSE over measured labels, in the dataset's original units.

    DeepChem z-scores regression targets, so both prediction and target are
    un-normalised first; otherwise the number is in standard deviations and
    calling it "log mol/L" is wrong.
    """
    if target_std is not None and target_mean is not None:
        std = np.asarray(target_std, dtype=np.float64).reshape(1, -1)
        mean = np.asarray(target_mean, dtype=np.float64).reshape(1, -1)
        preds = preds * std + mean
        targets = targets * std + mean

    mask = weights > 0
    if mask.sum() == 0:
        return float('nan')
    err = preds[mask] - targets[mask]
    return float(np.sqrt(np.mean(err ** 2)))


def _per_task_auc(preds: np.ndarray, targets: np.ndarray, weights: np.ndarray) -> list:
    """ROC-AUC per task over measured labels. Skips tasks with a single class."""
    if not SKLEARN_AVAILABLE:
        return []
    aucs = []
    for t in range(targets.shape[1]):
        mask = weights[:, t] > 0
        y_true = targets[mask, t]
        y_score = preds[mask, t]
        if y_true.size < 2 or np.unique(y_true).size < 2:
            continue
        try:
            aucs.append(float(roc_auc_score(y_true, y_score)))
        except ValueError:
            continue
    return aucs


def evaluate_split(model, loader, task_type: str, device: str,
                   target_mean=None, target_std=None, detailed: bool = False):
    """Mean ROC-AUC (classification) or RMSE (regression) over measured labels."""
    model.eval()
    preds, targets, weights = [], [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            y = batch.y.view(out.shape)
            w = batch.w.view(out.shape) if hasattr(batch, 'w') and batch.w is not None \
                else torch.ones_like(y)
            preds.append(out.detach().cpu())
            targets.append(y.detach().cpu())
            weights.append(w.detach().cpu())

    if not preds:
        return (float('nan'), {}) if detailed else float('nan')

    preds_np = torch.cat(preds, dim=0).numpy().astype(np.float64)
    targets_np = torch.cat(targets, dim=0).numpy().astype(np.float64)
    weights_np = torch.cat(weights, dim=0).numpy().astype(np.float64)

    if task_type == 'regression':
        metric = _rmse(preds_np, targets_np, weights_np, target_mean, target_std)
        extra = {'metric_name': 'RMSE'}
    else:
        aucs = _per_task_auc(preds_np, targets_np, weights_np)
        metric = float(np.mean(aucs)) if aucs else float('nan')
        extra = {
            'metric_name': 'ROC-AUC',
            'per_task_auc': [round(a, 4) for a in aucs],
            'tasks_scored': len(aucs),
            'labels_measured': int((weights_np > 0).sum()),
            'label_slots': int(weights_np.size),
        }

    return (metric, extra) if detailed else metric


def _is_better(new: float, best: float, task_type: str) -> bool:
    if np.isnan(new):
        return False
    if np.isnan(best):
        return True
    return new < best if task_type == 'regression' else new > best


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            cwd=Path(__file__).parent.parent.parent,
            capture_output=True, text=True, timeout=5, check=False,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _git_dirty() -> bool | None:
    try:
        out = subprocess.run(
            ['git', 'status', '--porcelain'],
            cwd=Path(__file__).parent.parent.parent,
            capture_output=True, text=True, timeout=5, check=False,
        )
        return bool(out.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None


# --- training ---
def _drop_bonds(edge_index, edge_attr, p: float):
    """DropEdge, applied to whole bonds rather than single directed edges.

    Edges are stored interleaved (bond k is columns 2k and 2k+1), so dropping a
    bond means dropping an adjacent pair. Dropping directed edges independently
    would leave one-way bonds the featuriser never produces.
    """
    num_edges = edge_index.shape[1]
    if p <= 0 or num_edges == 0:
        return edge_index, edge_attr
    num_bonds = num_edges // 2
    keep = torch.rand(num_bonds, device=edge_index.device) >= p
    if not bool(keep.any()):
        return edge_index, edge_attr
    keep = keep.repeat_interleave(2)
    return edge_index[:, keep], edge_attr[keep]


def train_model(
    model,
    dataset_name: str,
    epochs: int = 150,
    lr: float = 1e-3,
    batch_size: int = 32,
    device: str = 'auto',
    checkpoint_name: str | None = None,
    seed: int = 0,
    patience: int = 20,
    weight_decay: float = 1e-5,
    drop_edge: float = 0.0,
    log_runs: bool = True,
    verbose: bool = True,
) -> dict:
    """Train one model on one dataset with one seed. Returns a result record."""
    if not TORCH_AVAILABLE:
        raise RuntimeError('PyTorch not installed')

    from .dataset import MoleculeDataset

    set_seed(seed)

    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    config = DATASET_CONFIG[dataset_name]
    task_type = config['task_type']
    num_tasks = len(config['tasks'])

    ds = MoleculeDataset(dataset_name)
    train_loader, val_loader, test_loader = ds.get_loaders(batch_size, seed=seed)
    target_mean, target_std = ds.target_stats
    # A dataset-like object without descriptor statistics simply has none;
    # train_model is duck-typed over anything exposing get_loaders.
    descriptor_mean, descriptor_std = getattr(ds, 'descriptor_stats', (None, None))

    model = model.to(device)
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    criterion = nn.MSELoss() if task_type == 'regression' else nn.BCEWithLogitsLoss()

    model_name = checkpoint_name or model.__class__.__name__.lower()
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINT_DIR / f'{model_name}_{dataset_name}_seed{seed}.pt'

    best_val = float('nan')
    best_epoch = 0
    best_state = None
    patience_counter = 0
    history = []
    skipped_batches = 0
    started = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, n_batches = 0.0, 0

        for batch in train_loader:
            batch = batch.to(device)
            if drop_edge > 0:
                batch.edge_index, batch.edge_attr = _drop_bonds(
                    batch.edge_index, batch.edge_attr, drop_edge,
                )
            optimizer.zero_grad()
            out = model(batch)
            y = batch.y.view(out.shape)
            w = batch.w.view(out.shape) if hasattr(batch, 'w') and batch.w is not None \
                else torch.ones_like(y)

            loss = masked_loss(criterion, out, y, w)
            if loss is None:
                skipped_batches += 1
                continue

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        train_loss = total_loss / n_batches if n_batches else float('nan')
        val_metric = evaluate_split(
            model, val_loader, task_type, device, target_mean, target_std,
        )
        scheduler.step(val_metric if task_type == 'regression' else -val_metric)

        history.append({
            'epoch': epoch,
            'train_loss': round(train_loss, 6),
            'val_metric': round(float(val_metric), 6),
            'lr': optimizer.param_groups[0]['lr'],
        })

        if _is_better(val_metric, best_val, task_type):
            best_val = val_metric
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if verbose and epoch % 10 == 0:
            metric_name = 'RMSE' if task_type == 'regression' else 'AUC'
            print(f'Epoch {epoch:3d} | Loss: {train_loss:.4f} | Val {metric_name}: {val_metric:.4f}')

        if patience_counter >= patience:
            if verbose:
                print(f'Early stopping at epoch {epoch} (best epoch {best_epoch})')
            break

    # Restore the best weights before touching the test set, so the reported
    # test metric belongs to the checkpoint we actually keep.
    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.to(device)

    test_metric, test_extra = evaluate_split(
        model, test_loader, task_type, device, target_mean, target_std, detailed=True,
    )

    torch.save(
        {
            'state_dict': model.state_dict(),
            'model_name': model_name,
            'dataset': dataset_name,
            'task_type': task_type,
            'num_tasks': num_tasks,
            'seed': seed,
            'target_mean': None if target_mean is None else target_mean.tolist(),
            'target_std': None if target_std is None else target_std.tolist(),
            # smiles_to_graph attaches RAW descriptors; whatever serves this
            # checkpoint has to apply these before a forward pass, or the model
            # sees molecular weights in the hundreds where it was trained on
            # z-scores.
            'global_feat_dim': int(getattr(model, 'global_feat_dim', 0)),
            'descriptor_mean': None if descriptor_mean is None else descriptor_mean.reshape(-1).tolist(),
            'descriptor_std': None if descriptor_std is None else descriptor_std.reshape(-1).tolist(),
            'best_val_metric': float(best_val),
            'best_epoch': best_epoch,
        },
        ckpt_path,
    )

    record = {
        'model': model_name,
        'dataset': dataset_name,
        'seed': seed,
        'task_type': task_type,
        'metric_name': test_extra.get('metric_name'),
        'test_metric': None if np.isnan(test_metric) else round(float(test_metric), 6),
        'best_val_metric': None if np.isnan(best_val) else round(float(best_val), 6),
        'best_epoch': best_epoch,
        'epochs_ran': len(history),
        'config': {
            'epochs': epochs, 'lr': lr, 'batch_size': batch_size,
            'patience': patience, 'device': device,
            'weight_decay': weight_decay, 'drop_edge': drop_edge,
            'grad_clip': 1.0, 'split': 'scaffold',
        },
        'data': {
            'split_sizes': ds.split_sizes,
            'label_coverage': {k: round(v, 4) for k, v in ds.label_coverage.items()},
            'skipped_batches_no_labels': skipped_batches,
        },
        'params': int(sum(p.numel() for p in model.parameters())),
        'checkpoint': str(ckpt_path.relative_to(CHECKPOINT_DIR.parent)),
        'git_commit': _git_commit(),
        'git_dirty': _git_dirty(),
        'torch_version': torch.__version__,
        'platform': platform.platform(),
        'finished_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'wall_seconds': round(time.time() - started, 1),
        'history': history,
    }
    record.update({k: v for k, v in test_extra.items() if k != 'metric_name'})

    if log_runs:
        RUN_LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = RUN_LOG_DIR / f'{model_name}_{dataset_name}_seed{seed}.json'
        with open(log_path, 'w') as f:
            json.dump(record, f, indent=2)
        if verbose:
            print(f'Run log: {log_path}')

    if verbose:
        name = test_extra.get('metric_name', 'metric')
        print(f'Best val {name}: {best_val:.4f} (epoch {best_epoch}) | '
              f'Test {name}: {test_metric:.4f}')
        print(f'Checkpoint: {ckpt_path}')

    return record
