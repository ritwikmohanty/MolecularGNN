"""Training loop for GNN models on MoleculeNet tasks."""
import os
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

CHECKPOINT_DIR = Path(__file__).parent.parent / 'checkpoints'


def train_model(
    model,
    dataset_name: str,
    epochs: int = 150,
    lr: float = 1e-3,
    batch_size: int = 32,
    device: str = 'auto',
    checkpoint_name: str | None = None,
):
    if not TORCH_AVAILABLE:
        raise RuntimeError('PyTorch not installed')

    from .dataset import MoleculeDataset

    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    config = DATASET_CONFIG[dataset_name]
    task_type = config['task_type']
    num_tasks = len(config['tasks'])

    ds = MoleculeDataset(dataset_name)
    train_loader, val_loader, test_loader = ds.get_loaders(batch_size)

    model = model.to(device)
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    criterion = nn.MSELoss() if task_type == 'regression' else nn.BCEWithLogitsLoss()

    best_val = float('inf') if task_type == 'regression' else -float('inf')
    patience_counter = 0
    patience = 20

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    model_name = checkpoint_name or model.__class__.__name__.lower()
    ckpt_path = CHECKPOINT_DIR / f'{model_name}_{dataset_name}.pt'

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch)
            y = batch.y.view(out.shape)

            if task_type != 'regression':
                mask = ~torch.isnan(y)
                loss = criterion(out[mask], y[mask])
            else:
                loss = criterion(out, y)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        val_metric = evaluate_split(model, val_loader, task_type, device)
        scheduler.step(val_metric if task_type == 'regression' else -val_metric)

        improved = (val_metric < best_val) if task_type == 'regression' else (val_metric > best_val)
        if improved:
            best_val = val_metric
            torch.save(model.state_dict(), ckpt_path)
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 10 == 0:
            metric_name = 'RMSE' if task_type == 'regression' else 'AUC'
            print(f'Epoch {epoch:3d} | Loss: {total_loss/len(train_loader):.4f} | Val {metric_name}: {val_metric:.4f}')

        if patience_counter >= patience:
            print(f'Early stopping at epoch {epoch}')
            break

    print(f'Best val metric: {best_val:.4f} — checkpoint saved to {ckpt_path}')
    return ckpt_path


def evaluate_split(model, loader, task_type: str, device: str) -> float:
    import torch
    model.eval()
    preds, targets = [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            preds.append(out.cpu())
            targets.append(batch.y.cpu())

    preds = torch.cat(preds, dim=0).numpy()
    targets = torch.cat(targets, dim=0).numpy()

    if task_type == 'regression':
        mask = ~np.isnan(targets.ravel())
        rmse = np.sqrt(np.mean((preds.ravel()[mask] - targets.ravel()[mask]) ** 2))
        return rmse
    else:
        if not SKLEARN_AVAILABLE:
            return 0.5
        aucs = []
        for t in range(targets.shape[-1] if targets.ndim > 1 else 1):
            y_true = targets[:, t] if targets.ndim > 1 else targets.ravel()
            y_score = preds[:, t] if preds.ndim > 1 else preds.ravel()
            mask = ~np.isnan(y_true)
            if mask.sum() < 2 or len(np.unique(y_true[mask])) < 2:
                continue
            try:
                from sklearn.metrics import roc_auc_score
                aucs.append(roc_auc_score(y_true[mask], y_score[mask]))
            except Exception:
                pass
        return float(np.mean(aucs)) if aucs else 0.5
