"""Evaluation utilities: load a checkpoint and score it on the test split."""
from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from .dataset import DATASET_CONFIG
from .train import evaluate_split, CHECKPOINT_DIR


def load_checkpoint(model, checkpoint_path, device: str = 'cpu') -> dict:
    """Load a checkpoint into `model`. Returns the checkpoint metadata.

    Handles both the current format (a dict with `state_dict` plus metadata) and
    the older format (a bare state_dict), so old checkpoints still load.
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError('PyTorch not installed')

    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)

    if isinstance(payload, dict) and 'state_dict' in payload:
        meta = {k: v for k, v in payload.items() if k != 'state_dict'}
        model.load_state_dict(payload['state_dict'])
    else:
        meta = {}
        model.load_state_dict(payload)

    model.eval()
    return meta


def find_checkpoints(model_name: str, dataset_name: str) -> list[Path]:
    """All checkpoints for a model/dataset pair, newest naming first."""
    seeded = sorted(CHECKPOINT_DIR.glob(f'{model_name}_{dataset_name}_seed*.pt'))
    legacy = CHECKPOINT_DIR / f'{model_name}_{dataset_name}.pt'
    if legacy.exists():
        seeded.append(legacy)
    return seeded


def evaluate_all(dataset_name: str, device: str = 'auto') -> dict:
    """Score every available checkpoint for a dataset on its test split."""
    if not TORCH_AVAILABLE:
        raise RuntimeError('PyTorch not installed')

    from models import MODEL_REGISTRY
    from .dataset import MoleculeDataset
    from .mol_to_graph import NODE_FEAT_DIM, EDGE_FEAT_DIM

    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    config = DATASET_CONFIG[dataset_name]
    num_tasks = len(config['tasks'])
    task_type = config['task_type']

    ds = MoleculeDataset(dataset_name)
    _, _, test_loader = ds.get_loaders()
    target_mean, target_std = ds.target_stats

    results: dict = {}
    for model_name, ModelClass in MODEL_REGISTRY.items():
        checkpoints = find_checkpoints(model_name, dataset_name)
        if not checkpoints:
            results[model_name] = {'error': 'No checkpoint found'}
            continue

        per_seed = []
        for ckpt in checkpoints:
            if model_name in ('gcn', 'gat'):
                model = ModelClass(NODE_FEAT_DIM, num_tasks=num_tasks)
            else:
                model = ModelClass(NODE_FEAT_DIM, EDGE_FEAT_DIM, num_tasks=num_tasks)

            meta = load_checkpoint(model, ckpt, device)
            model = model.to(device)
            metric, extra = evaluate_split(
                model, test_loader, task_type, device,
                target_mean, target_std, detailed=True,
            )
            per_seed.append({
                'checkpoint': ckpt.name,
                'seed': meta.get('seed'),
                extra.get('metric_name', 'metric'): round(float(metric), 4),
            })

        metric_name = 'RMSE' if task_type == 'regression' else 'ROC-AUC'
        values = [
            v[metric_name] for v in per_seed
            if metric_name in v and not np.isnan(v[metric_name])
        ]
        results[model_name] = {
            'runs': per_seed,
            f'mean_{metric_name}': round(float(np.mean(values)), 4) if values else None,
            f'std_{metric_name}': round(float(np.std(values, ddof=1)), 4)
            if len(values) > 1 else None,
            'n_seeds': len(values),
        }

    print(f'\n=== {dataset_name.upper()} test results ===')
    for model_name, r in results.items():
        print(f'  {model_name:12s}: {r}')
    return results
