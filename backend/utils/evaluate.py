"""Evaluation utilities: load checkpoint and compute metrics across all models."""
from pathlib import Path
import numpy as np

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

from .dataset import DATASET_CONFIG
from .train import evaluate_split, CHECKPOINT_DIR


def load_checkpoint(model, checkpoint_path: str, device: str = 'cpu'):
    if not TORCH_AVAILABLE:
        raise RuntimeError('PyTorch not installed')
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def evaluate_all(dataset_name: str, device: str = 'auto'):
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

    results = {}
    for model_name, ModelClass in MODEL_REGISTRY.items():
        ckpt = CHECKPOINT_DIR / f'{model_name}_{dataset_name}.pt'
        if not ckpt.exists():
            results[model_name] = {'error': 'No checkpoint found'}
            continue

        if model_name in ('gcn', 'gat'):
            model = ModelClass(NODE_FEAT_DIM, num_tasks=num_tasks)
        elif model_name == 'mpnn':
            model = ModelClass(NODE_FEAT_DIM, EDGE_FEAT_DIM, num_tasks=num_tasks)
        else:
            model = ModelClass(NODE_FEAT_DIM, EDGE_FEAT_DIM, num_tasks=num_tasks)

        load_checkpoint(model, ckpt, device)
        model = model.to(device)
        metric = evaluate_split(model, test_loader, task_type, device)
        metric_name = 'RMSE' if task_type == 'regression' else 'ROC-AUC'
        results[model_name] = {metric_name: round(metric, 4)}

    print(f'\n=== {dataset_name.upper()} Test Results ===')
    for model_name, r in results.items():
        print(f'  {model_name:12s}: {r}')
    return results
