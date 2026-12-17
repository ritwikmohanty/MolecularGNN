"""MoleculeDataset: load MoleculeNet datasets via DeepChem and convert to PyG.

Two things here are easy to get wrong and both change reported numbers:

1. **Label weights.** DeepChem encodes a *missing* label as ``y=0`` with
   ``w=0``. Tox21 is ~17% missing, so a loader that keeps ``y`` and throws away
   ``w`` trains every unknown label as a confident negative. We keep ``w`` and
   mask on it in both the loss and the metrics.

2. **Target normalisation.** For regression tasks DeepChem applies a
   ``NormalizationTransformer`` to ``y`` by default. Training on those z-scored
   targets is fine, but an RMSE computed against them is in standard deviations,
   not log mol/L. We record the mean/std so the metric can be reported in the
   dataset's real units.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

try:
    import torch
    from torch_geometric.loader import DataLoader as PyGDataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import deepchem as dc  # noqa: F401  (presence check only)
    DEEPCHEM_AVAILABLE = True
    DEEPCHEM_IMPORT_ERROR = None
except ImportError as exc:
    DEEPCHEM_AVAILABLE = False
    DEEPCHEM_IMPORT_ERROR = exc

from .mol_to_graph import smiles_to_graph
from .seeding import seeded_generator

DATASET_CONFIG = {
    'esol': {
        'loader': 'load_delaney',
        'task_type': 'regression',
        'tasks': ['log_solubility'],
        'unit': 'log mol/L',
    },
    'bbbp': {
        'loader': 'load_bbbp',
        'task_type': 'classification',
        'tasks': ['BBB_permeability'],
        'unit': 'probability',
    },
    'tox21': {
        'loader': 'load_tox21',
        'task_type': 'classification',
        'tasks': ['NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD',
                  'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53'],
        'unit': 'probability',
    },
    'hiv': {
        'loader': 'load_hiv',
        'task_type': 'classification',
        'tasks': ['HIV_active'],
        'unit': 'probability',
    },
}

CACHE_DIR = Path(__file__).parent.parent / 'data' / 'cache'

# Bump when featurisation or the cached payload shape changes, so an old pickle
# is never silently reused against new code.
CACHE_VERSION = 3  # bumped when descriptors (data.u) were added


class MoleculeDataset:
    """Loads a MoleculeNet split and converts it to PyG graphs.

    The scaffold splitter in DeepChem is deterministic: it sorts molecules by
    Bemis-Murcko scaffold frequency, so the train/val/test partition is the same
    on every run regardless of seed. Seeds here vary model initialisation and
    batch order only, not the split.
    """

    def __init__(self, name: str, cache: bool = True):
        if name not in DATASET_CONFIG:
            raise ValueError(f'Unknown dataset: {name}. Choose from {list(DATASET_CONFIG)}')
        self.name = name
        self.config = DATASET_CONFIG[name]
        self.cache = cache
        self.target_mean: np.ndarray | None = None
        self.target_std: np.ndarray | None = None
        self.split_sizes: dict[str, int] = {}
        self.label_coverage: dict[str, float] = {}
        self.descriptor_mean: np.ndarray | None = None
        self.descriptor_std: np.ndarray | None = None

    # --- public API ---
    def get_loaders(self, batch_size: int = 32, seed: int = 0):
        splits = self.load_splits()

        generator = seeded_generator(seed)
        train_loader = PyGDataLoader(
            splits['train'], batch_size=batch_size, shuffle=True, generator=generator,
        )
        val_loader = PyGDataLoader(splits['val'], batch_size=batch_size, shuffle=False)
        test_loader = PyGDataLoader(splits['test'], batch_size=batch_size, shuffle=False)
        return train_loader, val_loader, test_loader

    def load_splits(self) -> dict:
        # DeepChem is only needed to build the cache from scratch; a cached
        # payload carries the featurised splits, so training from one works
        # without it. The guard therefore lives in `_load_and_convert`.
        if not TORCH_AVAILABLE:
            raise RuntimeError('PyTorch not installed')

        cache_path = CACHE_DIR / f'{self.name}_v{CACHE_VERSION}.pkl'
        payload = None
        if self.cache and cache_path.exists():
            with open(cache_path, 'rb') as f:
                payload = pickle.load(f)

        if payload is None:
            payload = self._load_and_convert()
            if self.cache:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                with open(cache_path, 'wb') as f:
                    pickle.dump(payload, f)

        self.target_mean = payload.get('target_mean')
        self.target_std = payload.get('target_std')
        self.descriptor_mean = payload.get('descriptor_mean')
        self.descriptor_std = payload.get('descriptor_std')
        self.split_sizes = {k: len(payload['splits'][k]) for k in ('train', 'val', 'test')}
        self.label_coverage = payload.get('label_coverage', {})
        return payload['splits']

    @property
    def target_stats(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """(mean, std) used to z-score regression targets, or (None, None)."""
        return self.target_mean, self.target_std

    @property
    def descriptor_stats(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """(mean, std) used to z-score the global descriptors.

        Computed on the training split alone. Using all three splits would leak
        test-set statistics into training, which on a scaffold split is exactly
        the leak the split exists to prevent.
        """
        return self.descriptor_mean, self.descriptor_std

    # --- internals ---
    def _load_and_convert(self) -> dict:
        if not DEEPCHEM_AVAILABLE:
            raise RuntimeError(
                f'No cached {self.name} split (v{CACHE_VERSION}) and DeepChem '
                'could not be imported to build one. Install/update it with '
                '`python -m pip install --upgrade --pre deepchem`. '
                f'Original error: {DEEPCHEM_IMPORT_ERROR}'
            ) from DEEPCHEM_IMPORT_ERROR

        import deepchem as dc

        loader_fn = getattr(dc.molnet, self.config['loader'])
        _tasks, datasets, transformers = loader_fn(
            featurizer='Raw',
            splitter='scaffold',
        )
        train_dc, val_dc, test_dc = datasets

        target_mean, target_std = _extract_normalisation(transformers)

        splits = {
            'train': self._convert_split(train_dc),
            'val': self._convert_split(val_dc),
            'test': self._convert_split(test_dc),
        }

        coverage = {
            name: _label_coverage(graphs) for name, graphs in splits.items()
        }

        # Descriptor statistics come from the training split only, then the same
        # numbers normalise all three splits and anything the API is handed later.
        desc_mean, desc_std = _descriptor_stats(splits['train'])
        for graphs in splits.values():
            for g in graphs:
                g.u = (g.u - desc_mean) / desc_std

        return {
            'splits': splits,
            'target_mean': target_mean,
            'target_std': target_std,
            'descriptor_mean': desc_mean.numpy(),
            'descriptor_std': desc_std.numpy(),
            'label_coverage': coverage,
            'cache_version': CACHE_VERSION,
        }

    def _convert_split(self, dc_dataset) -> list:
        graphs = []
        for smiles, y, w in zip(dc_dataset.ids, dc_dataset.y, dc_dataset.w):
            data = smiles_to_graph(smiles)
            if data is None:
                continue
            # A molecule with no bonds gives an empty edge_index; message passing
            # over it is a no-op and NNConv chokes on the empty edge_attr.
            if data.edge_index.shape[1] == 0:
                continue
            data.y = torch.tensor(np.asarray(y, dtype=np.float32)).reshape(1, -1)
            # w > 0 marks a label that was actually measured.
            data.w = torch.tensor(np.asarray(w, dtype=np.float32)).reshape(1, -1)
            graphs.append(data)
        return graphs


def _descriptor_stats(train_graphs) -> tuple:
    """Mean and std of the global descriptors over the training split."""
    stacked = torch.cat([g.u for g in train_graphs], dim=0)  # [N, D]
    mean = stacked.mean(dim=0, keepdim=True)
    std = stacked.std(dim=0, keepdim=True)
    # A descriptor that is constant across the training set carries no signal;
    # dividing by its zero std would produce nan, so leave it at zero instead.
    std[std < 1e-6] = 1.0
    return mean, std


def _extract_normalisation(transformers) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Pull y mean/std out of DeepChem's NormalizationTransformer, if present."""
    for t in transformers or []:
        if not getattr(t, 'transform_y', False):
            continue
        mean = getattr(t, 'y_means', None)
        std = getattr(t, 'y_stds', None)
        if mean is None or std is None:
            continue
        return (
            np.asarray(mean, dtype=np.float64).ravel(),
            np.asarray(std, dtype=np.float64).ravel(),
        )
    return None, None


def _label_coverage(graphs) -> float:
    """Fraction of (molecule, task) label slots that were actually measured."""
    if not graphs:
        return 0.0
    total = 0
    observed = 0
    for g in graphs:
        w = g.w.numpy()
        total += w.size
        observed += int((w > 0).sum())
    return observed / total if total else 0.0
