"""MoleculeDataset: load MoleculeNet datasets via DeepChem and convert to PyG."""
import os
import pickle
from pathlib import Path

try:
    import torch
    from torch_geometric.data import Data, Dataset as PyGDataset
    from torch.utils.data import DataLoader
    from torch_geometric.loader import DataLoader as PyGDataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import deepchem as dc
    DEEPCHEM_AVAILABLE = True
    DEEPCHEM_IMPORT_ERROR = None
except ImportError as exc:
    DEEPCHEM_AVAILABLE = False
    DEEPCHEM_IMPORT_ERROR = exc

from .mol_to_graph import smiles_to_graph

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


class MoleculeDataset:
    def __init__(self, name: str, cache: bool = True):
        if name not in DATASET_CONFIG:
            raise ValueError(f'Unknown dataset: {name}. Choose from {list(DATASET_CONFIG)}')
        self.name = name
        self.config = DATASET_CONFIG[name]
        self.cache = cache

    def get_loaders(self, batch_size: int = 32):
        if not DEEPCHEM_AVAILABLE:
            raise RuntimeError(
                'DeepChem could not be imported. Install/update it with '
                '`python -m pip install --upgrade --pre deepchem`. '
                f'Original error: {DEEPCHEM_IMPORT_ERROR}'
            ) from DEEPCHEM_IMPORT_ERROR
        if not TORCH_AVAILABLE:
            raise RuntimeError('PyTorch not installed')

        cache_path = CACHE_DIR / f'{self.name}.pkl'
        if self.cache and cache_path.exists():
            with open(cache_path, 'rb') as f:
                splits = pickle.load(f)
        else:
            splits = self._load_and_convert()
            if self.cache:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                with open(cache_path, 'wb') as f:
                    pickle.dump(splits, f)

        train_loader = PyGDataLoader(splits['train'], batch_size=batch_size, shuffle=True)
        val_loader   = PyGDataLoader(splits['val'],   batch_size=batch_size, shuffle=False)
        test_loader  = PyGDataLoader(splits['test'],  batch_size=batch_size, shuffle=False)
        return train_loader, val_loader, test_loader

    def _load_and_convert(self):
        import deepchem as dc
        loader_fn = getattr(dc.molnet, self.config['loader'])
        tasks, datasets, _ = loader_fn(
            featurizer='Raw',
            splitter='scaffold',
        )
        train_dc, val_dc, test_dc = datasets

        return {
            'train': self._convert_split(train_dc),
            'val':   self._convert_split(val_dc),
            'test':  self._convert_split(test_dc),
        }

    def _convert_split(self, dc_dataset):
        graphs = []
        for smiles, y, _ in zip(dc_dataset.ids, dc_dataset.y, dc_dataset.w):
            data = smiles_to_graph(smiles)
            if data is None:
                continue
            data.y = torch.tensor(y, dtype=torch.float).unsqueeze(0)
            graphs.append(data)
        return graphs
