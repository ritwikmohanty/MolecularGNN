"""FastAPI backend for molecular property prediction."""
import os
import sys
import random
import numpy as np
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── optional ML imports ────────────────────────────────────────────────────────
try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

CHECKPOINT_DIR = Path(__file__).parent / 'checkpoints'

# ── dataset metadata ───────────────────────────────────────────────────────────
DATASET_CONFIG = {
    'esol': {
        'task_type': 'regression',
        'tasks': ['log_solubility'],
        'unit': 'log mol/L',
        'range': (-11, 2),
    },
    'bbbp': {
        'task_type': 'classification',
        'tasks': ['BBB_permeability'],
        'unit': 'probability',
        'range': (0, 1),
    },
    'tox21': {
        'task_type': 'classification',
        'tasks': ['NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD',
                  'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53'],
        'unit': 'probability',
        'range': (0, 1),
    },
    'hiv': {
        'task_type': 'classification',
        'tasks': ['HIV_active'],
        'unit': 'probability',
        'range': (0, 1),
    },
}

NODE_FEAT_DIM = 73
EDGE_FEAT_DIM = 10

# ── Pydantic models ────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    smiles: str
    model: str = 'proposed'
    dataset: str = 'esol'

class ValidateRequest(BaseModel):
    smiles: str

# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(title='MolecularGNN API', version='1.0.0')

app.add_middleware(
    CORSMiddleware,
    allow_origins=['http://localhost:5173', 'http://127.0.0.1:5173'],
    allow_methods=['*'],
    allow_headers=['*'],
)

# ── model cache ────────────────────────────────────────────────────────────────
_model_cache: dict = {}

def load_model(model_name: str, dataset: str):
    key = f'{model_name}_{dataset}'
    if key in _model_cache:
        return _model_cache[key]

    if not TORCH_AVAILABLE:
        return None

    ckpt_path = CHECKPOINT_DIR / f'{model_name}_{dataset}.pt'
    if not ckpt_path.exists():
        return None

    from models import MODEL_REGISTRY
    config = DATASET_CONFIG[dataset]
    num_tasks = len(config['tasks'])

    ModelClass = MODEL_REGISTRY.get(model_name)
    if ModelClass is None:
        return None

    try:
        if model_name in ('gcn', 'gat'):
            model = ModelClass(NODE_FEAT_DIM, num_tasks=num_tasks)
        else:
            model = ModelClass(NODE_FEAT_DIM, EDGE_FEAT_DIM, num_tasks=num_tasks)
        state = torch.load(ckpt_path, map_location='cpu')
        model.load_state_dict(state)
        model.eval()
        _model_cache[key] = model
        return model
    except Exception as e:
        print(f'Failed to load checkpoint {ckpt_path}: {e}')
        return None

# ── helpers ────────────────────────────────────────────────────────────────────
def mol_formula(mol) -> str:
    return rdMolDescriptors.CalcMolFormula(mol) if RDKIT_AVAILABLE else ''

def mol_weight(mol) -> float:
    return Descriptors.MolWt(mol) if RDKIT_AVAILABLE else 0.0

def bond_type_str(bond) -> str:
    from rdkit import Chem
    bt = bond.GetBondType()
    if bt == Chem.rdchem.BondType.SINGLE:   return 'single'
    if bt == Chem.rdchem.BondType.DOUBLE:   return 'double'
    if bt == Chem.rdchem.BondType.TRIPLE:   return 'triple'
    return 'aromatic'

def build_graph_json(mol, atom_importance: list, bond_importance: list) -> dict:
    nodes = []
    for i, atom in enumerate(mol.GetAtoms()):
        nodes.append({
            'id': atom.GetIdx(),
            'element': atom.GetSymbol(),
            'atomicNumber': atom.GetAtomicNum(),
            'isAromatic': bool(atom.GetIsAromatic()),
            'isInRing': bool(atom.IsInRing()),
            'formalCharge': atom.GetFormalCharge(),
            'importance': round(atom_importance[i] if i < len(atom_importance) else 0.5, 4),
        })
    edges = []
    for j, bond in enumerate(mol.GetBonds()):
        edges.append({
            'source': bond.GetBeginAtomIdx(),
            'target': bond.GetEndAtomIdx(),
            'bondType': bond_type_str(bond),
            'importance': round(bond_importance[j] if j < len(bond_importance) else 0.5, 4),
        })
    return {'nodes': nodes, 'edges': edges}

def mock_predictions(dataset: str) -> list:
    config = DATASET_CONFIG[dataset]
    rng = random.Random(42)
    preds = []
    for task in config['tasks']:
        lo, hi = config['range']
        mid = (lo + hi) / 2
        val = mid + rng.uniform(-0.3, 0.3) * (hi - lo)
        preds.append({
            'taskName': task,
            'value': round(val, 4),
            'unit': config['unit'],
            'confidence': round(rng.uniform(0.45, 0.70), 3),
        })
    return preds

def mock_importance(num_atoms: int, num_bonds: int):
    rng = np.random.default_rng(42)
    return rng.uniform(0.1, 0.9, num_atoms).tolist(), rng.uniform(0.1, 0.9, num_bonds).tolist()

# ── routes ─────────────────────────────────────────────────────────────────────
@app.post('/predict')
def predict(req: PredictRequest):
    if req.dataset not in DATASET_CONFIG:
        raise HTTPException(400, f'Unknown dataset: {req.dataset}')

    if not RDKIT_AVAILABLE:
        raise HTTPException(503, 'RDKit not installed. Run: pip install rdkit')

    from rdkit import Chem
    mol = Chem.MolFromSmiles(req.smiles)
    if mol is None:
        raise HTTPException(400, 'Invalid SMILES string')

    canonical = Chem.MolToSmiles(mol)
    formula   = mol_formula(mol)
    weight    = mol_weight(mol)
    num_atoms = mol.GetNumAtoms()
    num_bonds = mol.GetNumBonds()

    # Try ML prediction
    is_mock = True
    atom_imp, bond_imp = mock_importance(num_atoms, num_bonds)
    predictions = mock_predictions(req.dataset)

    if TORCH_AVAILABLE:
        model = load_model(req.model, req.dataset)
        if model is not None:
            try:
                from utils.mol_to_graph import smiles_to_graph
                from utils.explainer import attention_importance
                import torch

                data = smiles_to_graph(canonical)
                if data is not None:
                    data.batch = torch.zeros(data.x.shape[0], dtype=torch.long)
                    with torch.no_grad():
                        out = model(data)

                    config = DATASET_CONFIG[req.dataset]
                    task_type = config['task_type']
                    preds = []
                    raw = out.squeeze().tolist()
                    if not isinstance(raw, list):
                        raw = [raw]
                    for i, task in enumerate(config['tasks']):
                        val = raw[i] if i < len(raw) else 0.0
                        if task_type == 'classification':
                            val = float(torch.sigmoid(torch.tensor(val)).item())
                        preds.append({
                            'taskName': task,
                            'value': round(float(val), 4),
                            'unit': config['unit'],
                            'confidence': None,
                        })
                    predictions = preds
                    is_mock = False

                    imp = attention_importance(model, data, req.model)
                    atom_imp = imp['atom_importance']
                    bond_imp = imp['bond_importance']
            except Exception as e:
                print(f'Inference error: {e}')

    graph = build_graph_json(mol, atom_imp, bond_imp)

    return {
        'predictions': predictions,
        'graph': graph,
        'molFormula': formula,
        'molWeight': round(weight, 3),
        'canonicalSmiles': canonical,
        'isMock': is_mock,
    }


@app.post('/validate-smiles')
def validate_smiles(req: ValidateRequest):
    if not RDKIT_AVAILABLE:
        return {'valid': False, 'error': 'RDKit not installed'}

    from rdkit import Chem
    mol = Chem.MolFromSmiles(req.smiles)
    if mol is None:
        return {'valid': False, 'error': 'Invalid SMILES'}

    return {
        'valid': True,
        'canonicalSmiles': Chem.MolToSmiles(mol),
        'molFormula': mol_formula(mol),
        'molWeight': round(mol_weight(mol), 3),
    }


@app.get('/models')
def list_models():
    results = []
    for model_name in ['proposed', 'gcn', 'gat', 'mpnn']:
        for dataset in DATASET_CONFIG:
            ckpt = CHECKPOINT_DIR / f'{model_name}_{dataset}.pt'
            results.append({'model': model_name, 'dataset': dataset, 'available': ckpt.exists()})
    return results


@app.get('/examples')
def examples():
    return [
        {'name': 'Caffeine',     'smiles': 'Cn1cnc2c1c(=O)n(C)c(=O)n2C',                         'formula': 'C8H10N4O2'},
        {'name': 'Aspirin',      'smiles': 'CC(=O)Oc1ccccc1C(=O)O',                               'formula': 'C9H8O4'},
        {'name': 'Paracetamol',  'smiles': 'CC(=O)Nc1ccc(O)cc1',                                  'formula': 'C8H9NO2'},
        {'name': 'Ibuprofen',    'smiles': 'CC(C)Cc1ccc(cc1)C(C)C(=O)O',                          'formula': 'C13H18O2'},
        {'name': 'Dopamine',     'smiles': 'NCCc1ccc(O)c(O)c1',                                   'formula': 'C8H11NO2'},
        {'name': 'Serotonin',    'smiles': 'NCCc1c[nH]c2ccc(O)cc12',                              'formula': 'C10H12N2O'},
        {'name': 'Benzene',      'smiles': 'c1ccccc1',                                            'formula': 'C6H6'},
        {'name': 'Ethanol',      'smiles': 'CCO',                                                  'formula': 'C2H6O'},
        {'name': 'Penicillin G', 'smiles': 'CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O',        'formula': 'C16H18N2O4S'},
        {'name': 'Morphine',     'smiles': '[C@@H]1(O)=CC=C[C@H]2CC(=O)[C@@H]3OCC[C@@]4([C@H]3[C@H]12)N(CC4)C', 'formula': 'C17H19NO3'},
    ]


@app.get('/health')
def health():
    return {
        'status': 'ok',
        'rdkit': RDKIT_AVAILABLE,
        'torch': TORCH_AVAILABLE,
    }


if __name__ == '__main__':
    import uvicorn
    uvicorn.run('api:app', host='0.0.0.0', port=8000, reload=True)
