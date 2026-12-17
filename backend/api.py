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

# --- optional ML imports ---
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

# Training writes to backend/checkpoints/ (gitignored). A deployment points this at
# the committed seed-0 set instead: CHECKPOINT_DIR=serving_checkpoints.
_ckpt_env = os.environ.get('CHECKPOINT_DIR')
CHECKPOINT_DIR = (Path(__file__).parent / _ckpt_env) if _ckpt_env else Path(__file__).parent / 'checkpoints'

# --- dataset metadata ---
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

# --- Pydantic models ---
class PredictRequest(BaseModel):
    smiles: str
    model: str = 'proposed'
    dataset: str = 'esol'

class ValidateRequest(BaseModel):
    smiles: str

# --- FastAPI app ---
app = FastAPI(title='MolecularGNN API', version='1.0.0')

# Comma-separated list of allowed browser origins, e.g. your Vercel URL.
# Unset means any origin, which is fine for local development.
ALLOWED_ORIGINS = [o.strip().rstrip('/') for o in os.environ.get('ALLOWED_ORIGINS', '*').split(',') if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    # Vercel preview deployments get a fresh subdomain each time.
    allow_origin_regex=os.environ.get('ALLOWED_ORIGIN_REGEX') or None,
    allow_methods=['*'],
    allow_headers=['*'],
)

# --- model cache ---
_model_cache: dict = {}

def find_checkpoint(model_name: str, dataset: str):
    """Newest-format checkpoint for a model/dataset, else the legacy filename."""
    seeded = sorted(CHECKPOINT_DIR.glob(f'{model_name}_{dataset}_seed*.pt'))
    if seeded:
        return seeded[0]
    legacy = CHECKPOINT_DIR / f'{model_name}_{dataset}.pt'
    return legacy if legacy.exists() else None


def load_model(model_name: str, dataset: str):
    """Returns (model, metadata) or (None, {}) if no usable checkpoint exists."""
    key = f'{model_name}_{dataset}'
    if key in _model_cache:
        return _model_cache[key]

    if not TORCH_AVAILABLE:
        return None, {}

    ckpt_path = find_checkpoint(model_name, dataset)
    if ckpt_path is None:
        return None, {}

    from models import MODEL_REGISTRY
    config = DATASET_CONFIG[dataset]
    num_tasks = len(config['tasks'])

    ModelClass = MODEL_REGISTRY.get(model_name)
    if ModelClass is None:
        return None, {}

    try:
        payload = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        meta = {k: v for k, v in payload.items() if k != 'state_dict'} \
            if isinstance(payload, dict) and 'state_dict' in payload else {}

        # A checkpoint trained with --descriptors has a wider head, so the model
        # has to be rebuilt the same way before its weights will load.
        gfd = int(meta.get('global_feat_dim') or 0)
        kwargs = {'num_tasks': num_tasks}
        if gfd:
            kwargs['global_feat_dim'] = gfd
        if model_name in ('gcn', 'gat'):
            model = ModelClass(NODE_FEAT_DIM, **kwargs)
        else:
            model = ModelClass(NODE_FEAT_DIM, EDGE_FEAT_DIM, **kwargs)

        if isinstance(payload, dict) and 'state_dict' in payload:
            model.load_state_dict(payload['state_dict'])
        else:
            meta = {}
            model.load_state_dict(payload)

        model.eval()
        _model_cache[key] = (model, meta)
        return model, meta
    except Exception as e:
        print(f'Failed to load checkpoint {ckpt_path}: {e}')
        return None, {}

# --- helpers ---
def apply_descriptor_norm(data, meta: dict) -> None:
    """Z-score the raw descriptors on `data` using the checkpoint's statistics.

    smiles_to_graph attaches descriptors in their natural units; the dataset
    layer normalises them during training. Serving skips that layer, so without
    this the model would see a molecular weight of 194 where it was trained on
    a z-score near zero, and the prediction would be nonsense. The statistics
    are the training split's, carried in the checkpoint.
    """
    mean = meta.get('descriptor_mean')
    std = meta.get('descriptor_std')
    if mean is None or std is None or getattr(data, 'u', None) is None:
        return
    import torch

    mean_t = torch.tensor(mean, dtype=torch.float).view(1, -1)
    std_t = torch.tensor(std, dtype=torch.float).view(1, -1)
    data.u = (data.u - mean_t) / std_t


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

def depiction_coords(mol) -> list:
    """2D depiction coordinates (RDKit units, ~1.5 per bond), one (x, y) per atom.

    Computed on a copy so the caller's molecule, and its atom order, are untouched.
    Returns an empty list if depiction fails; the client then lays the graph out itself.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import rdDepictor
        m = Chem.Mol(mol)
        rdDepictor.SetPreferCoordGen(True)
        rdDepictor.Compute2DCoords(m)
        conf = m.GetConformer()
        return [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y) for i in range(m.GetNumAtoms())]
    except Exception:
        return []

def kekule_orders(mol) -> list:
    """Bond order per bond (1, 2 or 3) in a Kekule form, for drawing aromatic rings
    the way chemists do. The reported bondType stays 'aromatic'; this is display only."""
    try:
        from rdkit import Chem
        m = Chem.Mol(mol)
        Chem.Kekulize(m, clearAromaticFlags=True)
        return [int(b.GetBondTypeAsDouble()) for b in m.GetBonds()]
    except Exception:
        return []

def build_graph_json(mol, atom_importance: list, bond_importance: list) -> dict:
    coords = depiction_coords(mol)
    orders = kekule_orders(mol)
    nodes = []
    for i, atom in enumerate(mol.GetAtoms()):
        pos = {'x': round(coords[i][0], 3), 'y': round(coords[i][1], 3)} if i < len(coords) else {}
        nodes.append({
            **pos,
            'id': atom.GetIdx(),
            'element': atom.GetSymbol(),
            'atomicNumber': atom.GetAtomicNum(),
            'isAromatic': bool(atom.GetIsAromatic()),
            'isInRing': bool(atom.IsInRing()),
            'formalCharge': atom.GetFormalCharge(),
            'numHs': atom.GetTotalNumHs(),
            'importance': round(atom_importance[i] if i < len(atom_importance) else 0.5, 4),
        })
    edges = []
    for j, bond in enumerate(mol.GetBonds()):
        edges.append({
            'source': bond.GetBeginAtomIdx(),
            'target': bond.GetEndAtomIdx(),
            'bondType': bond_type_str(bond),
            **({'order': orders[j]} if j < len(orders) else {}),
            'importance': round(bond_importance[j] if j < len(bond_importance) else 0.5, 4),
        })
    return {'nodes': nodes, 'edges': edges}

def mock_predictions(dataset: str, smiles: str = '') -> list:
    """Placeholder numbers for demo mode. These are NOT predictions.

    Seeded by the SMILES so a molecule gives a stable placeholder, but nothing
    here reflects chemistry. Responses carry `isMock: true`; the frontend is
    responsible for labelling them as demo values.
    """
    config = DATASET_CONFIG[dataset]
    rng = random.Random(f'{dataset}:{smiles}')
    preds = []
    for task in config['tasks']:
        lo, hi = config['range']
        mid = (lo + hi) / 2
        val = mid + rng.uniform(-0.3, 0.3) * (hi - lo)
        preds.append({
            'taskName': task,
            'value': round(val, 4),
            'unit': config['unit'],
            # No trained model, so there is no confidence to report.
            'confidence': None,
        })
    return preds

def mock_importance(num_atoms: int, num_bonds: int, smiles: str = ''):
    """Placeholder importance values for demo mode. Not derived from any model."""
    seed = int.from_bytes(smiles.encode('utf-8')[:8].ljust(8, b'\0'), 'little')
    rng = np.random.default_rng(seed)
    return rng.uniform(0.1, 0.9, num_atoms).tolist(), rng.uniform(0.1, 0.9, num_bonds).tolist()

# --- routes ---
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

    # Re-parse the canonical SMILES and use *that* molecule from here on.
    # The graph tensor is built from the canonical string, so the returned
    # node/edge lists must use the same atom ordering or the importance
    # scores get attached to the wrong atoms.
    mol = Chem.MolFromSmiles(canonical) or mol

    formula   = mol_formula(mol)
    weight    = mol_weight(mol)
    num_atoms = mol.GetNumAtoms()
    num_bonds = mol.GetNumBonds()

    # Try ML prediction
    is_mock = True
    atom_imp, bond_imp = mock_importance(num_atoms, num_bonds, canonical)
    predictions = mock_predictions(req.dataset, canonical)

    if TORCH_AVAILABLE:
        model, meta = load_model(req.model, req.dataset)
        if model is not None:
            try:
                from utils.mol_to_graph import smiles_to_graph
                from utils.explainer import attention_importance
                import torch

                data = smiles_to_graph(canonical)
                if data is not None:
                    data.batch = torch.zeros(data.x.shape[0], dtype=torch.long)
                    apply_descriptor_norm(data, meta)
                    with torch.no_grad():
                        out = model(data)

                    config = DATASET_CONFIG[req.dataset]
                    task_type = config['task_type']

                    # Regression targets were z-scored during training, so the
                    # raw head output is in standard deviations. Invert that
                    # before reporting a value in the dataset's stated unit.
                    target_mean = meta.get('target_mean')
                    target_std = meta.get('target_std')

                    preds = []
                    raw = out.reshape(-1).tolist()
                    for i, task in enumerate(config['tasks']):
                        val = raw[i] if i < len(raw) else 0.0
                        if task_type == 'classification':
                            val = float(torch.sigmoid(torch.tensor(val)).item())
                        elif target_std is not None and target_mean is not None:
                            idx = min(i, len(target_std) - 1)
                            val = float(val) * float(target_std[idx]) + float(target_mean[idx])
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
            ckpt = find_checkpoint(model_name, dataset)
            results.append({
                'model': model_name,
                'dataset': dataset,
                'available': ckpt is not None,
                'checkpoint': ckpt.name if ckpt is not None else None,
            })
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
        # Previous Morphine SMILES was invalid (RDKit returned None), so picking
        # this example returned HTTP 400. Verified: parses to C17H19NO3.
        {'name': 'Morphine',     'smiles': 'CN1CC[C@]23c4c5ccc(O)c4O[C@H]2[C@@H](O)C=C[C@H]3[C@H]1C5', 'formula': 'C17H19NO3'},
    ]


@app.get('/')
def root():
    return {'service': 'MolecularGNN API', 'docs': '/docs', 'health': '/health'}


@app.get('/health')
def health():
    checkpoints = sorted(p.name for p in CHECKPOINT_DIR.glob('*.pt')) \
        if CHECKPOINT_DIR.exists() else []
    return {
        'status': 'ok',
        'rdkit': RDKIT_AVAILABLE,
        'torch': TORCH_AVAILABLE,
        'checkpoints': checkpoints,
        # With no checkpoint the API answers with clearly-flagged placeholder
        # values (isMock: true), not predictions.
        'mode': 'inference' if checkpoints else 'demo (mock values)',
    }


if __name__ == '__main__':
    import uvicorn
    uvicorn.run('api:app', host='0.0.0.0', port=8000, reload=True)
