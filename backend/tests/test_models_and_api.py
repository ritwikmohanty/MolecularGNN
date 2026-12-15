"""Tests for model forward passes, explainability wiring and API metadata."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

torch = pytest.importorskip('torch')
pytest.importorskip('torch_geometric')
pytest.importorskip('rdkit')

from torch_geometric.loader import DataLoader  # noqa: E402

from utils.mol_to_graph import NODE_FEAT_DIM, EDGE_FEAT_DIM, smiles_to_graph  # noqa: E402
from utils.seeding import set_seed  # noqa: E402

SMILES = ['CCO', 'c1ccccc1', 'CC(=O)Oc1ccccc1C(=O)O', 'Cn1cnc2c1c(=O)n(C)c(=O)n2C']


def make_batch(num_tasks: int = 1):
    graphs = []
    for s in SMILES:
        g = smiles_to_graph(s)
        g.y = torch.zeros(1, num_tasks)
        g.w = torch.ones(1, num_tasks)
        graphs.append(g)
    return next(iter(DataLoader(graphs, batch_size=len(graphs))))


def build(model_name: str, num_tasks: int):
    from models import MODEL_REGISTRY

    ModelClass = MODEL_REGISTRY[model_name]
    if model_name in ('gcn', 'gat'):
        return ModelClass(NODE_FEAT_DIM, num_tasks=num_tasks)
    return ModelClass(NODE_FEAT_DIM, EDGE_FEAT_DIM, num_tasks=num_tasks)


@pytest.mark.parametrize('model_name', ['proposed', 'gcn', 'gat', 'mpnn'])
@pytest.mark.parametrize('num_tasks', [1, 12])
def test_forward_shape_and_finiteness(model_name, num_tasks):
    set_seed(0)
    model = build(model_name, num_tasks)
    batch = make_batch(num_tasks)
    out = model(batch)
    assert out.shape == (len(SMILES), num_tasks)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize('model_name', ['proposed', 'gcn', 'gat', 'mpnn'])
def test_batching_does_not_leak_between_graphs(model_name):
    """A graph's prediction must not depend on what else is in the batch."""
    set_seed(0)
    model = build(model_name, 1).eval()

    batch = make_batch(1)
    with torch.no_grad():
        batched = model(batch)

    alone = []
    for s in SMILES:
        g = smiles_to_graph(s)
        g.batch = torch.zeros(g.x.shape[0], dtype=torch.long)
        with torch.no_grad():
            alone.append(model(g))
    alone = torch.cat(alone, dim=0)

    assert torch.allclose(batched, alone, atol=1e-5)


def test_proposed_model_importance_shapes():
    set_seed(0)
    model = build('proposed', 1).eval()
    data = smiles_to_graph('CC(=O)Oc1ccccc1C(=O)O')
    data.batch = torch.zeros(data.x.shape[0], dtype=torch.long)

    atom_imp = model.get_atom_importance(data)
    edge_imp = model.get_edge_importance(data)

    assert len(atom_imp) == data.x.shape[0]
    assert len(edge_imp) == data.edge_index.shape[1]
    assert all(0.0 <= v <= 1.0 for v in atom_imp + edge_imp)


def test_bond_importance_is_not_constant():
    """Regression test: bond importance used to be hardcoded to 0.5."""
    from utils.explainer import attention_importance

    set_seed(0)
    model = build('proposed', 1).eval()
    data = smiles_to_graph('CC(=O)Oc1ccccc1C(=O)O')
    data.batch = torch.zeros(data.x.shape[0], dtype=torch.long)

    imp = attention_importance(model, data, 'proposed')
    bond_imp = imp['bond_importance']

    assert len(bond_imp) == data.edge_index.shape[1] // 2
    assert len(set(round(v, 6) for v in bond_imp)) > 1, 'bond importance is constant'


def test_gradient_saliency_for_baselines():
    from utils.explainer import attention_importance

    set_seed(0)
    model = build('gcn', 1).eval()
    data = smiles_to_graph('CC(=O)Oc1ccccc1C(=O)O')
    data.batch = torch.zeros(data.x.shape[0], dtype=torch.long)

    imp = attention_importance(model, data, 'gcn')
    assert len(imp['atom_importance']) == data.x.shape[0]
    assert len(imp['bond_importance']) == data.edge_index.shape[1] // 2


# --- API ---
def test_all_example_smiles_parse_and_match_their_formula():
    """A bad example SMILES makes /predict return 400 when a user clicks it."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    import api

    for ex in api.examples():
        mol = Chem.MolFromSmiles(ex['smiles'])
        assert mol is not None, f'{ex["name"]} has an invalid SMILES: {ex["smiles"]}'
        formula = rdMolDescriptors.CalcMolFormula(mol).rstrip('+-')
        assert formula == ex['formula'], (
            f'{ex["name"]}: formula is {formula}, listed as {ex["formula"]}'
        )


def test_mock_predictions_are_stable_per_molecule_and_vary_across_molecules():
    import api

    a1 = api.mock_predictions('esol', 'CCO')
    a2 = api.mock_predictions('esol', 'CCO')
    b = api.mock_predictions('esol', 'c1ccccc1')

    assert a1 == a2, 'same molecule should give a stable placeholder'
    assert a1 != b, 'different molecules should not give identical placeholders'
    # Demo mode must not invent a confidence number.
    assert all(p['confidence'] is None for p in a1)


def test_mock_predictions_cover_every_task():
    import api

    preds = api.mock_predictions('tox21', 'CCO')
    assert len(preds) == len(api.DATASET_CONFIG['tox21']['tasks'])


def test_api_normalises_descriptors_with_checkpoint_statistics():
    """Serving must z-score raw descriptors, or a descriptor model sees garbage.

    smiles_to_graph attaches descriptors in natural units (MolWt in the
    hundreds). Training normalises them in the dataset layer, which serving
    never touches, so the API has to apply the checkpoint's statistics itself.
    """
    pytest.importorskip('rdkit')
    torch = pytest.importorskip('torch')

    from api import apply_descriptor_norm
    from utils.mol_to_graph import smiles_to_graph

    data = smiles_to_graph('CN1C=NC2=C1C(=O)N(C)C(=O)N2C')  # caffeine
    raw = data.u.clone()
    assert raw[0, 0] > 100, 'MolWt should start in natural units'

    meta = {
        'descriptor_mean': raw[0].tolist(),
        'descriptor_std': [1.0] * raw.shape[1],
    }
    apply_descriptor_norm(data, meta)
    # Normalising a value by its own mean must land on zero.
    assert torch.allclose(data.u, torch.zeros_like(data.u), atol=1e-4)


def test_api_descriptor_norm_is_a_noop_for_graph_only_checkpoints():
    pytest.importorskip('rdkit')
    torch = pytest.importorskip('torch')

    from api import apply_descriptor_norm
    from utils.mol_to_graph import smiles_to_graph

    data = smiles_to_graph('CCO')
    before = data.u.clone()
    apply_descriptor_norm(data, {})                       # legacy checkpoint
    apply_descriptor_norm(data, {'descriptor_mean': None, 'descriptor_std': None})
    assert torch.allclose(data.u, before)
