"""Tests for featurisation, masking and metrics.

Run from the backend directory:  python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

torch = pytest.importorskip('torch')
pytest.importorskip('torch_geometric')
pytest.importorskip('rdkit')

from utils.mol_to_graph import (  # noqa: E402
    NODE_FEAT_DIM, EDGE_FEAT_DIM, smiles_to_graph, atom_features, bond_features,
)
from utils.train import masked_loss, _rmse, _per_task_auc  # noqa: E402
from utils.seeding import set_seed  # noqa: E402
from utils.explainer import directed_to_bond, normalize  # noqa: E402


# --- featurisation ---
def test_feature_dims_match_declared_constants():
    """The declared dims are used to size every model's input layer."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles('CC(=O)Oc1ccccc1C(=O)O')  # aspirin
    for atom in mol.GetAtoms():
        assert len(atom_features(atom)) == NODE_FEAT_DIM
    for bond in mol.GetBonds():
        assert len(bond_features(bond)) == EDGE_FEAT_DIM


def test_graph_shapes_and_bidirectional_edges():
    data = smiles_to_graph('CCO')
    assert data.x.shape == (3, NODE_FEAT_DIM)
    # 2 bonds, stored in both directions.
    assert data.edge_index.shape == (2, 4)
    assert data.edge_attr.shape == (4, EDGE_FEAT_DIM)


def test_edges_are_interleaved_per_bond():
    """explainer.directed_to_bond relies on edges 2k / 2k+1 being one bond."""
    data = smiles_to_graph('CCO')
    src, dst = data.edge_index
    num_bonds = data.edge_index.shape[1] // 2
    for k in range(num_bonds):
        assert src[2 * k] == dst[2 * k + 1]
        assert dst[2 * k] == src[2 * k + 1]
        # Both directions of one bond carry identical bond features.
        assert torch.equal(data.edge_attr[2 * k], data.edge_attr[2 * k + 1])


def test_invalid_smiles_returns_none():
    assert smiles_to_graph('not_a_molecule') is None
    assert smiles_to_graph('C(C)(C)(C)(C)C') is None  # 5-valent carbon


def test_single_atom_molecule_has_no_edges():
    data = smiles_to_graph('O')  # water
    assert data.x.shape[0] == 1
    assert data.edge_index.shape == (2, 0)
    assert data.edge_attr.shape == (0, EDGE_FEAT_DIM)


# --- label masking: the Tox21 bug ---
def test_masked_loss_ignores_unmeasured_labels():
    """A missing label (w=0, y=0) must not be trained as a negative."""
    criterion = torch.nn.BCEWithLogitsLoss()

    out = torch.tensor([[0.0, 5.0]])          # task 2 predicts a strong positive
    y = torch.tensor([[1.0, 0.0]])            # task 2's "0" is a *missing* label
    w_all = torch.tensor([[1.0, 1.0]])        # buggy behaviour: treat it as real
    w_masked = torch.tensor([[1.0, 0.0]])     # correct: exclude it

    loss_buggy = masked_loss(criterion, out, y, w_all)
    loss_fixed = masked_loss(criterion, out, y, w_masked)

    # Scoring the unmeasured label as a wrong negative inflates the loss a lot.
    assert loss_buggy.item() > loss_fixed.item()
    # And the masked loss must equal the loss on the measured label alone.
    expected = criterion(out[:, :1], y[:, :1])
    assert loss_fixed.item() == pytest.approx(expected.item(), rel=1e-6)


def test_masked_loss_returns_none_when_batch_has_no_labels():
    """Returning None lets the caller skip instead of back-propagating NaN."""
    criterion = torch.nn.BCEWithLogitsLoss()
    out = torch.tensor([[0.3, 0.7]])
    y = torch.zeros(1, 2)
    w = torch.zeros(1, 2)

    assert masked_loss(criterion, out, y, w) is None
    # Confirm the thing we are avoiding: the unmasked loss really is NaN.
    assert torch.isnan(criterion(out[w > 0], y[w > 0]))


def test_per_task_auc_excludes_unmeasured_labels():
    preds = np.array([[0.9], [0.8], [0.1], [0.2]])
    targets = np.array([[1.0], [1.0], [0.0], [0.0]])

    all_measured = np.ones((4, 1))
    assert _per_task_auc(preds, targets, all_measured) == [1.0]

    # Flip the last row to "unmeasured". It must be dropped, not scored.
    partly = np.array([[1.0], [1.0], [1.0], [0.0]])
    assert _per_task_auc(preds, targets, partly) == [1.0]

    # A task with one class left after masking is skipped, not scored as 0.5.
    one_class = np.array([[1.0], [1.0], [0.0], [0.0]])
    assert _per_task_auc(preds[:2], targets[:2], one_class[:2]) == []


def test_per_task_auc_scores_each_task_separately():
    preds = np.array([[0.9, 0.1], [0.1, 0.9]])
    targets = np.array([[1.0, 1.0], [0.0, 0.0]])
    weights = np.ones((2, 2))
    aucs = _per_task_auc(preds, targets, weights)
    assert aucs == [1.0, 0.0]  # second task is perfectly anti-correlated


# --- regression metric units ---
def test_rmse_is_reported_in_original_units():
    """DeepChem z-scores y; RMSE on z-scores is in std devs, not log mol/L."""
    preds = np.array([[0.0], [1.0]])
    targets = np.array([[1.0], [1.0]])
    weights = np.ones((2, 1))

    # In normalised space the error is 1.0 on one of two samples.
    assert _rmse(preds, targets, weights) == pytest.approx(np.sqrt(0.5))

    # Un-normalised with std=2, the same error is twice as large.
    scaled = _rmse(preds, targets, weights,
                   target_mean=np.array([0.5]), target_std=np.array([2.0]))
    assert scaled == pytest.approx(2.0 * np.sqrt(0.5))


def test_rmse_ignores_unmeasured_labels():
    preds = np.array([[0.0], [99.0]])
    targets = np.array([[0.0], [0.0]])
    weights = np.array([[1.0], [0.0]])
    assert _rmse(preds, targets, weights) == pytest.approx(0.0)


# --- reproducibility ---
def test_set_seed_makes_init_reproducible():
    set_seed(123)
    a = torch.randn(8)
    n_a = np.random.rand(4)

    set_seed(123)
    b = torch.randn(8)
    n_b = np.random.rand(4)

    assert torch.equal(a, b)
    assert np.array_equal(n_a, n_b)


def test_different_seeds_give_different_init():
    set_seed(0)
    a = torch.randn(8)
    set_seed(1)
    b = torch.randn(8)
    assert not torch.equal(a, b)


# --- explainer helpers ---
def test_directed_to_bond_averages_interleaved_pairs():
    assert directed_to_bond([0.0, 1.0, 0.4, 0.6]) == pytest.approx([0.5, 0.5])
    assert directed_to_bond([]) == []


def test_normalize_handles_constant_and_empty_input():
    assert normalize([]) == []
    assert normalize([2.0, 2.0, 2.0]) == [0.5, 0.5, 0.5]
    assert normalize([0.0, 5.0, 10.0]) == pytest.approx([0.0, 0.5, 1.0])


# --- global descriptors ---


def test_descriptors_have_expected_values_and_width():
    pytest.importorskip('rdkit')
    from utils.mol_to_graph import (
        DESCRIPTOR_NAMES, GLOBAL_FEAT_DIM, smiles_to_graph,
    )
    pytest.importorskip('torch')

    assert GLOBAL_FEAT_DIM == len(DESCRIPTOR_NAMES) == 10

    data = smiles_to_graph('CN1C=NC2=C1C(=O)N(C)C(=O)N2C')  # caffeine
    assert tuple(data.u.shape) == (1, GLOBAL_FEAT_DIM)

    values = dict(zip(DESCRIPTOR_NAMES, data.u[0].tolist()))
    assert values['MolWt'] == pytest.approx(194.19, abs=0.1)
    assert values['HeavyAtomCount'] == 14
    assert values['NumAromaticRings'] == 2
    assert values['NumHDonors'] == 0


def test_descriptors_stay_with_their_graph_through_batching():
    """Batching must not shuffle a molecule's descriptors onto another molecule."""
    pytest.importorskip('rdkit')
    torch = pytest.importorskip('torch')
    from torch_geometric.data import Batch

    from utils.mol_to_graph import smiles_to_graph

    smiles = ['CCO', 'c1ccccc1', 'CN1C=NC2=C1C(=O)N(C)C(=O)N2C', 'CC(=O)O']
    graphs = [smiles_to_graph(s) for s in smiles]
    batch = Batch.from_data_list(graphs)

    assert tuple(batch.u.shape) == (len(smiles), 10)
    for i, g in enumerate(graphs):
        assert torch.allclose(batch.u[i], g.u[0])


def test_descriptor_stats_come_from_the_training_split_only():
    torch = pytest.importorskip('torch')
    from utils.dataset import _descriptor_stats

    class FakeGraph:
        def __init__(self, vals):
            self.u = torch.tensor([vals], dtype=torch.float)

    train = [FakeGraph([1.0, 5.0]), FakeGraph([3.0, 5.0])]
    mean, std = _descriptor_stats(train)

    assert mean[0, 0] == pytest.approx(2.0)
    # The second column is constant, so its std is forced to 1 rather than 0;
    # dividing by a zero std would make every normalised value nan.
    assert std[0, 1] == pytest.approx(1.0)
    assert torch.isfinite((train[0].u - mean) / std).all()
