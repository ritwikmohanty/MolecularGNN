"""End-to-end test of the training loop against a synthetic dataset.

MoleculeDataset is stubbed out so this runs without DeepChem, which keeps the
training pipeline testable in CI. What it checks is the plumbing that the real
benchmark numbers depend on: masked loss, best-checkpoint restore, the test
metric, and the run log.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

torch = pytest.importorskip('torch')
pytest.importorskip('torch_geometric')
pytest.importorskip('rdkit')

from torch_geometric.loader import DataLoader  # noqa: E402

from utils import train as train_mod  # noqa: E402
from utils.mol_to_graph import NODE_FEAT_DIM, EDGE_FEAT_DIM, smiles_to_graph  # noqa: E402
from utils.seeding import set_seed  # noqa: E402

SMILES = ['CCO', 'c1ccccc1', 'CC(=O)Oc1ccccc1C(=O)O', 'CC(C)Cc1ccc(cc1)C(C)C(=O)O',
          'NCCc1ccc(O)c(O)c1', 'CC(=O)Nc1ccc(O)cc1', 'CCN', 'CCC']


class FakeDataset:
    """Stand-in for MoleculeDataset with controllable labels and weights."""

    def __init__(self, name, cache=True, num_tasks=1, task_type='regression',
                 missing_frac=0.0, target_mean=None, target_std=None):
        self.name = name
        self.num_tasks = num_tasks
        self.task_type = task_type
        self.missing_frac = missing_frac
        self.target_mean = target_mean
        self.target_std = target_std
        self.split_sizes = {}
        self.label_coverage = {}

    def _graphs(self, rng):
        graphs = []
        for s in SMILES:
            g = smiles_to_graph(s)
            if self.task_type == 'regression':
                y = rng.normal(size=(1, self.num_tasks)).astype('float32')
            else:
                y = rng.integers(0, 2, size=(1, self.num_tasks)).astype('float32')
            w = (rng.random((1, self.num_tasks)) >= self.missing_frac).astype('float32')
            g.y = torch.from_numpy(y)
            g.w = torch.from_numpy(w)
            graphs.append(g)
        return graphs

    def get_loaders(self, batch_size=32, seed=0):
        rng = np.random.default_rng(seed)
        splits = {k: self._graphs(rng) for k in ('train', 'val', 'test')}
        self.split_sizes = {k: len(v) for k, v in splits.items()}
        self.label_coverage = {
            k: float(np.mean([(g.w > 0).float().mean().item() for g in v]))
            for k, v in splits.items()
        }
        return (
            DataLoader(splits['train'], batch_size=batch_size, shuffle=True),
            DataLoader(splits['val'], batch_size=batch_size),
            DataLoader(splits['test'], batch_size=batch_size),
        )

    @property
    def target_stats(self):
        return self.target_mean, self.target_std


@pytest.fixture
def isolated_dirs(tmp_path, monkeypatch):
    """Redirect checkpoints and run logs into a temp dir."""
    monkeypatch.setattr(train_mod, 'CHECKPOINT_DIR', tmp_path / 'checkpoints')
    monkeypatch.setattr(train_mod, 'RUN_LOG_DIR', tmp_path / 'runs')
    return tmp_path


def patch_dataset(monkeypatch, **kwargs):
    import utils.dataset as dataset_mod

    def factory(name, cache=True):
        return FakeDataset(name, cache, **kwargs)

    monkeypatch.setattr(dataset_mod, 'MoleculeDataset', factory)


def build_proposed(num_tasks):
    from models import MODEL_REGISTRY
    return MODEL_REGISTRY['proposed'](NODE_FEAT_DIM, EDGE_FEAT_DIM, num_tasks=num_tasks)


def test_regression_run_writes_log_and_checkpoint(isolated_dirs, monkeypatch):
    patch_dataset(monkeypatch, num_tasks=1, task_type='regression')
    set_seed(0)

    record = train_mod.train_model(
        build_proposed(1), 'esol', epochs=3, batch_size=4, device='cpu',
        checkpoint_name='proposed', seed=0, patience=5, verbose=False,
    )

    assert record['metric_name'] == 'RMSE'
    assert record['test_metric'] is not None
    assert record['seed'] == 0
    assert record['epochs_ran'] == 3
    assert 1 <= record['best_epoch'] <= 3
    assert len(record['history']) == 3
    assert record['params'] > 0

    ckpt = isolated_dirs / 'checkpoints' / 'proposed_esol_seed0.pt'
    assert ckpt.exists()
    payload = torch.load(ckpt, map_location='cpu', weights_only=True)
    assert 'state_dict' in payload and payload['seed'] == 0

    log = isolated_dirs / 'runs' / 'proposed_esol_seed0.json'
    assert log.exists()
    logged = json.loads(log.read_text())
    assert logged['test_metric'] == record['test_metric']
    # A reported number has to be traceable to the code that produced it.
    assert 'git_commit' in logged and 'config' in logged


def test_checkpoint_holds_best_epoch_not_last(isolated_dirs, monkeypatch):
    """The saved weights must be the best-val epoch, not whatever ran last."""
    patch_dataset(monkeypatch, num_tasks=1, task_type='regression')
    set_seed(0)

    record = train_mod.train_model(
        build_proposed(1), 'esol', epochs=6, batch_size=4, device='cpu',
        checkpoint_name='proposed', seed=0, patience=99, verbose=False,
    )

    best_from_history = min(h['val_metric'] for h in record['history'])
    assert record['best_val_metric'] == pytest.approx(best_from_history, rel=1e-6)

    payload = torch.load(
        isolated_dirs / 'checkpoints' / 'proposed_esol_seed0.pt',
        map_location='cpu', weights_only=True,
    )
    assert payload['best_epoch'] == record['best_epoch']

    # Re-scoring the restored checkpoint must reproduce the logged val metric.
    model = build_proposed(1)
    model.load_state_dict(payload['state_dict'])
    _, val_loader, _ = FakeDataset('esol', num_tasks=1).get_loaders(4, seed=0)
    rescored = train_mod.evaluate_split(model, val_loader, 'regression', 'cpu')
    assert rescored == pytest.approx(record['best_val_metric'], rel=1e-4)


def test_classification_run_reports_label_coverage(isolated_dirs, monkeypatch):
    """A multi-task run with missing labels must score only measured ones."""
    patch_dataset(monkeypatch, num_tasks=12, task_type='classification',
                  missing_frac=0.4)
    set_seed(0)

    record = train_mod.train_model(
        build_proposed(12), 'tox21', epochs=2, batch_size=4, device='cpu',
        checkpoint_name='proposed', seed=0, patience=5, verbose=False,
    )

    assert record['metric_name'] == 'ROC-AUC'
    assert record['labels_measured'] < record['label_slots'], 'labels should be missing'
    # Only tasks that had two classes among measured labels get an AUC.
    assert record['tasks_scored'] <= 12
    assert len(record['per_task_auc']) == record['tasks_scored']
    assert all(0.0 <= a <= 1.0 for a in record['per_task_auc'])
    coverage = record['data']['label_coverage']
    assert 0.0 < coverage['train'] < 1.0


def test_run_with_no_measured_labels_skips_batches(isolated_dirs, monkeypatch):
    """All-missing labels must not produce NaN losses; batches are skipped."""
    patch_dataset(monkeypatch, num_tasks=4, task_type='classification',
                  missing_frac=1.0)
    set_seed(0)

    record = train_mod.train_model(
        build_proposed(4), 'tox21', epochs=2, batch_size=4, device='cpu',
        checkpoint_name='proposed', seed=0, patience=5, verbose=False,
    )

    assert record['data']['skipped_batches_no_labels'] > 0
    assert record['labels_measured'] == 0
    # No measured label anywhere means no scoreable task, not a fake 0.5.
    assert record['tasks_scored'] == 0


def test_same_seed_reproduces_same_result(isolated_dirs, monkeypatch):
    patch_dataset(monkeypatch, num_tasks=1, task_type='regression')

    results = []
    for _ in range(2):
        set_seed(7)
        results.append(train_mod.train_model(
            build_proposed(1), 'esol', epochs=3, batch_size=4, device='cpu',
            checkpoint_name='proposed', seed=7, patience=5,
            verbose=False, log_runs=False,
        )['test_metric'])

    assert results[0] == pytest.approx(results[1], rel=1e-9), \
        'same seed must give the same test metric'


def test_regression_metric_respects_target_normalisation(isolated_dirs, monkeypatch):
    """RMSE must scale with the stored std, so it lands in the real unit."""
    plain = FakeDataset('esol', num_tasks=1, task_type='regression')
    _, _, test_loader = plain.get_loaders(4, seed=0)

    set_seed(0)
    model = build_proposed(1).eval()

    raw = train_mod.evaluate_split(model, test_loader, 'regression', 'cpu')
    scaled = train_mod.evaluate_split(
        model, test_loader, 'regression', 'cpu',
        target_mean=np.array([0.0]), target_std=np.array([3.0]),
    )
    assert scaled == pytest.approx(3.0 * raw, rel=1e-6)


# --- DropEdge -----------------------------------------------------------


def test_drop_bonds_keeps_both_directions_of_a_bond():
    """Edges are interleaved pairs; dropping must take both halves or neither."""
    torch = pytest.importorskip('torch')
    from utils.train import _drop_bonds

    # Three bonds, stored as six directed edges in interleaved order.
    edge_index = torch.tensor([[0, 1, 1, 2, 2, 3],
                               [1, 0, 2, 1, 3, 2]])
    edge_attr = torch.zeros(6, 10)

    torch.manual_seed(0)
    for _ in range(20):
        ei, ea = _drop_bonds(edge_index, edge_attr, 0.5)
        assert ei.shape[1] % 2 == 0, 'an odd edge count means a one-way bond'
        assert ea.shape[0] == ei.shape[1]
        for i in range(0, ei.shape[1], 2):
            assert ei[0, i] == ei[1, i + 1]
            assert ei[1, i] == ei[0, i + 1]


def test_drop_bonds_is_a_noop_at_zero_and_never_empties_the_graph():
    torch = pytest.importorskip('torch')
    from utils.train import _drop_bonds

    edge_index = torch.tensor([[0, 1], [1, 0]])
    edge_attr = torch.zeros(2, 10)

    ei, ea = _drop_bonds(edge_index, edge_attr, 0.0)
    assert torch.equal(ei, edge_index) and torch.equal(ea, edge_attr)

    # p=1 would strip every edge; the guard keeps the graph connected instead.
    ei, ea = _drop_bonds(edge_index, edge_attr, 1.0)
    assert ei.shape[1] == 2

    # An edgeless graph must survive untouched.
    empty = torch.zeros(2, 0, dtype=torch.long)
    ei, ea = _drop_bonds(empty, torch.zeros(0, 10), 0.5)
    assert ei.shape[1] == 0
