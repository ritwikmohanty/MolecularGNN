"""Regularisation grid for EdgeAwareAttentiveGNN.

The proposed model has the largest validation/test gap of the four architectures
and stops improving earliest, which looks like overfitting. This script tests
whether regularisation closes that gap.

Selection is on VALIDATION only. Test numbers are carried along for reporting
and never used to choose a config. Nothing here writes to experiments/runs/, so
a grid can be run without disturbing the benchmark table.

    python experiments/regularisation_grid.py esol
    python experiments/regularisation_grid.py bbbp --seeds 0 1 2

Results as of the last run are in experiments/REGULARISATION.md.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.proposed_gnn import EdgeAwareAttentiveGNN          # noqa: E402
from utils.dataset import DATASET_CONFIG                        # noqa: E402
from utils.mol_to_graph import NODE_FEAT_DIM, EDGE_FEAT_DIM     # noqa: E402
from utils.seeding import set_seed                              # noqa: E402
from utils.train import train_model                             # noqa: E402

# name, hidden, dropout, head_dropout, weight_decay, drop_edge
GRID = [
    ('baseline',     128, 0.1, 0.2, 1e-5, 0.0),
    ('wd',           128, 0.1, 0.2, 1e-3, 0.0),
    ('drop',         128, 0.3, 0.4, 1e-5, 0.0),
    ('drop+wd',      128, 0.3, 0.4, 1e-3, 0.0),
    ('drop+wd+edge', 128, 0.3, 0.4, 1e-3, 0.2),
    ('small',         64, 0.3, 0.4, 1e-3, 0.0),
    ('small+edge',    64, 0.3, 0.4, 1e-3, 0.2),
    ('heavy',         64, 0.5, 0.5, 1e-3, 0.2),
]


def run(dataset: str, seeds: list[int]) -> dict:
    num_tasks = len(DATASET_CONFIG[dataset]['tasks'])
    higher_better = DATASET_CONFIG[dataset]['task_type'] != 'regression'
    results = []

    for name, hidden, dp, hdp, wd, de in GRID:
        vals, tests, epochs = [], [], []
        started = time.time()
        for seed in seeds:
            # Seed before construction, as train_all.py does, so weight init is
            # reproducible and identical across configs of the same width.
            # Without this the grid silently compares different initialisations.
            set_seed(seed)
            model = EdgeAwareAttentiveGNN(
                NODE_FEAT_DIM, EDGE_FEAT_DIM, hidden_channels=hidden,
                num_tasks=num_tasks, dropout=dp, head_dropout=hdp,
            )
            record = train_model(
                model, dataset, seed=seed, weight_decay=wd, drop_edge=de,
                log_runs=False, verbose=False,
            )
            vals.append(record['best_val_metric'])
            tests.append(record['test_metric'])
            epochs.append(record['best_epoch'])

        mean_val = sum(vals) / len(vals)
        mean_test = sum(tests) / len(tests)
        mean_epoch = sum(epochs) / len(epochs)
        gap = (mean_val - mean_test) if higher_better else (mean_test - mean_val)
        results.append({
            'name': name, 'hidden': hidden, 'dropout': dp, 'head_dropout': hdp,
            'weight_decay': wd, 'drop_edge': de, 'val': mean_val,
            'test': mean_test, 'gap': gap, 'best_epoch': mean_epoch,
        })
        print(f'{name:14s} h={hidden:3d} dp={dp} wd={wd:g} de={de}  '
              f'val={mean_val:.4f} test={mean_test:.4f} gap={gap:+.4f} '
              f'ep={mean_epoch:.0f}  [{time.time() - started:.0f}s]', flush=True)

    best = (max if higher_better else min)(results, key=lambda r: r['val'])
    print(f'\nBest on validation: {best["name"]} '
          f'(val={best["val"]:.4f}, its test={best["test"]:.4f})')
    return {'dataset': dataset, 'seeds': seeds, 'results': results, 'best': best}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=list(DATASET_CONFIG))
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--out', default=None, help='Write results as JSON here')
    args = parser.parse_args()

    summary = run(args.dataset, args.seeds)
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2) + '\n')
        print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
