"""Pre-cache the MoleculeNet datasets so training doesn't re-download them.

Also prints the split sizes and the label coverage per split, which is worth
looking at before training: Tox21 in particular has a large fraction of
unmeasured (molecule, assay) pairs.

Usage:
  python data/download_datasets.py                 # all four datasets
  python data/download_datasets.py --dataset tox21
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.dataset import DATASET_CONFIG, MoleculeDataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=list(DATASET_CONFIG), default=None,
                        help='Dataset to cache (default: all)')
    args = parser.parse_args()

    names = [args.dataset] if args.dataset else list(DATASET_CONFIG)
    failed = []

    for name in names:
        print(f'\n=== {name} ===')
        try:
            ds = MoleculeDataset(name)
            ds.load_splits()
            print(f'  task type : {ds.config["task_type"]}')
            print(f'  tasks     : {len(ds.config["tasks"])}')
            print(f'  split sizes: {ds.split_sizes}')
            for split, coverage in ds.label_coverage.items():
                missing = (1 - coverage) * 100
                print(f'  {split:5s} label coverage: {coverage * 100:.1f}% '
                      f'({missing:.1f}% of label slots unmeasured)')
            mean, std = ds.target_stats
            if std is not None:
                print(f'  targets z-scored by DeepChem: mean={mean}, std={std}')
        except Exception as exc:
            print(f'  FAILED: {type(exc).__name__}: {exc}')
            failed.append(name)

    if failed:
        print(f'\nFailed: {", ".join(failed)}')
        return 1
    print('\nAll datasets cached.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
