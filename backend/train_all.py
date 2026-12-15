"""Master training script. Trains models on datasets across one or more seeds.

Usage:
  python train_all.py                                      # everything, seeds 0 1 2
  python train_all.py --dataset esol                       # all models on ESOL
  python train_all.py --model proposed --dataset bbbp
  python train_all.py --model proposed --dataset esol --seeds 0 1 2 --epochs 200
  python train_all.py --model proposed --dataset esol --seeds 0 --epochs 3  # smoke test

Each (model, dataset, seed) writes a JSON record to backend/experiments/runs/.
Aggregate them into a table with:  python aggregate_results.py
"""
import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from utils.mol_to_graph import NODE_FEAT_DIM, EDGE_FEAT_DIM, GLOBAL_FEAT_DIM
from utils.dataset import DATASET_CONFIG
from utils.train import train_model
from utils.seeding import set_seed

ALL_MODELS = ['proposed', 'gcn', 'gat', 'mpnn']
ALL_DATASETS = list(DATASET_CONFIG.keys())
DEFAULT_SEEDS = [0, 1, 2]


def build_model(model_name: str, dataset: str, hidden: int = 128,
                dropout: float | None = None, head_dropout: float | None = None,
                descriptors: bool = False):
    from models import MODEL_REGISTRY

    config = DATASET_CONFIG[dataset]
    num_tasks = len(config['tasks'])
    ModelClass = MODEL_REGISTRY[model_name]
    kwargs = {'num_tasks': num_tasks, 'hidden_channels': hidden}
    # Only the proposed model exposes dropout; baselines keep their own defaults
    # so a tuned run of one model never silently changes another.
    if model_name == 'proposed':
        if dropout is not None:
            kwargs['dropout'] = dropout
        if head_dropout is not None:
            kwargs['head_dropout'] = head_dropout
    if descriptors:
        kwargs['global_feat_dim'] = GLOBAL_FEAT_DIM
    if model_name in ('gcn', 'gat'):
        return ModelClass(NODE_FEAT_DIM, **kwargs)
    return ModelClass(NODE_FEAT_DIM, EDGE_FEAT_DIM, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', choices=ALL_MODELS, default=None,
                        help='Model to train (default: all)')
    parser.add_argument('--dataset', choices=ALL_DATASETS, default=None,
                        help='Dataset to train on (default: all)')
    parser.add_argument('--seeds', type=int, nargs='+', default=DEFAULT_SEEDS,
                        help=f'Seeds to run (default: {DEFAULT_SEEDS})')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--hidden', type=int, default=128,
                        help='Hidden width (default: 128)')
    parser.add_argument('--dropout', type=float, default=None,
                        help='Dropout between conv layers (proposed model only)')
    parser.add_argument('--head-dropout', type=float, default=None,
                        help='Dropout in the prediction head (proposed model only)')
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    parser.add_argument('--drop-edge', type=float, default=0.0,
                        help='Fraction of bonds dropped each training step')
    parser.add_argument('--descriptors', action='store_true',
                        help='Concatenate RDKit global descriptors to the pooled '
                             'graph vector (proposed model only)')
    parser.add_argument('--tag', default=None,
                        help='Suffix for checkpoint and run-log names, so a tuned '
                             'sweep does not overwrite the untuned one')
    parser.add_argument('--keep-going', action='store_true',
                        help='Continue to the next run if one crashes')
    args = parser.parse_args()

    models_to_train = [args.model] if args.model else ALL_MODELS
    datasets_to_train = [args.dataset] if args.dataset else ALL_DATASETS

    runs = [(d, m, s) for d in datasets_to_train for m in models_to_train for s in args.seeds]
    print(f'Training {len(runs)} runs '
          f'({len(models_to_train)} models x {len(datasets_to_train)} datasets '
          f'x {len(args.seeds)} seeds)\n')

    completed, failed = [], []
    for dataset, model_name, seed in runs:
        print(f'\n{"=" * 60}')
        print(f'  Model: {model_name}   Dataset: {dataset}   Seed: {seed}')
        print(f'{"=" * 60}')
        try:
            # Seed before construction so weight init is reproducible too.
            set_seed(seed)
            model = build_model(model_name, dataset, hidden=args.hidden,
                                dropout=args.dropout, head_dropout=args.head_dropout,
                                descriptors=args.descriptors)
            record = train_model(
                model=model,
                dataset_name=dataset,
                epochs=args.epochs,
                lr=args.lr,
                batch_size=args.batch,
                device=args.device,
                checkpoint_name=f'{model_name}-{args.tag}' if args.tag else model_name,
                seed=seed,
                patience=args.patience,
                weight_decay=args.weight_decay,
                drop_edge=args.drop_edge,
            )
            completed.append(record)
        except Exception:
            traceback.print_exc()
            failed.append((model_name, dataset, seed))
            if not args.keep_going:
                print('\nAborting. Re-run with --keep-going to skip failures.')
                break

    print(f'\n{"=" * 60}')
    print(f'Completed {len(completed)} run(s); {len(failed)} failed.')
    for model_name, dataset, seed in failed:
        print(f'  FAILED: {model_name} / {dataset} / seed {seed}')
    if completed:
        print('\nAggregate with:  python aggregate_results.py')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
