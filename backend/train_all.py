"""Master training script. Trains all models on all (or specified) datasets.

Usage:
  python train_all.py                                # all models + all datasets
  python train_all.py --dataset esol                 # all models on ESOL only
  python train_all.py --model proposed --dataset bbbp
  python train_all.py --model proposed --dataset esol --epochs 200
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from utils.mol_to_graph import NODE_FEAT_DIM, EDGE_FEAT_DIM
from utils.dataset import DATASET_CONFIG
from utils.train import train_model

ALL_MODELS = ['proposed', 'gcn', 'gat', 'mpnn']
ALL_DATASETS = list(DATASET_CONFIG.keys())


def build_model(model_name: str, dataset: str):
    from models import MODEL_REGISTRY
    config = DATASET_CONFIG[dataset]
    num_tasks = len(config['tasks'])
    ModelClass = MODEL_REGISTRY[model_name]
    if model_name in ('gcn', 'gat'):
        return ModelClass(NODE_FEAT_DIM, num_tasks=num_tasks)
    else:
        return ModelClass(NODE_FEAT_DIM, EDGE_FEAT_DIM, num_tasks=num_tasks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',   choices=ALL_MODELS,   default=None, help='Model to train (default: all)')
    parser.add_argument('--dataset', choices=ALL_DATASETS, default=None, help='Dataset to train on (default: all)')
    parser.add_argument('--epochs',  type=int, default=150)
    parser.add_argument('--lr',      type=float, default=1e-3)
    parser.add_argument('--batch',   type=int, default=32)
    args = parser.parse_args()

    models_to_train   = [args.model]   if args.model   else ALL_MODELS
    datasets_to_train = [args.dataset] if args.dataset else ALL_DATASETS

    total = len(models_to_train) * len(datasets_to_train)
    print(f'Training {total} model-dataset combinations...\n')

    for dataset in datasets_to_train:
        for model_name in models_to_train:
            print(f'\n{"="*60}')
            print(f'  Model: {model_name}   Dataset: {dataset}')
            print(f'{"="*60}')
            model = build_model(model_name, dataset)
            ckpt = train_model(
                model=model,
                dataset_name=dataset,
                epochs=args.epochs,
                lr=args.lr,
                batch_size=args.batch,
                checkpoint_name=model_name,
            )
            print(f'  Saved: {ckpt}')

    print('\nAll training complete.')


if __name__ == '__main__':
    main()
