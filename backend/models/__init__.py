try:
    from .gcn import GCN
    from .gat import GAT
    from .mpnn import MPNN
    from .proposed_gnn import EdgeAwareAttentiveGNN

    MODEL_REGISTRY = {
        'gcn': GCN,
        'gat': GAT,
        'mpnn': MPNN,
        'proposed': EdgeAwareAttentiveGNN,
    }
    MODELS_AVAILABLE = True
except ImportError as e:
    MODEL_REGISTRY = {}
    MODELS_AVAILABLE = False
    import sys
    print(f'[models] PyTorch/PyG not installed — training disabled: {e}', file=sys.stderr)
