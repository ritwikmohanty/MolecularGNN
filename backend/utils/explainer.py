"""Explainability utilities: attention-based and GNNExplainer-based.

Note on edge ordering: `smiles_to_graph` appends the two directions of bond *k*
at positions ``2k`` and ``2k+1`` (interleaved), not as two contiguous halves.
Anything that collapses directed edges back to bonds has to pair them that way.
"""
import numpy as np

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def normalize(arr):
    arr = np.array(arr, dtype=float)
    if arr.size == 0:
        return []
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-8:
        return (arr * 0 + 0.5).tolist()
    return ((arr - lo) / (hi - lo)).tolist()


def directed_to_bond(values) -> list:
    """Average the two directed edges of each bond. Expects interleaved order."""
    values = np.asarray(values, dtype=float)
    num_bonds = values.shape[0] // 2
    if num_bonds == 0:
        return []
    pairs = values[: num_bonds * 2].reshape(num_bonds, 2)
    return pairs.mean(axis=1).tolist()


def attention_importance(model, data, model_name: str = 'proposed') -> dict:
    """Importance scores from model attention (proposed) or gradients (baselines)."""
    if not TORCH_AVAILABLE:
        return _mock_importance(data)

    num_bonds = data.edge_index.shape[1] // 2

    try:
        if model_name == 'proposed' and hasattr(model, 'get_edge_importance'):
            atom_imp = normalize(model.get_atom_importance(data))
            bond_imp = normalize(directed_to_bond(model.get_edge_importance(data)))
        else:
            # Baselines expose no attention over bonds, so fall back to
            # gradient saliency on atoms and leave bonds unscored.
            atom_imp = gradient_saliency(model, data)
            bond_imp = [0.5] * num_bonds

        if len(bond_imp) != num_bonds:
            bond_imp = [0.5] * num_bonds

        return {'atom_importance': atom_imp, 'bond_importance': bond_imp}
    except Exception as exc:  # pragma: no cover - defensive, surfaced in logs
        print(f'attention_importance failed ({type(exc).__name__}: {exc}); using placeholders')
        return _mock_importance(data)


def gradient_saliency(model, data) -> list:
    """Gradient-based atom importance: |d output / d atom features|, summed."""
    import torch

    model.eval()
    data = data.clone()
    data.x = data.x.detach().clone().requires_grad_(True)

    with torch.enable_grad():
        out = model(data)
        model.zero_grad(set_to_none=True)
        out.sum().backward()

    if data.x.grad is None:
        return [0.5] * data.x.shape[0]
    saliency = data.x.grad.abs().sum(dim=-1)
    return normalize(saliency.detach().cpu().numpy())


def gnnexplainer_importance(model, data) -> dict:
    """Use PyG GNNExplainer for node and edge masks."""
    if not TORCH_AVAILABLE:
        return _mock_importance(data)

    try:
        from torch_geometric.explain import Explainer, GNNExplainer

        explainer = Explainer(
            model=model,
            algorithm=GNNExplainer(epochs=100),
            explanation_type='model',
            node_mask_type='attributes',
            edge_mask_type='object',
            model_config=dict(mode='regression', task_level='graph', return_type='raw'),
        )
        explanation = explainer(
            data.x, data.edge_index, edge_attr=data.edge_attr, batch=data.batch,
        )

        node_mask = explanation.node_mask.abs().sum(dim=-1).detach().cpu().numpy()
        atom_imp = normalize(node_mask)

        edge_mask = getattr(explanation, 'edge_mask', None)
        if edge_mask is None:
            bond_imp = [0.5] * (data.edge_index.shape[1] // 2)
        else:
            # Interleaved pairing. See the module docstring.
            bond_imp = normalize(
                directed_to_bond(edge_mask.detach().cpu().numpy())
            )

        return {'atom_importance': atom_imp, 'bond_importance': bond_imp}
    except Exception as exc:  # pragma: no cover - optional dependency path
        print(f'gnnexplainer_importance failed ({type(exc).__name__}: {exc})')
        return _mock_importance(data)


def _mock_importance(data) -> dict:
    """Placeholder values: flat 0.5, so nothing reads as a real explanation."""
    num_atoms = data.x.shape[0] if TORCH_AVAILABLE else 10
    num_bonds = (data.edge_index.shape[1] // 2) if TORCH_AVAILABLE else 10
    return {
        'atom_importance': [0.5] * num_atoms,
        'bond_importance': [0.5] * num_bonds,
    }
