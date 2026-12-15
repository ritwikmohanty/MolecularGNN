"""EdgeAwareAttentiveGNN: edge-conditioned message passing plus hierarchical readout.

No torch_scatter dependency; uses PyG's built-in pooling ops.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool, global_add_pool


class EdgeConditionedConv(MessagePassing):
    """Edge-conditioned message passing where bond features modulate messages."""

    def __init__(self, node_dim: int, edge_dim: int, out_dim: int, use_attention: bool = False):
        super().__init__(aggr='add')
        self.use_attention = use_attention
        self.msg_mlp = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.update_lin = nn.Linear(out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

        if use_attention:
            self.att_lin = nn.Linear(node_dim + edge_dim, 1)

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr):
        msg = self.msg_mlp(torch.cat([x_i, x_j, edge_attr], dim=-1))
        if self.use_attention:
            alpha = torch.sigmoid(self.att_lin(torch.cat([x_i, edge_attr], dim=-1)))
            msg = alpha * msg
        return msg

    def update(self, aggr_out, x):
        updated = self.update_lin(aggr_out)
        if updated.shape[-1] == x.shape[-1]:
            return self.norm(x + updated)
        return self.norm(updated)


class HierarchicalReadout(nn.Module):
    """Concatenates global mean pooling and attention-weighted pooling."""

    def __init__(self, node_dim: int):
        super().__init__()
        self.att_scorer = nn.Linear(node_dim, 1)

    def forward(self, x, batch):
        mean_pool = global_mean_pool(x, batch)       # [B, D]

        att_scores = torch.sigmoid(self.att_scorer(x))   # [N, 1]

        # Normalise attention weights within each graph
        att_sum = global_add_pool(att_scores, batch)      # [B, 1]
        att_sum_per_node = att_sum[batch]                  # [N, 1]
        att_norm = att_scores / (att_sum_per_node + 1e-6) # [N, 1]

        att_pool = global_add_pool(att_norm * x, batch)   # [B, D]

        return torch.cat([mean_pool, att_pool], dim=-1)   # [B, 2D]

    def atom_importance(self, x):
        return torch.sigmoid(self.att_scorer(x)).squeeze(-1)  # [N]


class EdgeAwareAttentiveGNN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        edge_dim: int,
        hidden_channels: int = 128,
        num_tasks: int = 1,
        dropout: float = 0.1,
        head_dropout: float = 0.2,
        global_feat_dim: int = 0,
    ):
        super().__init__()
        # 0 keeps the original graph-only architecture, so checkpoints trained
        # before descriptors existed still load.
        self.global_feat_dim = global_feat_dim
        self.input_proj = nn.Linear(in_channels, hidden_channels)

        self.conv1 = EdgeConditionedConv(hidden_channels, edge_dim, hidden_channels)
        self.conv2 = EdgeConditionedConv(hidden_channels, edge_dim, hidden_channels)
        self.conv3 = EdgeConditionedConv(hidden_channels, edge_dim, hidden_channels, use_attention=True)

        self.readout = HierarchicalReadout(hidden_channels)

        self.head = nn.Sequential(
            nn.Linear(hidden_channels * 2 + global_feat_dim, hidden_channels),
            nn.ReLU(),
            nn.Dropout(head_dropout),
            nn.Linear(hidden_channels, num_tasks),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, data):
        x, edge_index, edge_attr, batch = (
            data.x, data.edge_index, data.edge_attr, data.batch
        )
        x = F.relu(self.input_proj(x))
        x = self.conv1(x, edge_index, edge_attr)
        x = self.dropout(x)
        x = self.conv2(x, edge_index, edge_attr)
        x = self.dropout(x)
        x = self.conv3(x, edge_index, edge_attr)
        graph_repr = self.readout(x, batch)
        if self.global_feat_dim:
            graph_repr = torch.cat([graph_repr, self._global_features(data)], dim=-1)
        return self.head(graph_repr)

    def _global_features(self, data):
        """Per-graph descriptor block, already z-scored by the dataset layer."""
        u = getattr(data, 'u', None)
        if u is None:
            raise ValueError(
                'Model was built with global_feat_dim > 0 but the batch carries no '
                '`u`. Rebuild the dataset cache so descriptors are computed.'
            )
        return u.view(-1, self.global_feat_dim)

    def _embed(self, data):
        """Node embeddings after the three conv layers, plus the conv3 inputs."""
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        x = F.relu(self.input_proj(x))
        x = self.conv1(x, edge_index, edge_attr)
        x = self.conv2(x, edge_index, edge_attr)
        pre_conv3 = x
        x = self.conv3(x, edge_index, edge_attr)
        return x, pre_conv3

    def get_atom_importance(self, data) -> list:
        self.eval()
        with torch.no_grad():
            x, _ = self._embed(data)
            return self.readout.atom_importance(x).cpu().tolist()

    def get_edge_importance(self, data) -> list:
        """Per-directed-edge attention from conv3's edge gate.

        conv3 computes alpha = sigmoid(att_lin([x_i, edge_attr])) where x_i is
        the *target* node of each edge, so we reproduce it with the same inputs
        the layer saw. Returns one value per directed edge.
        """
        self.eval()
        with torch.no_grad():
            _, pre_conv3 = self._embed(data)
            if data.edge_index.shape[1] == 0:
                return []
            # PyG's default flow is source_to_target, so x_i indexes row 1.
            x_i = pre_conv3[data.edge_index[1]]
            alpha = torch.sigmoid(
                self.conv3.att_lin(torch.cat([x_i, data.edge_attr], dim=-1))
            )
            return alpha.squeeze(-1).cpu().tolist()
