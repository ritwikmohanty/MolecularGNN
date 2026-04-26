"""EdgeAwareAttentiveGNN — edge-conditioned message passing + hierarchical readout.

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
    ):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, hidden_channels)

        self.conv1 = EdgeConditionedConv(hidden_channels, edge_dim, hidden_channels)
        self.conv2 = EdgeConditionedConv(hidden_channels, edge_dim, hidden_channels)
        self.conv3 = EdgeConditionedConv(hidden_channels, edge_dim, hidden_channels, use_attention=True)

        self.readout = HierarchicalReadout(hidden_channels)

        self.head = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_channels, num_tasks),
        )

        self.dropout = nn.Dropout(0.1)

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
        return self.head(graph_repr)

    def get_atom_importance(self, data) -> list:
        x, edge_index, edge_attr, batch = (
            data.x, data.edge_index, data.edge_attr, data.batch
        )
        with torch.no_grad():
            x = F.relu(self.input_proj(x))
            x = self.conv1(x, edge_index, edge_attr)
            x = self.conv2(x, edge_index, edge_attr)
            x = self.conv3(x, edge_index, edge_attr)
        return self.readout.atom_importance(x).cpu().tolist()
