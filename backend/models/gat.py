import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool


class GAT(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 128, num_tasks: int = 1,
                 heads: int = 4, global_feat_dim: int = 0):
        super().__init__()
        self.global_feat_dim = global_feat_dim
        self.conv1 = GATConv(in_channels, hidden_channels // heads, heads=heads, dropout=0.1)
        self.conv2 = GATConv(hidden_channels, hidden_channels // heads, heads=heads, dropout=0.1)
        self.conv3 = GATConv(hidden_channels, hidden_channels, heads=1, concat=False, dropout=0.1)
        self.head = nn.Sequential(
            nn.Linear(hidden_channels + global_feat_dim, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_channels // 2, num_tasks),
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.elu(self.conv1(x, edge_index))
        x = F.elu(self.conv2(x, edge_index))
        x = F.elu(self.conv3(x, edge_index))
        x = global_mean_pool(x, batch)
        if self.global_feat_dim:
            x = torch.cat([x, data.u.view(-1, self.global_feat_dim)], dim=-1)
        return self.head(x)
