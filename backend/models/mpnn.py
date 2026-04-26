import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import NNConv, global_mean_pool


class MPNN(nn.Module):
    def __init__(self, in_channels: int, edge_dim: int, hidden_channels: int = 128, num_tasks: int = 1):
        super().__init__()

        edge_net1 = nn.Sequential(
            nn.Linear(edge_dim, hidden_channels * in_channels),
        )
        self.conv1 = NNConv(in_channels, hidden_channels, edge_net1, aggr='mean')

        edge_net2 = nn.Sequential(
            nn.Linear(edge_dim, hidden_channels * hidden_channels),
        )
        self.conv2 = NNConv(hidden_channels, hidden_channels, edge_net2, aggr='mean')

        edge_net3 = nn.Sequential(
            nn.Linear(edge_dim, hidden_channels * hidden_channels),
        )
        self.conv3 = NNConv(hidden_channels, hidden_channels, edge_net3, aggr='mean')

        self.head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_channels // 2, num_tasks),
        )

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        x = F.relu(self.conv1(x, edge_index, edge_attr))
        x = F.dropout(x, p=0.1, training=self.training)
        x = F.relu(self.conv2(x, edge_index, edge_attr))
        x = F.dropout(x, p=0.1, training=self.training)
        x = F.relu(self.conv3(x, edge_index, edge_attr))
        x = global_mean_pool(x, batch)
        return self.head(x)
