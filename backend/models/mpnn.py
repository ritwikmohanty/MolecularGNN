import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import NNConv, global_mean_pool


class MPNN(nn.Module):
    """Gilmer-style MPNN baseline (NNConv edge networks + mean aggregation).

    Each edge network is a 2-layer MLP, as in Gilmer et al. (2017). A single
    linear layer here would make the baseline weaker than the published one and
    would inflate any gain the proposed model appears to show against it.
    """

    def __init__(self, in_channels: int, edge_dim: int, hidden_channels: int = 128,
                 num_tasks: int = 1, edge_hidden: int = 32, global_feat_dim: int = 0):
        super().__init__()
        self.global_feat_dim = global_feat_dim

        def edge_net(out_elems: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(edge_dim, edge_hidden),
                nn.ReLU(),
                nn.Linear(edge_hidden, out_elems),
            )

        self.conv1 = NNConv(in_channels, hidden_channels,
                            edge_net(hidden_channels * in_channels), aggr='mean')
        self.conv2 = NNConv(hidden_channels, hidden_channels,
                            edge_net(hidden_channels * hidden_channels), aggr='mean')
        self.conv3 = NNConv(hidden_channels, hidden_channels,
                            edge_net(hidden_channels * hidden_channels), aggr='mean')

        self.head = nn.Sequential(
            nn.Linear(hidden_channels + global_feat_dim, hidden_channels // 2),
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
        if self.global_feat_dim:
            x = torch.cat([x, data.u.view(-1, self.global_feat_dim)], dim=-1)
        return self.head(x)
