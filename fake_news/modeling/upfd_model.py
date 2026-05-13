from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv, global_max_pool


class UPFDNet(nn.Module):
    """UPFD paper-style graph classifier.

    This mirrors the PyG `examples/upfd.py` architecture:
    - one graph convolution layer (GCN, GAT, or SAGE)
    - global max pooling over the graph
    - optional concatenation of root-node (news) features
    - final linear classifier with log-softmax output
    """

    def __init__(
        self,
        model: str,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        concat: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.concat = concat
        self.dropout = nn.Dropout(dropout)

        model_name = model.upper()
        if model_name == "GCN":
            self.conv1 = GCNConv(in_channels, hidden_channels)
        elif model_name == "SAGE":
            self.conv1 = SAGEConv(in_channels, hidden_channels)
        elif model_name == "GAT":
            self.conv1 = GATConv(in_channels, hidden_channels)
        else:
            raise ValueError("model must be one of: GCN, GAT, SAGE")

        if self.concat:
            self.lin0 = nn.Linear(in_channels, hidden_channels)
            self.lin1 = nn.Linear(2 * hidden_channels, hidden_channels)

        self.lin2 = nn.Linear(hidden_channels, out_channels)

    @staticmethod
    def root_nodes(batch: torch.Tensor) -> torch.Tensor:
        """Return the first node index of each graph in a mini-batch."""
        if batch.numel() == 0:
            return batch.new_empty((0,), dtype=torch.long)
        root = (batch[1:] - batch[:-1]).nonzero(as_tuple=False).view(-1)
        root = torch.cat([root.new_zeros(1), root + 1], dim=0)
        return root

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, edge_index).relu()
        h = self.dropout(h)
        h = global_max_pool(h, batch)

        if self.concat:
            root = self.root_nodes(batch)
            news = self.lin0(x[root]).relu()
            h = self.lin1(torch.cat([news, h], dim=-1)).relu()

        h = self.lin2(h)
        return h.log_softmax(dim=-1)
