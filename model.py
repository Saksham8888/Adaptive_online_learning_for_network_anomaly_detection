"""
Temporal-aware GNN: GATv2 layers use edge attributes (frequency, bytes, temporal sin/cos, bursts).
Graph readout = mean ‖ max on node embeddings → 2-class classifier + uncertainty thresholds.
"""

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool

from config import CONFIG


class GNNDDoSDetector(nn.Module):
    def __init__(
        self,
        in_ch: int = CONFIG["node_feat_dim"],
        edge_dim: int = CONFIG["edge_feat_dim"],
        hid: int = CONFIG["hidden"],
        n_classes: int = CONFIG["n_classes"],
        dropout: float = CONFIG["dropout"],
    ):
        super().__init__()
        self.edge_dim = edge_dim
        self.drop_p = dropout

        self.conv1 = GATv2Conv(
            in_ch, hid, heads=1, concat=False, dropout=dropout, edge_dim=edge_dim
        )
        self.bn1 = nn.BatchNorm1d(hid)
        self.conv2 = GATv2Conv(
            hid, hid, heads=1, concat=False, dropout=dropout, edge_dim=edge_dim
        )
        self.bn2 = nn.BatchNorm1d(hid)
        self.conv3 = GATv2Conv(
            hid, hid, heads=1, concat=False, dropout=dropout, edge_dim=edge_dim
        )
        self.bn3 = nn.BatchNorm1d(hid)

        self.head = nn.Sequential(
            nn.Linear(hid * 2, hid),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid, n_classes),
        )

    def encode(self, x, edge_index, batch, edge_attr):
        h = F.relu(self.bn1(self.conv1(x, edge_index, edge_attr)))
        h = F.dropout(h, self.drop_p, training=self.training)
        h = F.relu(self.bn2(self.conv2(h, edge_index, edge_attr)))
        h = F.dropout(h, self.drop_p, training=self.training)
        h = F.relu(self.bn3(self.conv3(h, edge_index, edge_attr)))
        return torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=1)

    def forward(self, x, edge_index, batch, edge_attr):
        return self.head(self.encode(x, edge_index, batch, edge_attr))

    def _edge_attr(self, graph: Data, device: torch.device) -> torch.Tensor:
        ea = graph.edge_attr
        if ea is None or ea.numel() == 0:
            e = graph.edge_index.size(1)
            return torch.zeros((e, self.edge_dim), device=device, dtype=torch.float32)
        return ea.to(device)

    @torch.no_grad()
    def predict_single(
        self, graph: Data, device: str = "cpu"
    ) -> Tuple[int, float, float, bool]:
        """
        Returns hard predictions (no uncertainty band for debugging).
        """
        self.eval()
        g = graph.to(device)
        dev = g.x.device
        batch = torch.zeros(g.x.size(0), dtype=torch.long, device=dev)
        edge_attr = self._edge_attr(g, dev)
        logits = self(g.x, g.edge_index, batch, edge_attr)
        probs = F.softmax(logits, dim=1)[0]
        p_attack = float(probs[1].item())

        # Hard prediction (no uncertainty band)
        pred = 1 if p_attack > 0.5 else 0
        conf = float(probs[pred].item())
        uncertain = False

        return pred, conf, p_attack, uncertain

    @torch.no_grad()
    def embed_single(self, graph: Data, device: str = "cpu") -> np.ndarray:
        self.eval()
        g = graph.to(device)
        dev = g.x.device
        batch = torch.zeros(g.x.size(0), dtype=torch.long, device=dev)
        edge_attr = self._edge_attr(g, dev)
        return self.encode(g.x, g.edge_index, batch, edge_attr).cpu().numpy().flatten()
