"""
Fixed-size sliding window that stores recent traffic graphs
and their model embeddings for drift comparison.
"""

import logging
from typing import Optional
from collections import deque

import numpy as np
from torch_geometric.data import Data

from config import CONFIG

logger = logging.getLogger("AdaptiveGNN.Window")


class SlidingWindow:

    def __init__(
        self,
        size: int = CONFIG["win_size"],
        stride: int = CONFIG["win_stride"],
    ):
        self.size = size
        self.stride = stride

        self.graphs: deque = deque(maxlen=size)
        self.embeddings: deque = deque(maxlen=size)

        self.ref_embeddings: Optional[np.ndarray] = None
        self._new = 0   # arrivals since last drift check

    def add(self, graph: Data, embedding: np.ndarray):
        self.graphs.append(graph)
        self.embeddings.append(embedding)
        self._new += 1

    def ready(self) -> bool:
        """True when we have a full window AND enough new arrivals."""
        return len(self.graphs) >= self.size and self._new >= self.stride

    def current_emb_matrix(self) -> np.ndarray:
        return np.stack(list(self.embeddings))

    def snapshot_reference(self):
        """Save current window as the reference for future drift tests."""
        self.ref_embeddings = self.current_emb_matrix().copy()
        self._new = 0
        logger.info(
            "Reference window snapshot saved  (%d embeddings)",
            len(self.ref_embeddings),
        )