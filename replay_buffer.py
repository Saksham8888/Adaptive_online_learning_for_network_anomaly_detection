"""
Experience replay buffer using reservoir sampling so that every
past example has an equal chance of being retained regardless
of arrival order.  Sampling is class-balanced.
"""

import random
from typing import Dict, List

from torch_geometric.data import Data

from config import CONFIG


class ReplayBuffer:
    def __init__(self, capacity: int = CONFIG["buf_capacity"]):
        self.cap = capacity
        self.buf: List[Data] = []
        self._seen = 0
        self._cls: Dict[int, int] = {}  # label → count

    # ──────────── reservoir insert ────────────

    def add(self, graph: Data):
        lbl = graph.y.item()
        if lbl < 0:
            return  # skip unlabelled

        self._seen += 1
        if len(self.buf) < self.cap:
            self.buf.append(graph)
            self._cls[lbl] = self._cls.get(lbl, 0) + 1
        else:
            j = random.randint(0, self._seen - 1)
            if j < self.cap:
                old_lbl = self.buf[j].y.item()
                self._cls[old_lbl] -= 1
                if self._cls[old_lbl] == 0:
                    del self._cls[old_lbl]
                self.buf[j] = graph
                self._cls[lbl] = self._cls.get(lbl, 0) + 1

    def add_many(self, graphs: List[Data]):
        for g in graphs:
            self.add(g)

    def check_balance(self) -> Dict:
        """Return balance ratio and warnings."""
        total = len(self.buf)
        if total == 0:
            return {"ratio": 0, "warning": None}

        counts = [self._cls.get(0, 0), self._cls.get(1, 0)]
        max_c = max(counts) if counts else 1
        min_c = min(counts) if counts else 0

        ratio = min_c / max(max_c, 1)
        warning = None
        if total > 10 and ratio < 0.1:
            warning = f"Severe imbalance: {counts[0]} normal, {counts[1]} attacks"

        return {"ratio": ratio, "warning": warning, "counts": counts}

    # ──────────── class-balanced sampling ────────────

    def sample(self, n: int) -> List[Data]:
        if not self.buf:
            return []
        n = min(n, len(self.buf))

        if len(self._cls) < 2:
            return random.sample(self.buf, n)

        by_cls: Dict[int, List[Data]] = {}
        for g in self.buf:
            by_cls.setdefault(g.y.item(), []).append(g)

        per = n // len(by_cls)
        rem = n % len(by_cls)
        out = []
        for i, (_, gs) in enumerate(by_cls.items()):
            k = min(per + (1 if i < rem else 0), len(gs))
            out.extend(random.sample(gs, k))
        random.shuffle(out)
        return out[:n]

    # ──────────── properties ────────────

    def __len__(self):
        return len(self.buf)

    @property
    def class_dist(self) -> Dict[int, int]:
        return dict(self._cls)
