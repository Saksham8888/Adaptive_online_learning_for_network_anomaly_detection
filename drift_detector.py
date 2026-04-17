"""
Concept-drift detector combining:
  • MMD² with RBF kernel + permutation p-value  → abrupt shifts
  • Page-Hinkley accumulator                    → gradual drift
"""

import logging
from typing import Dict, Tuple
from collections import deque

import numpy as np
from scipy.spatial.distance import pdist

from config import CONFIG

logger = logging.getLogger("AdaptiveGNN.Drift")


class DriftDetector:

    def __init__(
        self,
        alpha: float = CONFIG["drift_alpha"],
        n_perm: int = CONFIG["drift_perms"],
        ph_delta: float = CONFIG["ph_delta"],
        ph_lambda: float = CONFIG["ph_lambda"],
    ):
        self.alpha = alpha
        self.n_perm = n_perm

        # Page-Hinkley state
        self.ph_delta = ph_delta
        self.ph_lam = ph_lambda
        self.ph_sum = 0.0
        self.ph_min = float("inf")

        self._history: deque = deque(maxlen=50)

    # ──────────── RBF kernel MMD² ────────────

    @staticmethod
    def _mmd2(X: np.ndarray, Y: np.ndarray) -> float:
        XY = np.vstack([X, Y])
        med = np.median(pdist(XY, "sqeuclidean")) + 1e-8
        gamma = 1.0 / med

        def rbf(A, B):
            return np.exp(
                -gamma
                * (
                    (A**2).sum(1, keepdims=True)
                    + (B**2).sum(1, keepdims=True).T
                    - 2 * A @ B.T
                )
            )

        m, n = len(X), len(Y)
        return float(
            rbf(X, X).sum() / (m * m)
            - 2 * rbf(X, Y).sum() / (m * n)
            + rbf(Y, Y).sum() / (n * n)
        )

    # ──────────── main API ────────────

    def test(
        self, ref: np.ndarray, cur: np.ndarray
    ) -> Tuple[bool, Dict]:
        """
        Parameters
        ----------
        ref : (N, D) reference window embeddings
        cur : (M, D) current  window embeddings

        Returns
        -------
        (drift_detected: bool, info: dict)
        """
        mmd2 = self._mmd2(ref, cur)

        # ── permutation p-value ──
        combined = np.vstack([ref, cur])
        m = len(ref)
        exceed = 0
        for _ in range(self.n_perm):
            perm = np.random.permutation(len(combined))
            if self._mmd2(combined[perm[:m]], combined[perm[m:]]) >= mmd2:
                exceed += 1
        p_val = (exceed + 1) / (self.n_perm + 1)

        # ── Page-Hinkley update ──
        self._history.append(mmd2)
        ph_val = 0.0
        if len(self._history) > 1:
            mu = np.mean(list(self._history)[:-1])
            self.ph_sum += mmd2 - mu - self.ph_delta
            self.ph_min = min(self.ph_min, self.ph_sum)
            ph_val = self.ph_sum - self.ph_min

        drift_mmd = p_val < self.alpha
        drift_ph = ph_val > self.ph_lam
        detected = drift_mmd or drift_ph

        if detected:
            self.ph_sum = 0.0
            self.ph_min = float("inf")

        info = dict(
            mmd2=mmd2,
            p_value=p_val,
            ph_value=ph_val,
            by_mmd=drift_mmd,
            by_ph=drift_ph,
        )
        return detected, info