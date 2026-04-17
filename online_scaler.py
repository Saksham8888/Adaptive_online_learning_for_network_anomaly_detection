"""
Online (streaming) feature normalizer using Welford's algorithm.
Maintains running mean and M2 for numerically stable incremental z-scoring.
"""

import numpy as np


class RunningStandardScaler:
    """
    Incremental StandardScaler using Welford's parallel algorithm.
    Accumulates mean and variance in a single pass; transform is O(1) per sample.
    """

    def __init__(self, n_features: int, epsilon: float = 1e-8):
        self.n_features = n_features
        self.epsilon = epsilon
        self.count = 0
        self.mean = np.zeros(n_features, dtype=np.float64)
        self.var = np.zeros(n_features, dtype=np.float64)
        self.M2 = np.zeros(n_features, dtype=np.float64)

    def partial_fit(self, X: np.ndarray):
        """
        Update running statistics with a batch of samples.
        X shape: (batch_size, n_features)
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        batch_count = X.shape[0]
        for x in X:
            self.count += 1
            delta = x - self.mean
            self.mean += delta / self.count
            delta2 = x - self.mean
            self.M2 += delta * delta2

        if self.count > 1:
            self.var = self.M2 / (self.count - 1)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Z-score using current running statistics.
        """
        X = np.asarray(X, dtype=np.float64)
        std = np.sqrt(self.var + self.epsilon)
        return (X - self.mean) / std

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.partial_fit(X)
        return self.transform(X)

    @property
    def scale_(self) -> np.ndarray:
        return np.sqrt(self.var + self.epsilon)

    @property
    def n_features_in_(self) -> int:
        return self.n_features
