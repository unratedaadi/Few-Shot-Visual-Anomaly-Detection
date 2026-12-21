import numpy as np


class Subspace:
    def __init__(self, rank=32):
        if rank < 1:
            raise ValueError("rank must be positive")
        self.rank = rank

    def fit(self, features):
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
            raise ValueError("expected at least two finite feature vectors")
        self.mean = x.mean(axis=0)
        _, _, vt = np.linalg.svd(x - self.mean, full_matrices=False)
        self.components = vt[:min(self.rank, len(x) - 1)]
        return self

    def score(self, features):
        centered = np.asarray(features) - self.mean
        residual = centered - (centered @ self.components.T) @ self.components
        return np.linalg.norm(residual, axis=-1)
