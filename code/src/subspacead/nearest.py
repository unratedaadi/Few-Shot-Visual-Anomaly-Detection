from sklearn.neighbors import NearestNeighbors


class NearestPatch:
    """Euclidean nearest normal patch baseline using identical frozen features."""

    def fit(self, features):
        self.index = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(features)
        return self

    def score(self, features):
        distances, _ = self.index.kneighbors(features)
        return distances[:, 0]
