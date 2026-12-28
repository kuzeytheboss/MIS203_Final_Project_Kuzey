"""k-Nearest Neighbours classifier written from scratch with NumPy (no scikit-learn).

Idea: a transaction is suspicious if the most similar PAST transactions were frauds.
"""
import numpy as np


class KNNScratch:
    def __init__(self, k=5, weights="distance", block=300):
        self.k, self.weights, self.block = k, weights, block

    def fit(self, Z, y):
        """k-NN has no training phase: it only stores the (standardised) training rows."""
        self.Z = np.asarray(Z, dtype=np.float32)
        self.y = np.asarray(y, dtype=float)
        self.sq = np.einsum("ij,ij->i", self.Z, self.Z)
        return self

    def neighbours(self, Q, k=None):
        """Indices and Euclidean distances of the k closest training rows of each query row."""
        k = k or self.k
        Q = np.asarray(Q, dtype=np.float32)
        spare = min(k + 10, len(self.Z))
        idx_out = np.empty((len(Q), k), dtype=np.int64)
        d_out = np.empty((len(Q), k))
        for s in range(0, len(Q), self.block):
            q = Q[s:s + self.block]
            # 1) squared distance to ALL training rows: |q|^2 + |z|^2 - 2 q.z
            D = q @ self.Z.T
            D *= -2
            D += self.sq
            # 2) shortlist of the smallest distances (|q|^2 is constant per row, so not needed)
            near = np.argpartition(D, spare - 1, axis=1)[:, :spare]
            # 3) exact distances for the shortlist, then keep the k smallest in order
            diff = self.Z[near].astype(np.float64) - q[:, None, :].astype(np.float64)
            d = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
            order = np.argsort(d, axis=1, kind="stable")[:, :k]
            idx_out[s:s + len(q)] = np.take_along_axis(near, order, 1)
            d_out[s:s + len(q)] = np.take_along_axis(d, order, 1)
        return idx_out, d_out

    def vote(self, idx, d, k=None, weights=None):
        """Fraud score = (weighted) share of frauds among the first k neighbours."""
        k, weights = k or self.k, weights or self.weights
        idx, d = idx[:, :k], d[:, :k]
        w = 1 / (d + 1e-3) if weights == "distance" else np.ones_like(d)
        return (w * self.y[idx]).sum(1) / w.sum(1)

    def score(self, Q):
        return self.vote(*self.neighbours(Q))
