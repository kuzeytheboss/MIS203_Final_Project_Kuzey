"""Isolation Forest written from scratch with NumPy (no scikit-learn).

Idea: cut the data at random. A rare, unusual transaction is separated from the
others after few cuts, so its path from the root to its leaf is SHORT.
Labels are never used for training.
"""
import numpy as np


def c_factor(n):
    """Average path length of an unsuccessful search in a binary tree with n points."""
    n = np.asarray(n, dtype=float)
    out = np.zeros_like(n)
    big = n > 2
    out[big] = 2 * (np.log(n[big] - 1) + 0.5772156649) - 2 * (n[big] - 1) / n[big]
    out[n == 2] = 1.0
    return out


class IsolationForestScratch:
    def __init__(self, n_trees=200, sample_size=256, seed=42):
        self.n_trees, self.sample_size, self.seed = n_trees, sample_size, seed

    def _grow(self, X, rng, max_depth):
        feat, cut, left, right, value = [], [], [], [], []

        def node(rows, depth):
            me = len(feat)
            feat.append(-1); cut.append(0.0); left.append(-1); right.append(-1); value.append(0.0)
            lo, hi = X[rows].min(0), X[rows].max(0)
            usable = np.where(hi > lo)[0]
            if depth >= max_depth or len(rows) <= 1 or len(usable) == 0:
                value[me] = depth + float(c_factor([len(rows)])[0])   # leaf: path length
                return me
            f = rng.choice(usable)                    # 1) random feature
            t = rng.uniform(lo[f], hi[f])             # 2) random cut between its min and max
            go_left = X[rows, f] < t
            if go_left.all() or not go_left.any():    # numerical edge case
                value[me] = depth + float(c_factor([len(rows)])[0])
                return me
            feat[me], cut[me] = int(f), float(t)
            left[me] = node(rows[go_left], depth + 1) # 3) repeat on both sides
            right[me] = node(rows[~go_left], depth + 1)
            return me

        node(np.arange(len(X)), 0)
        return tuple(np.array(a) for a in (feat, cut, left, right, value))

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        m = min(self.sample_size, len(X))
        depth = int(np.ceil(np.log2(m)))
        self.c_ = float(c_factor([m])[0])
        self.trees_ = [self._grow(X[rng.choice(len(X), m, replace=False)], rng, depth)
                       for _ in range(self.n_trees)]
        return self

    def score(self, X):
        """Anomaly score s(x) = 2^(-mean path length / c). Near 1 = unusual, below 0.5 = ordinary."""
        total = np.zeros(len(X))
        rows = np.arange(len(X))
        for feat, cut, left, right, value in self.trees_:
            pos = np.zeros(len(X), dtype=np.int64)
            active = rows
            while len(active):                        # move all rows one level down together
                f = feat[pos[active]]
                active, f = active[f >= 0], f[f >= 0]
                if not len(active):
                    break
                p = pos[active]
                pos[active] = np.where(X[active, f] < cut[p], left[p], right[p])
            total += value[pos]
        return 2.0 ** (-(total / self.n_trees) / self.c_)
