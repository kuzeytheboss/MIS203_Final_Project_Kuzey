# NODE 3b - k-NEAREST NEIGHBOURS (own code)
# INPUT : prepared table from node 2
# WORK  : distance to every training row, vote of the k closest (takes a few minutes)
# OUTPUT: one row per validation and test transaction with the fraud score of this model
import time
import numpy as np
import pandas as pd
import knime.scripting.io as knio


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


# ---------------------------------------------------------------- run
df = knio.input_tables[0].to_pandas()
FEATURES = [f"V{i}" for i in range(1, 29)] + ["log_amount", "hour_sin", "hour_cos"]
X = df[FEATURES].to_numpy(float)
y = df["Class"].to_numpy(int)
train = (df["split"] == "train").to_numpy()
mean, sd = X[train].mean(0), X[train].std(0)      # standardise with TRAINING statistics only
Z = (X - mean) / sd
t0 = time.perf_counter()
model = KNNScratch(k=20, weights='distance').fit(Z[train], y[train])
t1 = time.perf_counter()
score = model.score(Z[~train])
t2 = time.perf_counter()
out = df.loc[~train, ["row", "split", "Time", "Amount", "Class"]].copy()
out["model"] = "k-NN"
out["score"] = score
out["fit_s"], out["predict_s"] = round(t1 - t0, 3), round(t2 - t1, 3)
knio.output_tables[0] = knio.Table.from_pandas(out)
