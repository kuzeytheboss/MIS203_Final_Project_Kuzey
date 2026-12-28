"""Step 1 - data preparation shared by every model.

Input : data/creditcard.csv (ULB credit card data, 284,807 transactions)
Output: cleaned table, 31 numeric features and a split label (train/valid/test)
"""
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "creditcard.csv"
SEED = 42
V = [f"V{i}" for i in range(1, 29)]
FEATURES = V + ["log_amount", "hour_sin", "hour_cos"]


def ensure_csv():
    """The raw file is shipped once, inside the KNIME workflow. Copy it to data/ on first use."""
    if not CSV.exists():
        with zipfile.ZipFile(ROOT / "knime" / "Fraud_Detection_Topic10.knwf") as z:
            CSV.write_bytes(z.read("Fraud_Detection_Topic10/data/creditcard.csv"))


def load_clean(path=CSV):
    """Read the file, drop exact duplicate rows and add the derived features."""
    ensure_csv()
    df = pd.read_csv(path)
    n_raw = len(df)
    df = df.drop_duplicates().sort_values("Time", kind="stable").reset_index(drop=True)
    hour = (df["Time"] % 86400) / 3600.0              # hour within a 24 h cycle; hour 0 = time of the first record (true clock time is not given)
    df["log_amount"] = np.log1p(df["Amount"])         # amounts are very right-skewed
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)    # cyclic coding: 23:59 is close to 00:00
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df.attrs["n_raw"] = n_raw
    return df


def split_labels(df, scheme="chronological", seed=SEED):
    """60 % train, 20 % validation, 20 % test. Either in time order or random+stratified."""
    n = len(df)
    lab = np.empty(n, dtype=object)
    if scheme == "chronological":
        a, b = int(n * .6), int(n * .8)
        lab[:a], lab[a:b], lab[b:] = "train", "valid", "test"
        return lab
    rng = np.random.default_rng(seed)
    y = df["Class"].to_numpy()
    for c in (0, 1):                                  # keep the fraud share equal in each part
        idx = rng.permutation(np.where(y == c)[0])
        a, b = int(len(idx) * .6), int(len(idx) * .8)
        lab[idx[:a]], lab[idx[a:b]], lab[idx[b:]] = "train", "valid", "test"
    return lab


class Standardiser:
    """z = (x - mean) / sd, with mean and sd learned from training rows only."""
    def fit(self, X):
        self.mean, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd == 0] = 1
        return self

    def transform(self, X):
        return (X - self.mean) / self.sd
