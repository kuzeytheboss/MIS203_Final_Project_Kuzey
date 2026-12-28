# NODE 3c - RANDOM FOREST (scikit-learn)
# INPUT : prepared table from node 2
# WORK  : 200 decision trees on random samples; score = average fraud vote
# OUTPUT: one row per validation and test transaction with the fraud score of this model
import time
import numpy as np
import pandas as pd
import knime.scripting.io as knio
from sklearn.ensemble import RandomForestClassifier



# ---------------------------------------------------------------- run
df = knio.input_tables[0].to_pandas()
FEATURES = [f"V{i}" for i in range(1, 29)] + ["log_amount", "hour_sin", "hour_cos"]
X = df[FEATURES].to_numpy(float)
y = df["Class"].to_numpy(int)
train = (df["split"] == "train").to_numpy()
t0 = time.perf_counter()
model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42, max_features='sqrt', min_samples_leaf=5, class_weight=None).fit(X[train], y[train])
t1 = time.perf_counter()
score = model.predict_proba(X[~train])[:, 1]
t2 = time.perf_counter()
out = df.loc[~train, ["row", "split", "Time", "Amount", "Class"]].copy()
out["model"] = "Random Forest"
out["score"] = score
out["fit_s"], out["predict_s"] = round(t1 - t0, 3), round(t2 - t1, 3)
knio.output_tables[0] = knio.Table.from_pandas(out)
