"""Models for the application, trained with the settings selected in the experiments."""
import json, pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from prepare import load_clean, split_labels, Standardiser, FEATURES, ROOT, SEED
from isolation_forest import IsolationForestScratch
from knn import KNNScratch

CACHE = ROOT / "outputs" / "app_models.pkl"


def build():
    res = json.load(open(ROOT / "outputs" / "results.json"))["chronological"]
    df = load_clean(); lab = split_labels(df); tr = lab == "train"
    X, y = df[FEATURES].to_numpy(float), df["Class"].to_numpy()
    sc = Standardiser().fit(X[tr])
    m = dict(scaler=sc, features=FEATURES,
             iforest=IsolationForestScratch(seed=SEED, **res["Isolation Forest"]["params"]).fit(X[tr]),
             knn=KNNScratch(**res["k-NN"]["params"]).fit(sc.transform(X[tr]), y[tr]),
             rf=RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED, **res["Random Forest"]["params"]).fit(X[tr], y[tr]),
             typical=np.median(X[tr & (y == 0)], axis=0),
             thresholds={k: res[k]["test"]["threshold"] for k in ("Isolation Forest", "k-NN", "Random Forest")},
             test=df[lab == "test"].reset_index(drop=True))
    pickle.dump(m, open(CACHE, "wb"))
    return m


def load():
    """Use the saved models when they fit the installed library versions, otherwise train again (1-2 minutes)."""
    try:
        return pickle.load(open(CACHE, "rb"))
    except Exception:
        print("Training the models once, please wait 1-2 minutes ...", flush=True)
        return build()


def scores(m, X):
    return {"Random Forest": m["rf"].predict_proba(X)[:, 1], "k-NN": m["knn"].score(m["scaler"].transform(X)),
            "Isolation Forest": m["iforest"].score(X)}
