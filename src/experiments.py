"""Runs the complete comparison and writes every number used in the report to outputs/.

python src/experiments.py            (about one hour on two CPU cores)
"""
import json, time, itertools, pickle, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from prepare import load_clean, split_labels, Standardiser, FEATURES, V, ROOT, SEED
from isolation_forest import IsolationForestScratch
from knn import KNNScratch
from metrics import best_f1_threshold, evaluate
from sklearn.metrics import average_precision_score as AP

OUT = ROOT / "outputs"
IF_GRID = [dict(n_trees=t, sample_size=m) for t in (100, 200) for m in (256, 1024, 4096)]
KNN_GRID = [dict(k=k, weights=w) for k in (1, 3, 5, 10, 20, 50) for w in ("uniform", "distance")]
RF_GRID = [dict(max_features=f, min_samples_leaf=l, class_weight=c)
           for f in ("sqrt",) for l in (1, 5) for c in (None, "balanced_subsample")]
N_TREES_RF = 200


def rf(**kw):
    return RandomForestClassifier(n_estimators=N_TREES_RF, n_jobs=-1, random_state=SEED, **kw)


def clock(f, *a):
    t = time.perf_counter(); r = f(*a); return r, time.perf_counter() - t


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run_split(df, scheme):
    lab = split_labels(df, scheme)
    y = df["Class"].to_numpy(); X = df[FEATURES].to_numpy(float)
    tr, va, te = lab == "train", lab == "valid", lab == "test"
    sc = Standardiser().fit(X[tr]); Z = sc.transform(X)
    res, val_grid, S = {}, [], {}
    res["split"] = {n: dict(rows=int(m.sum()), frauds=int(y[m].sum())) for n, m in (("train", tr), ("valid", va), ("test", te))}

    def finish(name, sv, st, par, fit_s, pred_s):
        thr = best_f1_threshold(y[va], sv)
        res[name] = dict(params=par, valid=evaluate(y[va], sv, thr), test=evaluate(y[te], st, thr),
                         fit_s=fit_s, predict_s=pred_s)
        S[name] = (sv, st)
        log(scheme, name, par, {k: round(v, 4) for k, v in res[name]["test"].items()}, round(fit_s, 1), round(pred_s, 1))

    # Baseline: every transaction is called legitimate
    res["Baseline"] = dict(params={}, test=evaluate(y[te], np.zeros(te.sum()), 1.0), fit_s=0, predict_s=0)

    # Isolation Forest (own code)
    best = None
    for g in IF_GRID:
        m, fs = clock(IsolationForestScratch(seed=SEED, **g).fit, X[tr]); sv = m.score(X[va]); a = AP(y[va], sv)
        val_grid.append(dict(model="Isolation Forest", params=str(g), valid_pr_auc=a))
        if best is None or a > best[0]: best = (a, g, m, sv, fs)
    _, g, m_if, sv, fs = best
    st, ps = clock(m_if.score, X[te]); finish("Isolation Forest", sv, st, g, fs, ps)

    # k-NN (own code): neighbours are searched once, then every k / weighting is a cheap vote
    kmax = max(g["k"] for g in KNN_GRID)
    m_knn, fs = clock(KNNScratch().fit, Z[tr], y[tr])
    iv, dv = m_knn.neighbours(Z[va], kmax); best = None
    for g in KNN_GRID:
        a = AP(y[va], m_knn.vote(iv, dv, **g)); val_grid.append(dict(model="k-NN", params=str(g), valid_pr_auc=a))
        if best is None or a > best[0]: best = (a, g)
    g = best[1]; m_knn.k, m_knn.weights = g["k"], g["weights"]
    st, ps = clock(m_knn.score, Z[te]); finish("k-NN", m_knn.vote(iv, dv), st, g, fs, ps)

    # Random Forest (scikit-learn)
    best = None
    for g in RF_GRID:
        m, fs = clock(rf(**g).fit, X[tr], y[tr]); sv = m.predict_proba(X[va])[:, 1]; a = AP(y[va], sv)
        val_grid.append(dict(model="Random Forest", params=str(g), valid_pr_auc=a)); log(scheme, "RF", g, round(a, 4), round(fs, 1))
        if best is None or a > best[0]: best = (a, g, m, sv, fs)
    _, g, m_rf, sv, fs = best
    p, ps = clock(m_rf.predict_proba, X[te]); finish("Random Forest", sv, p[:, 1], g, fs, ps)

    # Support experiment: anomaly score as an extra Random Forest input (Carcillo et al., 2021)
    Xh = np.c_[X, m_if.score(X)]
    m_h, fs = clock(rf(**g).fit, Xh[tr], y[tr])
    p, ps = clock(m_h.predict_proba, Xh[te]); finish("RF + anomaly score", m_h.predict_proba(Xh[va])[:, 1], p[:, 1], g, fs, ps)
    return res, val_grid, S, dict(lab=lab, scaler=sc, iforest=m_if, knn=m_knn, rf=m_rf, X=X, Z=Z, y=y)


def bootstrap(y, a, b, ta, tb, n=2000):
    """Paired bootstrap (frauds and legitimate rows resampled separately): interval for a minus b."""
    rng = np.random.default_rng(SEED); P, N = np.where(y == 1)[0], np.where(y == 0)[0]
    # keep only legitimate rows that can matter for PR-AUC: all of them are resampled by weight
    dap, df1, aps = [], [], []
    for _ in range(n):
        w = np.zeros(len(y)); w += np.bincount(rng.choice(P, len(P)), minlength=len(y)); w += np.bincount(rng.choice(N, len(N)), minlength=len(y))
        apa, apb = (AP(y, s, sample_weight=w) for s in (a, b))
        f = [2 * (w * ((s >= t) & (y == 1))).sum() / ((w * (s >= t)).sum() + (w * y).sum()) for s, t in ((a, ta), (b, tb))]
        dap.append(apa - apb); df1.append(f[0] - f[1]); aps.append((apa, apb))
    q = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5], axis=0).ravel()]
    return dict(pr_auc_diff=q(dap), f1_diff=q(df1), pr_auc_a=q([x[0] for x in aps]), pr_auc_b=q([x[1] for x in aps]))


def cv(df, params, folds=5):
    """Stratified 5-fold CV with the chosen settings: how much does the result move?"""
    y = df["Class"].to_numpy(); X = df[FEATURES].to_numpy(float); rng = np.random.default_rng(SEED)
    fold = np.empty(len(y), int)
    for c in (0, 1):
        i = rng.permutation(np.where(y == c)[0]); fold[i] = np.arange(len(i)) % folds
    out = {k: [] for k in params}
    for f in range(folds):
        a, b = fold != f, fold == f; sc = Standardiser().fit(X[a])
        s = {"Isolation Forest": IsolationForestScratch(seed=SEED, **params["Isolation Forest"]).fit(X[a]).score(X[b]),
             "k-NN": KNNScratch(**params["k-NN"]).fit(sc.transform(X[a]), y[a]).score(sc.transform(X[b])),
             "Random Forest": rf(**params["Random Forest"]).fit(X[a], y[a]).predict_proba(X[b])[:, 1]}
        for k in out: out[k].append(float(AP(y[b], s[k])))
        log("cv", f, {k: round(v[-1], 3) for k, v in out.items()})
    return {k: dict(folds=v, mean=float(np.mean(v)), sd=float(np.std(v, ddof=1))) for k, v in out.items()}


def main():
    df = load_clean(); log("rows", df.attrs["n_raw"], "->", len(df), "frauds", int(df.Class.sum()))
    R = dict(n_raw=df.attrs["n_raw"], n_clean=len(df), frauds_clean=int(df.Class.sum()))
    grids = {}
    for scheme in ("chronological", "random"):
        R[scheme], grids[scheme], S, M = run_split(df, scheme)
        if scheme == "chronological": S0, M0 = S, M
        json.dump(R, open(OUT / "results.json", "w"), indent=1)
    te = M0["lab"] == "test"; va = M0["lab"] == "valid"; y = M0["y"]
    T = {k: R["chronological"][k]["test"]["threshold"] for k in S0}
    # prediction table (also used by the app and the figures)
    P = df.loc[te, ["Time", "Amount", "Class"]].copy()
    for k in S0: P[k] = S0[k][1]
    P.to_csv(OUT / "test_predictions.csv")
    Pv = df.loc[va, ["Time", "Amount", "Class"]].copy()
    for k in S0: Pv[k] = S0[k][0]
    Pv.to_csv(OUT / "valid_predictions.csv")
    pickle.dump({k: M0[k] for k in ("scaler", "iforest", "knn", "rf")} | dict(thresholds=T, features=FEATURES), open(OUT / "models.pkl", "wb"))
    for a, b in (("Random Forest", "k-NN"), ("RF + anomaly score", "Random Forest"), ("k-NN", "Isolation Forest")):
        R.setdefault("bootstrap", {})[f"{a} minus {b}"] = bootstrap(y[te], S0[a][1], S0[b][1], T[a], T[b]); log("boot", a, b, R["bootstrap"][f"{a} minus {b}"])
    json.dump(R, open(OUT / "results.json", "w"), indent=1)
    # ablations with the chosen Random Forest and k-NN
    par = {k: R["chronological"][k]["params"] for k in ("Isolation Forest", "k-NN", "Random Forest")}
    tr = M0["lab"] == "train"; X = M0["X"]; ab = {}
    for name, cols in (("without hour features", V + ["log_amount"]), ("without amount", V + ["hour_sin", "hour_cos"]), ("only amount and hour", ["log_amount", "hour_sin", "hour_cos"])):
        j = [FEATURES.index(c) for c in cols]
        m = rf(**par["Random Forest"]).fit(X[tr][:, j], y[tr]); ab[name] = float(AP(y[te], m.predict_proba(X[te][:, j])[:, 1])); log("ablation", name, ab[name])
    m = KNNScratch(**par["k-NN"]).fit(X[tr], y[tr]); ab["k-NN without standardisation"] = float(AP(y[te], m.score(X[te])))
    R["ablation_test_pr_auc"] = ab
    # permutation importance on the test block
    rng = np.random.default_rng(SEED); base = R["chronological"]["Random Forest"]["test"]["pr_auc"]; imp = {}
    for j, f in enumerate(FEATURES):
        d = []
        for _ in range(3):
            Xp = X[te].copy(); Xp[:, j] = rng.permutation(Xp[:, j]); d.append(base - AP(y[te], M0["rf"].predict_proba(Xp)[:, 1]))
        imp[f] = float(np.mean(d))
    R["permutation_importance"] = dict(sorted(imp.items(), key=lambda t: -t[1]))
    json.dump(R, open(OUT / "results.json", "w"), indent=1)
    pd.concat([pd.DataFrame(g).assign(scheme=s) for s, g in grids.items()]).to_csv(OUT / "validation_grid.csv", index=False)
    R["cv5"] = cv(df, par)
    json.dump(R, open(OUT / "results.json", "w"), indent=1); log("done")


if __name__ == "__main__":
    main()
