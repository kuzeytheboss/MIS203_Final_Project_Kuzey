# NODE 5 - EVALUATION
# INPUT : the three score tables, concatenated
# WORK  : threshold = best F1 on VALIDATION rows; every measure is then computed on TEST rows
# OUTPUT: table 1 = metrics per model, table 2 = the alerts (flagged test transactions) of the main model
import numpy as np
import pandas as pd
import knime.scripting.io as knio

from sklearn.metrics import average_precision_score, roc_auc_score


def best_f1_threshold(y, s):
    """Cut-off with the highest F1. Called on VALIDATION data only."""
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys)
    f1 = 2 * tp / (np.arange(1, len(ys) + 1) + ys.sum())
    last = np.r_[ss[1:] != ss[:-1], True]             # tied scores cannot be separated
    f1 = np.where(last, f1, -1)
    i = int(np.argmax(f1))
    nxt = ss[i + 1] if i + 1 < len(ss) else ss[i]
    return float((ss[i] + nxt) / 2)


def evaluate(y, s, thr):
    flag = s >= thr
    tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum()); tn = int((~flag & (y == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn)
    const = np.ptp(s) == 0
    return dict(accuracy=(tp + tn) / len(y), precision=p, recall=r,
                f1=2 * tp / (2 * tp + fp + fn),
                pr_auc=float(average_precision_score(y, s)),
                roc_auc=0.5 if const else float(roc_auc_score(y, s)),
                tp=tp, fp=fp, fn=fn, tn=tn, threshold=float(thr))


df = knio.input_tables[0].to_pandas()
rows, thresholds = [], {}
for name, g in df.groupby("model", sort=False):
    v, t = g[g["split"] == "valid"], g[g["split"] == "test"]
    thr = best_f1_threshold(v["Class"].to_numpy(int), v["score"].to_numpy(float))
    m = evaluate(t["Class"].to_numpy(int), t["score"].to_numpy(float), thr)
    thresholds[name] = thr
    pr_valid = float(average_precision_score(v["Class"].to_numpy(int), v["score"].to_numpy(float)))
    rows.append({"model": name, "PR_AUC_valid": pr_valid, "PR_AUC": m["pr_auc"], "ROC_AUC": m["roc_auc"], "precision": m["precision"],
                 "recall": m["recall"], "F1": m["f1"], "accuracy": m["accuracy"], "TP": m["tp"], "FP": m["fp"],
                 "FN": m["fn"], "threshold": thr, "fit_s": float(g["fit_s"].iloc[0]), "predict_s": float(g["predict_s"].iloc[0])})
res = pd.DataFrame(rows).sort_values("PR_AUC_valid", ascending=False).reset_index(drop=True)
print(res.round(4).to_string())
best = res.loc[0, "model"]          # main model = best on VALIDATION, never chosen on test
a = df[(df["model"] == best) & (df["split"] == "test") & (df["score"] >= thresholds[best])]
alerts = a.sort_values("score", ascending=False)[["row", "Time", "Amount", "score", "Class", "model"]].reset_index(drop=True)
knio.output_tables[0] = knio.Table.from_pandas(res)
knio.output_tables[1] = knio.Table.from_pandas(alerts)
