"""Evaluation measures and threshold selection, identical for every model."""
import numpy as np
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
