"""Support layer (not a prediction model): turns computed fraud scores into money, alerts and reasons.

Everything here is a rule or a sum over scores that the three algorithms already produced.
"""
import numpy as np


def money(y, amount, score, thr, review_cost):
    """Net saving = value of the frauds caught minus the cost of reviewing every alert."""
    flag = score >= thr
    caught = float(amount[flag & (y == 1)].sum())
    return dict(alerts=int(flag.sum()), frauds_caught=int((flag & (y == 1)).sum()), false_alarms=int((flag & (y == 0)).sum()),
                frauds_missed=int((~flag & (y == 1)).sum()), value_caught=caught,
                value_missed=float(amount[~flag & (y == 1)].sum()),
                review_cost=float(review_cost * flag.sum()), net_saving=caught - review_cost * float(flag.sum()))


def best_money_threshold(y, amount, score, review_cost):
    """Cut-off with the highest net saving. Use VALIDATION data only."""
    o = np.argsort(-score, kind="stable"); s = score[o]
    net = np.cumsum(amount[o] * y[o]) - review_cost * np.arange(1, len(s) + 1)
    net = np.where(np.r_[s[1:] != s[:-1], True], net, -np.inf)
    i = int(np.argmax(net))
    return float((s[i] + s[min(i + 1, len(s) - 1)]) / 2)


def reasons(x, typical, features, predict, top=3):
    """Replace one input at a time by its typical legitimate value; a large drop in the fraud score = a key indicator."""
    base = float(predict(x[None, :])[0])
    M = np.repeat(x[None, :], len(x), axis=0); np.fill_diagonal(M, typical)
    drop = base - predict(M)
    best = np.argsort(-drop)[:top]
    return base, [(features[i], float(x[i]), float(typical[i]), float(drop[i])) for i in best if drop[i] > 0.005]
