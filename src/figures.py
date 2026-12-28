"""Draws the report figures from outputs/. python src/figures.py"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import precision_recall_curve
from prepare import ROOT

O = ROOT / "outputs"; R = json.load(open(O / "results.json")); C = R["chronological"]
N = ["Random Forest", "k-NN", "Isolation Forest"]
COL = {"Random Forest": "#1C5CAB", "k-NN": "#1BAF7A", "Isolation Forest": "#C8702A"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
P = pd.read_csv(O / "test_predictions.csv"); y = P.Class.to_numpy()


def pr_curves():
    f, ax = plt.subplots(figsize=(6.4, 3.0), dpi=200)
    pos = {"Random Forest": (.30, 1.03), "k-NN": (.02, .86), "Isolation Forest": (.13, .22)}
    for n in N:
        p, r, _ = precision_recall_curve(y, P[n]); ax.step(r, p, where="post", color=COL[n], lw=2, label=f"{n} (PR-AUC {C[n]['test']['pr_auc']:.3f})")
        t = C[n]["test"]; ax.plot(t["recall"], t["precision"], "o", ms=8, color=COL[n], mec="white", mew=1.5)
    ax.set(xlabel="Recall (share of frauds caught)", ylabel="Precision (share of correct alerts)", xlim=(-.012, 1), ylim=(0, 1.05)); ax.grid(alpha=.2)
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(.0, .42)); f.tight_layout(); f.savefig(O / "fig_pr_curves.png"); plt.close(f)


def validation():
    f, ax = plt.subplots(figsize=(6.4, 2.5), dpi=200); w = .25
    S = [("Time order", [C[n]["test"]["pr_auc"] for n in N], None), ("Random split", [R["random"][n]["test"]["pr_auc"] for n in N], None), ("5-fold CV (mean, SD)", [R["cv5"][n]["mean"] for n in N], [R["cv5"][n]["sd"] for n in N])]
    for i, n in enumerate(N):
        for j, (_, v, e) in enumerate(S):
            ax.bar(j + (i - 1) * w, v[i], w * .92, color=COL[n], label=n if j == 0 else None, yerr=e[i] if e else None, error_kw=dict(lw=1, capsize=2, ecolor="#444"))
            ax.text(j + (i - 1) * w, v[i] + (e[i] if e else 0) + .015, f"{v[i]:.2f}", ha="center", fontsize=8, color="#333")
    ax.set_xticks(range(3), [s[0] for s in S]); ax.set_ylabel("PR-AUC"); ax.set_ylim(0, 1.08); ax.grid(axis="y", alpha=.2); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="lower center", bbox_to_anchor=(.5, 1.0)); f.tight_layout(); f.savefig(O / "fig_validation.png"); plt.close(f)


def architecture():
    B = [("Card data", "284,807 rows\nCSV"), ("Preparation", "duplicates,\nfeatures, split"), ("Algorithms", "Isolation Forest\nk-NN\nRandom Forest"), ("Evaluation", "threshold, PR-AUC,\nF1, errors, time"), ("Support layer", "reasons, alert\nlimit, cost"), ("Streamlit app", "check, compare,\nscore a file")]
    f, ax = plt.subplots(figsize=(11.6, 2.0), dpi=200); ax.axis("off"); ax.set_xlim(0, 96); ax.set_ylim(0, 17.5)
    for i, (t, s) in enumerate(B):
        x = .5 + i * 16; dark = i == 5
        ax.add_patch(FancyBboxPatch((x, 1), 13, 11.5, boxstyle="round,pad=0,rounding_size=1", fc="#16365C" if dark else "#E8EFF7", ec="#16365C", lw=1))
        ax.text(x + 6.5, 10.4, t, ha="center", va="center", fontsize=9.6, weight="bold", color="white" if dark else "#16365C"); ax.text(x + 6.5, 5.3, s, ha="center", va="center", fontsize=8.6, color="white" if dark else "#333", linespacing=1.25)
        if i < 5: ax.annotate("", (x + 15.8, 6.7), (x + 13.2, 6.7), arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.2))
    ax.plot([.5, .5, 61.5, 61.5], [13.6, 14.4, 14.4, 13.6], color="#C8702A", lw=1.3); ax.text(31, 15.9, "executable KNIME workflow (same Python code in the nodes)", ha="center", va="center", fontsize=8, color="#8a4a17")
    f.savefig(O / "fig_architecture.png", bbox_inches="tight", pad_inches=.04); plt.close(f)


if __name__ == "__main__":
    for f in (pr_curves, architecture) + (() if "cv5" not in R else (validation,)): f()
