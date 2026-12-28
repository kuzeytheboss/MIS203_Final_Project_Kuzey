"""Fraud alert assistant - Streamlit application for MIS203, Topic 10.

streamlit run app/app.py      then open the address shown in the terminal (http://localhost:8501)

Streamlit runs this file from top to bottom each time the user changes something.
Results that take long to compute are kept with st.cache_resource (models) and st.cache_data (scores).
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from app_models import load, scores                      # noqa: E402
from decision_support import money, reasons              # noqa: E402

NAMES = ["Random Forest", "k-NN", "Isolation Forest"]
COL = {"Random Forest": "#1C5CAB", "k-NN": "#1BAF7A", "Isolation Forest": "#C8702A"}
PLAIN = {"log_amount": "Amount", "hour_sin": "Time of day (sine)", "hour_cos": "Time of day (cosine)"}
NEED = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
MAX_ROWS = 2000


# ---------- data and models (loaded once) ----------
@st.cache_resource(show_spinner="Training the models once, please wait 1-2 minutes ...")
def get_models():
    return load()


@st.cache_data
def get_results():
    return json.load(open(ROOT / "outputs" / "results.json"))["chronological"], pd.read_csv(ROOT / "outputs" / "test_predictions.csv")


def example_list(limit):
    """18 transactions from the test block, which no model saw during training: 9 frauds (3 of them missed) and 9 legitimate."""
    r = np.random.default_rng(7)
    fraud, legit = PRED.index[PRED["Class"] == 1], PRED.index[PRED["Class"] == 0]
    hit = [i for i in fraud if PRED["Random Forest"][i] >= limit]
    miss = [i for i in fraud if PRED["Random Forest"][i] < limit]
    ex = sorted(int(i) for i in np.r_[r.choice(hit, 6, False), r.choice(miss, 3, False), r.choice(legit, 9, False)])
    return ex, next(n for n, i in enumerate(ex) if i in hit)


# ---------- calculations ----------
@st.cache_data(show_spinner=False)
def check(i, amount, hour):
    """Score test transaction i with the chosen amount and hour, and collect the reasons."""
    x = TEST.loc[i, F].to_numpy(float).copy()
    x[F.index("log_amount")] = np.log1p(amount)
    x[F.index("hour_sin")], x[F.index("hour_cos")] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    s = {n: float(v[0]) for n, v in scores(M, x[None, :]).items()}
    _, why = reasons(x, M["typical"], F, lambda A: M["rf"].predict_proba(A)[:, 1])
    idx, _ = M["knn"].neighbours(M["scaler"].transform(x[None, :]))
    return s, why, M["knn"].k, int(M["knn"].y[idx[0]].sum())


@st.cache_data(show_spinner=False)
def saving_curve(model, review):
    """Net saving at 160 possible alert limits."""
    s = PRED[model].to_numpy()
    grid = np.unique(np.quantile(s[s > np.quantile(s, .97)], np.linspace(0, 1, 160)))
    return grid, [money(Yt, At, s, t, review)["net_saving"] for t in grid]


@st.cache_data(show_spinner=False)
def score_file(d):
    """Score every row of an uploaded table; the highest Random Forest scores come first."""
    h = (d["Time"] % 86400) / 3600
    d = d.assign(log_amount=np.log1p(d["Amount"]), hour_sin=np.sin(2 * np.pi * h / 24), hour_cos=np.cos(2 * np.pi * h / 24))
    s = scores(M, d[F].to_numpy(float))
    o = d[["Time", "Amount"]].copy()
    o.insert(0, "row", d.index)
    for n in NAMES:
        o[n] = s[n].round(4)
    o["decision"] = np.where(s["Random Forest"] >= THR["Random Forest"], "REVIEW", "approve")
    return o.sort_values("Random Forest", ascending=False)


def read_upload(file):
    """Return (table, error message). Rows with missing, non-numeric or negative values are left out."""
    try:
        d = pd.read_csv(file)
    except Exception:
        return None, "This file could not be read as a CSV file."
    miss = [c for c in NEED if c not in d]
    if miss:
        return None, "These columns are missing: " + ", ".join(miss)
    d = d[NEED].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    d = d[d["Amount"] >= 0].head(MAX_ROWS)
    return (d, None) if len(d) else (None, "The file has no usable rows.")


# ---------- the four tabs ----------
def tab_check():
    left, right = st.columns([2, 3], gap="large")
    with left:
        ex, first = example_list(THR["Random Forest"])
        i = st.selectbox("Transaction from the unseen test period", ex, index=first,
                         format_func=lambda j: f"Transaction {j}  |  amount {TEST.Amount[j]:.2f}")
        # the key contains the transaction, so a new transaction brings back its own amount and hour
        amount = st.number_input("Amount (you can change it)", min_value=0.0, value=float(TEST.Amount[i]), key=f"amount_{i}")
        hour = st.slider("Hour in the 24-hour cycle (you can change it)", 0.0, 24.0, round(float((TEST.Time[i] % 86400) / 3600), 1), .1, format="%.1f", key=f"hour_{i}")
        if st.toggle("Show the recorded label", key=f"label_{i}"):
            st.markdown("**Recorded label:** " + ("FRAUD" if TEST.Class[i] == 1 else "legitimate") + " (not used by the models)")
    s, why, k, nf = check(i, amount, hour)
    p, limit = s["Random Forest"], THR["Random Forest"]
    votes = sum(s[n] >= THR[n] for n in NAMES)
    with right:
        if p >= limit:
            st.error("**Send to manual review**", icon="🔴")
        else:
            st.success("**Approve**", icon="🟢")
        st.markdown(f"The main model (Random Forest) gives a fraud score of **{p:.3f}**; its alert limit is **{limit:.3f}**. "
                    f"**{votes} of 3** algorithms raise an alert.")
        text = ["**Why? (rule-based explanation of the computed score)**"]
        for f, v, t, d in why:
            text.append(f"- **{PLAIN.get(f, f)}** is {v:.2f}; a typical legitimate value is {t:.2f}. With the typical value the score would fall by {d:.3f}.")
        if not why:
            text.append("- No single input raises the score noticeably.")
        text.append(f"- Among the {k} most similar past transactions, **{nf}** were fraud.")
        if votes and p < limit:
            text.append("- The algorithms disagree, so a second look is reasonable.")
        st.markdown("\n".join([text[0], ""] + text[1:]))
        st.dataframe(pd.DataFrame([[n, f"{s[n]:.3f}", f"{THR[n]:.3f}", "REVIEW" if s[n] >= THR[n] else "approve"] for n in NAMES],
                                  columns=["Algorithm", "Fraud score (0-1)", "Alert limit", "Decision"]), hide_index=True)
        st.caption("V1-V28 are anonymised by the data owner, so their real meaning is unknown. A score is a warning, not proof of fraud.")


def tab_cost():
    st.markdown("How strict should the alarm be? A lower limit catches more fraud but costs more review time. "
                "**The review cost is your assumption**, not a value from the data.")
    left, right = st.columns([2, 3], gap="large")
    with left:
        model = st.radio("Algorithm", NAMES, horizontal=True)
        s = PRED[model].to_numpy()
        lo, hi = (.3, round(float(s.max()), 2)) if model == "Isolation Forest" else (0.0, 1.0)
        thr = st.slider("Alert limit", lo, hi, round(THR[model], 3), .001, format="%.3f", key=f"limit_{model}")
        review = st.slider("Cost of reviewing one alert", 0, 50, 5)
    m = money(Yt, At, s, thr, review)
    with left:
        st.dataframe(pd.DataFrame([["Alerts to review", f"{m['alerts']:,}"], ["Frauds caught", f"{m['frauds_caught']} of {int(Yt.sum())}"],
                                   ["False alarms", f"{m['false_alarms']:,}"], ["Value of frauds caught", f"{m['value_caught']:,.2f}"],
                                   ["Value of frauds missed", f"{m['value_missed']:,.2f}"], ["Review cost", f"{m['review_cost']:,.2f}"],
                                   ["Net saving", f"{m['net_saving']:,.2f}"]], columns=["Test block result", "Value"]), hide_index=True)
    with right:
        st.markdown("**Net saving at every alert limit** (value of frauds caught minus review cost)")
        grid, net = saving_curve(model, review)
        fig, ax = plt.subplots(figsize=(7, 3.6), dpi=130)
        ax.plot(grid, net, color=COL[model], lw=2); ax.axhline(0, color="#888", lw=.8)
        ax.axvline(thr, color="#333", lw=1, ls="--")
        ax.annotate("your limit", (thr, 1), xycoords=("data", "axes fraction"), xytext=(4, -12), textcoords="offset points", fontsize=8)
        ax.set_xlabel("Alert limit (fraud score)"); ax.set_ylabel("Net saving")
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=.25)
        ax.set_ylim(max(min(net), min(m["net_saving"] - 500, -3000)), max(net) * 1.12 + 1); fig.tight_layout()
        st.pyplot(fig); plt.close(fig)


def tab_compare():
    st.markdown("Results on the last 20 % of the transactions in time order. Note the first row: approving everything is almost always "
                "'accurate', yet it catches no fraud. That is why precision, recall and PR-AUC matter here.")
    rows = []
    for n in ["Baseline"] + NAMES:
        t = RES[n]["test"]
        rows.append([n if n != "Baseline" else "Baseline (approve everything)", *(f"{t[k]:.3f}" for k in ("precision", "recall", "f1", "pr_auc")),
                     f"{t['accuracy']:.4f}", t["tp"], t["fp"], t["fn"]])
    st.dataframe(pd.DataFrame(rows, columns=["Algorithm", "Precision", "Recall", "F1", "PR-AUC", "Accuracy", "Frauds caught", "False alarms", "Frauds missed"]), hide_index=True)
    st.image(str(ROOT / "outputs" / "fig_pr_curves.png"), width=800, caption="Precision-recall curves on the test block; the dots show the chosen alert limits")


def tab_file():
    st.markdown(f"Upload a CSV with the columns Time, V1 ... V28 and Amount (at most {MAX_ROWS:,} rows are scored). No file at hand? Download the sample first.")
    st.download_button("Download the sample file", (ROOT / "data" / "sample_transactions.csv").read_bytes(), "sample_transactions.csv", "text/csv")
    file = st.file_uploader("CSV file", type="csv")
    if file is None:
        return
    d, error = read_upload(file)
    if error:
        st.error(error)
        return
    o = score_file(d)
    st.markdown(f"{len(o):,} rows scored, **{int((o['decision'] == 'REVIEW').sum())}** sent to review. The 50 highest scores are shown.")
    st.dataframe(o.head(50), hide_index=True)
    st.download_button("Download all scores", o.to_csv(index=False).encode(), "scored_transactions.csv", "text/csv", type="primary")


# ---------- page ----------
st.set_page_config(page_title="Fraud Alert Assistant", page_icon="💳", layout="wide")
st.title("Fraud Alert Assistant")
st.markdown("Three algorithms score card transactions. All scores are computed in Python; the text explanations are fixed rules applied to those scores.")

M = get_models()
RES, PRED = get_results()
TEST, F, THR = M["test"], M["features"], M["thresholds"]
Yt, At = PRED["Class"].to_numpy(), PRED["Amount"].to_numpy()

for tab, content in zip(st.tabs(["1  Check a transaction", "2  Alert limit and cost", "3  Compare algorithms", "4  Score a file"]),
                        (tab_check, tab_cost, tab_compare, tab_file)):
    with tab:
        content()
