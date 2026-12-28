"""Alert limit chosen for F1 or for money (validation rows), then applied to the test rows.
python src/cost_analysis.py   ->  outputs/cost_analysis.csv, outputs/error_cases.csv"""
import json
import pandas as pd
from prepare import ROOT
from decision_support import money, best_money_threshold
O = ROOT / "outputs"; R = json.load(open(O / "results.json"))["chronological"]
v, t = pd.read_csv(O / "valid_predictions.csv"), pd.read_csv(O / "test_predictions.csv")
N = ["Random Forest", "k-NN", "Isolation Forest"]; rows = []
for c in (2, 5, 10):                                   # assumed cost of reviewing one alert
    for n in N:
        for rule, thr in (("F1", R[n]["test"]["threshold"]), ("money", best_money_threshold(v.Class.to_numpy(), v.Amount.to_numpy(), v[n].to_numpy(), c))):
            rows.append(dict(review_cost_each=c, model=n, limit_rule=rule, limit=thr, **money(t.Class.to_numpy(), t.Amount.to_numpy(), t[n].to_numpy(), thr, c)))
pd.DataFrame(rows).to_csv(O / "cost_analysis.csv", index=False)
thr = {n: R[n]["test"]["threshold"] for n in N}
rf = t["Random Forest"] >= thr["Random Forest"]
e = pd.concat([t[(t.Class == 1) & ~rf].assign(error="missed fraud"), t[(t.Class == 0) & rf].assign(error="false alarm")]).sort_values("Random Forest")
e.to_csv(O / "error_cases.csv", index=False)
if __name__ == "__main__":
    pd.set_option("display.width", 250); print(pd.DataFrame(rows).round(3).to_string()); print(e.round(3).to_string())
    f = t[t.Class == 1]; print("fraud value", f.Amount.sum(), len(f)); print({n: int((f[n] >= thr[n]).sum()) for n in N}); print("missed by both supervised", int(((f["Random Forest"] < thr["Random Forest"]) & (f["k-NN"] < thr["k-NN"])).sum()), "union caught", int(((f["Random Forest"] >= thr["Random Forest"]) | (f["k-NN"] >= thr["k-NN"])).sum()))
    a = {n: t.sort_values(n, ascending=False).head(100).Class.sum() for n in N}; print("frauds in top 100", a)
