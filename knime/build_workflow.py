"""Builds the KNIME workflow file from the same source code that the Python experiments use.

python knime/build_workflow.py   ->  knime/Fraud_Detection_Topic10.knwf
The model settings are read from outputs/results.json (chosen on the validation block).
"""
import json, re, zipfile
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; T = HERE / "templates"
R = json.load(open(ROOT / "outputs" / "results.json"))["chronological"]
NAME = "Fraud_Detection_Topic10"


def body(fname):
    """Source of a module without its docstring, so that the node contains exactly the same algorithm."""
    s = (ROOT / "src" / fname).read_text()
    return re.sub(r'^""".*?"""\n', "", s, count=1, flags=re.S).replace("import numpy as np\n", "").strip()


PREP = '''# NODE 2 - PREPARE DATA
# INPUT : raw credit card table from the CSV Reader (Time, V1..V28, Amount, Class)
# WORK  : remove exact duplicates, build 3 features, label rows train / valid / test in time order
# OUTPUT: one table with 31 features, Class, Time, Amount, row number and split label
import knime.scripting.io as knio
import numpy as np

df = knio.input_tables[0].to_pandas()
n_raw = len(df)
df = df.drop_duplicates().sort_values("Time", kind="stable").reset_index(drop=True)
hour = (df["Time"] % 86400) / 3600.0
df["log_amount"] = np.log1p(df["Amount"])
df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
a, b = int(len(df) * .6), int(len(df) * .8)
df["split"] = np.where(df.index < a, "train", np.where(df.index < b, "valid", "test"))
df["row"] = np.arange(len(df))
print("rows:", n_raw, "->", len(df), "| frauds:", int(df["Class"].sum()))
print(df.groupby("split")["Class"].agg(["size", "sum"]))
knio.output_tables[0] = knio.Table.from_pandas(df)
'''

HEAD = '''# NODE {no} - {title}
# INPUT : prepared table from node 2
# WORK  : {work}
# OUTPUT: one row per validation and test transaction with the fraud score of this model
import time
import numpy as np
import pandas as pd
import knime.scripting.io as knio
{imp}
{code}


# ---------------------------------------------------------------- run
df = knio.input_tables[0].to_pandas()
FEATURES = [f"V{{i}}" for i in range(1, 29)] + ["log_amount", "hour_sin", "hour_cos"]
X = df[FEATURES].to_numpy(float)
y = df["Class"].to_numpy(int)
train = (df["split"] == "train").to_numpy()
{run}
out = df.loc[~train, ["row", "split", "Time", "Amount", "Class"]].copy()
out["model"] = "{name}"
out["score"] = score
out["fit_s"], out["predict_s"] = round(t1 - t0, 3), round(t2 - t1, 3)
knio.output_tables[0] = knio.Table.from_pandas(out)
'''


def call(p):
    return ", ".join(f"{k}={v!r}" for k, v in p.items())


p_if, p_knn, p_rf = (R[k]["params"] for k in ("Isolation Forest", "k-NN", "Random Forest"))
IF = HEAD.format(no="3a", title="ISOLATION FOREST (own code)", name="Isolation Forest", imp="", code="\n" + body("isolation_forest.py"),
    work="random trees isolate unusual transactions; labels are NOT used for training",
    run=f'''t0 = time.perf_counter()
model = IsolationForestScratch({call(p_if)}, seed=42).fit(X[train])
t1 = time.perf_counter()
score = model.score(X[~train])
t2 = time.perf_counter()''')
KNN = HEAD.format(no="3b", title="k-NEAREST NEIGHBOURS (own code)", name="k-NN", imp="", code="\n" + body("knn.py"),
    work="distance to every training row, vote of the k closest (takes a few minutes)",
    run=f'''mean, sd = X[train].mean(0), X[train].std(0)      # standardise with TRAINING statistics only
Z = (X - mean) / sd
t0 = time.perf_counter()
model = KNNScratch({call(p_knn)}).fit(Z[train], y[train])
t1 = time.perf_counter()
score = model.score(Z[~train])
t2 = time.perf_counter()''')
RF = HEAD.format(no="3c", title="RANDOM FOREST (scikit-learn)", name="Random Forest", imp="from sklearn.ensemble import RandomForestClassifier", code="",
    work="200 decision trees on random samples; score = average fraud vote",
    run=f'''t0 = time.perf_counter()
model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42, {call(p_rf)}).fit(X[train], y[train])
t1 = time.perf_counter()
score = model.predict_proba(X[~train])[:, 1]
t2 = time.perf_counter()''')
EVAL = '''# NODE 5 - EVALUATION
# INPUT : the three score tables, concatenated
# WORK  : threshold = best F1 on VALIDATION rows; every measure is then computed on TEST rows
# OUTPUT: table 1 = metrics per model, table 2 = the alerts (flagged test transactions) of the main model
import numpy as np
import pandas as pd
import knime.scripting.io as knio

''' + body("metrics.py") + '''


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
'''
METRIC_COLS = ["model", "PR_AUC_valid", "PR_AUC", "ROC_AUC", "precision", "recall", "F1", "accuracy", "TP", "FP", "FN", "threshold", "fit_s", "predict_s"]


def attr(s):
    assert "%%" not in s
    s = escape(s, {'"': "&quot;"})
    return s.replace("\n", "%%00010").replace("\t", "%%00009")


def note(xml, text):
    """Replace or insert the label shown under a node."""
    n = f'''    <config key="nodeAnnotation">
        <entry key="text" type="xstring" value="{attr(text)}"/>
        <entry key="contentType" type="xstring" value="text/plain"/>
        <entry key="bgcolor" type="xint" value="16777215"/>
        <entry key="x-coordinate" type="xint" value="0"/>
        <entry key="y-coordinate" type="xint" value="0"/>
        <entry key="width" type="xint" value="0"/>
        <entry key="height" type="xint" value="0"/>
        <entry key="alignment" type="xstring" value="CENTER"/>
        <entry key="borderSize" type="xint" value="0"/>
        <entry key="borderColor" type="xint" value="0"/>
        <entry key="defFontSize" type="xint" value="-1"/>
        <entry key="annotation-version" type="xint" value="20230412"/>
        <config key="styles"/>
    </config>
'''
    xml = re.sub(r'    <config key="nodeAnnotation">.*?\n    </config>\n', "", xml, flags=re.S)
    return xml.replace('    <entry key="customDescription"', n + '    <entry key="customDescription"', 1)


def reset(xml, ports):
    """Mark a node as not executed: state IDLE and empty output ports."""
    xml = re.sub(r'(<entry key="state" type="xstring" value=")\w+', r"\1IDLE", xml)
    xml = xml.replace('<entry key="hasContent" type="xboolean" value="true"/>', '<entry key="hasContent" type="xboolean" value="false"/>')
    p = "".join(f'''        <config key="port_{i}">
            <entry key="index" type="xint" value="{i}"/>
            <entry key="port_dir_location" type="xstring" isnull="true" value=""/>
        </config>
''' for i in range(1, ports + 1))
    new = f'    <config key="ports">\n{p}    </config>\n' if ports else '    <config key="ports"/>\n'
    xml = re.sub(r'    <config key="ports"/>\n|    <config key="ports">.*?\n    </config>\n', lambda m: new, xml, flags=re.S)
    return re.sub(r'(<entry key="file_store_id" type="xstring") value="[^"]+"/>', r'\1 isnull="true" value=""/>', xml)


def python_node(script, label, n_out=1):
    x = (T / "py.xml").read_text()
    x = re.sub(r'(<entry key="script" type="xstring" value=")[^"]*', lambda m: m.group(1) + attr(script), x)
    if n_out == 2:
        one = '''            <config key="port_0">
                <entry key="object_class" type="xstring" value="org.knime.core.node.BufferedDataTable"/>
            </config>
'''
        head = '        <config key="Output table">\n' + one
        assert head in x
        x = x.replace(head, head + one.replace("port_0", "port_1"))
    return note(reset(x, n_out), label)


def csv_reader():
    x = (T / "csvcc.xml").read_text()
    old = re.search(r'<entry key="path" type="xstring" value="([^"]+creditcard\.csv)"/>', x).group(1)
    x = x.replace(old, "creditcard.csv")
    x = x.replace('<entry key="file_system_type" type="xstring" value="LOCAL"/>',
                  '<entry key="file_system_type" type="xstring" value="RELATIVE"/>\n                    <entry key="file_system_specifier" type="xstring" value="knime.workflow.data"/>')
    x = re.sub(r'(convenience_fs_category" type="xstring" value=")\w+', r"\1RELATIVE", x)
    x = re.sub(r'(relative_to" type="xstring" value=")[^"]*', r"\1knime.workflow.data", x)
    c = iter(range(31))                                   # keep the columns in file order
    x = re.sub(r'(<entry key="position" type="xint" value=")\d+', lambda m: m.group(1) + str(next(c, 31)), x)
    return note(reset(x, 1), "1 Raw data%creditcard.csv".replace("%", "\n"))


def table_view(cols, title, label):
    x = (T / "tv.xml").read_text()
    sel = f'                    <entry key="array-size" type="xint" value="{len(cols)}"/>\n' + "".join(
        f'                    <entry key="{i}" type="xstring" value="{c}"/>\n' for i, c in enumerate(cols))
    x = re.sub(r'(<config key="manuallySelected">\n).*?(                </config>)', lambda m: m.group(1) + sel + m.group(2), x, flags=re.S)
    x = x.replace('includeUnknownColumns" type="xboolean" value="false"', 'includeUnknownColumns" type="xboolean" value="true"')
    x = x.replace('value="Table View"/>\n        <entry key="showTableSize"', f'value="{title}"/>\n        <entry key="showTableSize"')
    return note(reset(x, 0), label)


def csv_writer():
    x = (T / "cw.xml").read_text()
    x = re.sub(r'    <config key="variables">.*?\n    </config>\n', "", x, flags=re.S)
    x = x.replace("cRaf\\cRaf_results.csv", "knime_metrics.csv").replace('overwritten_by_variable" type="xboolean" value="true"', 'overwritten_by_variable" type="xboolean" value="false"')
    return note(reset(x, 0), "Save metrics\nknime_metrics.csv")


cat = (T / "cat.xml").read_text()
cat = cat.replace('        <config key="input"/>\n', '        <config key="input">\n            <config key="port_0">\n                <entry key="object_class" type="xstring" value="org.knime.core.node.BufferedDataTable"/>\n            </config>\n        </config>\n')
NODES = {  # id: (type, xml, x, y)
    1: ("CSV Reader", csv_reader(), 80, 260),
    2: ("Python Script", python_node(PREP, "2 Prepare data\nduplicates, features, split"), 260, 260),
    3: ("Python Script", python_node(IF, "3a Isolation Forest\n(own code)"), 480, 100),
    4: ("Python Script", python_node(KNN, "3b k-NN\n(own code)"), 480, 260),
    5: ("Python Script", python_node(RF, "3c Random Forest\n(scikit-learn)"), 480, 420),
    6: ("Concatenate", note(reset(cat, 1), "4 Collect scores"), 700, 260),
    7: ("Python Script", python_node(EVAL, "5 Evaluate\nthreshold on validation, metrics on test", 2), 880, 260),
    8: ("Table View", table_view(METRIC_COLS, "Model comparison (test block)", "6a Metrics table"), 1100, 120),
    9: ("CSV Writer", csv_writer(), 1100, 260),
    10: ("Table View", table_view(["row", "Time", "Amount", "score", "Class", "model"], "Alerts of the main model", "6b Alert list"), 1100, 420)}
LINKS = [(1, 1, 2, 1), (2, 1, 3, 1), (2, 1, 4, 1), (2, 1, 5, 1), (3, 1, 6, 1), (4, 1, 6, 2), (5, 1, 6, 3), (6, 1, 7, 1), (7, 1, 8, 1), (7, 1, 9, 1), (7, 2, 10, 1)]


def annotation(i, text, x, y, w, h, color):
    return f'''        <config key="annotation_{i}">
            <entry key="text" type="xstring" value="{attr(text)}"/>
            <entry key="contentType" type="xstring" value="text/plain"/>
            <entry key="bgcolor" type="xint" value="{color}"/>
            <entry key="x-coordinate" type="xint" value="{x}"/>
            <entry key="y-coordinate" type="xint" value="{y}"/>
            <entry key="width" type="xint" value="{w}"/>
            <entry key="height" type="xint" value="{h}"/>
            <entry key="alignment" type="xstring" value="LEFT"/>
            <entry key="borderSize" type="xint" value="2"/>
            <entry key="borderColor" type="xint" value="1521500"/>
            <entry key="defFontSize" type="xint" value="-1"/>
            <entry key="annotation-version" type="xint" value="20230412"/>
            <config key="styles"/>
        </config>
'''


ANN = [("INPUT AND PREPARATION", 40, 20, 370, 540), ("ALGORITHMS (Python)", 430, 20, 210, 540), ("EVALUATION", 660, 20, 380, 540), ("OUTPUTS", 1060, 20, 180, 540)]


def workflow():
    n = "".join(f'''        <config key="node_{i}">
            <entry key="id" type="xint" value="{i}"/>
            <entry key="node_settings_file" type="xstring" value="{t} (#{i})/settings.xml"/>
            <entry key="node_is_meta" type="xboolean" value="false"/>
            <entry key="node_type" type="xstring" value="NativeNode"/>
            <entry key="ui_classname" type="xstring" value="org.knime.core.node.workflow.NodeUIInformation"/>
            <config key="ui_settings">
                <config key="extrainfo.node.bounds">
                    <entry key="array-size" type="xint" value="4"/>
                    <entry key="0" type="xint" value="{x}"/>
                    <entry key="1" type="xint" value="{y}"/>
                    <entry key="2" type="xint" value="100"/>
                    <entry key="3" type="xint" value="76"/>
                </config>
            </config>
        </config>
''' for i, (t, _, x, y) in NODES.items())
    c = "".join(f'''        <config key="connection_{k}">
            <entry key="sourceID" type="xint" value="{a}"/>
            <entry key="destID" type="xint" value="{d}"/>
            <entry key="sourcePort" type="xint" value="{p}"/>
            <entry key="destPort" type="xint" value="{q}"/>
        </config>
''' for k, (a, p, d, q) in enumerate(LINKS))
    ann = "".join(annotation(i, t, x, y, w, h, 16777215) for i, (t, x, y, w, h) in enumerate(ANN))
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<config xmlns="http://www.knime.org/2008/09/XMLConfig" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://www.knime.org/2008/09/XMLConfig http://www.knime.org/XMLConfig_2008_09.xsd" key="workflow.knime">
    <entry key="created_by" type="xstring" value="5.5.1.v202507241550"/>
    <entry key="created_by_nightly" type="xboolean" value="false"/>
    <entry key="version" type="xstring" value="5.1.0"/>
    <entry key="name" type="xstring" isnull="true" value=""/>
    <config key="authorInformation">
        <entry key="authored-by" type="xstring" value="MIS203"/>
        <entry key="authored-when" type="xstring" value="2026-12-27 20:00:00 +0300"/>
        <entry key="lastEdited-by" type="xstring" value="MIS203"/>
        <entry key="lastEdited-when" type="xstring" value="2026-12-27 20:00:00 +0300"/>
    </config>
    <entry key="customDescription" type="xstring" isnull="true" value=""/>
    <entry key="state" type="xstring" value="IDLE"/>
    <config key="workflow_credentials"/>
    <config key="annotations">
{ann}    </config>
    <config key="nodes">
{n}    </config>
    <config key="connections">
{c}    </config>
    <config key="workflow_editor_settings">
        <entry key="workflow.editor.snapToGrid" type="xboolean" value="true"/>
        <entry key="workflow.editor.ShowGrid" type="xboolean" value="false"/>
        <entry key="workflow.editor.gridX" type="xint" value="20"/>
        <entry key="workflow.editor.gridY" type="xint" value="20"/>
        <entry key="workflow.editor.zoomLevel" type="xdouble" value="1.0"/>
        <entry key="workflow.editor.curvedConnections" type="xboolean" value="true"/>
        <entry key="workflow.editor.connectionWidth" type="xint" value="2"/>
    </config>
</config>
'''


META = '''<?xml version="1.0" encoding="UTF-8"?>
<workflow-metadata xmlns="http://www.knime.org/core/node/workflow/metadata/v1.0" content-type="text/plain">
  <created>2026-12-27T20:00:00.000+03:00</created>
  <last-modified>2026-12-27T20:00:00.000+03:00</last-modified>
  <description>MIS203 Topic 10 - Financial transaction anomalies. CSV data, preparation, three algorithms, evaluation, outputs.</description>
</workflow-metadata>
'''
if __name__ == "__main__":
    for f, s in (("node2_prepare", PREP), ("node3a_isolation_forest", IF), ("node3b_knn", KNN), ("node3c_random_forest", RF), ("node5_evaluation", EVAL)):
        (HERE / "node_scripts" / f"{f}.py").write_text(s)
    with zipfile.ZipFile(HERE / f"{NAME}.knwf", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr(f"{NAME}/workflow.knime", workflow())
        z.writestr(f"{NAME}/workflow-metadata.xml", META)
        for i, (t, x, *_ ) in NODES.items():
            z.writestr(f"{NAME}/{t} (#{i})/settings.xml", x)
        z.write(ROOT / "data" / "creditcard.csv", f"{NAME}/data/creditcard.csv")
    print("written", (HERE / f"{NAME}.knwf").stat().st_size // 10**6, "MB")
