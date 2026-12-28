# MIS203 Topic 10 - Financial Transaction Anomalies

Three algorithms give card transactions a fraud score. Isolation Forest and k-NN are written from scratch; Random Forest comes from scikit-learn.

## Folders
| Folder | Content |
|---|---|
| `docs/` | Final report, project proposal, literature review, data dictionary (in the course submission only, not in the GitHub repository) |
| `data/` | `sample_transactions.csv` (small file to try in the app). The raw file `creditcard.csv` is stored inside the KNIME workflow and is copied here automatically on first use |
| `src/` | Python source code |
| `knime/` | `Fraud_Detection_Topic10.knwf` (workflow, data included), the node scripts and the script that builds the file |
| `app/` | Streamlit application |
| `outputs/` | Results, predictions and figures used in the report |

## Run the application
```
pip install -r requirements.txt
streamlit run app/app.py
```
The first start trains the models once (a few minutes). The page opens in the browser; otherwise go to http://localhost:8501.

![The application: a transaction of 0.77 is sent to manual review, with the reasons](outputs/app_screenshot.png)

## Run the KNIME workflow
1. Open KNIME Analytics Platform (5.5 or newer) and import `knime/Fraud_Detection_Topic10.knwf`.
2. If KNIME asks for missing extensions, install **KNIME Python Integration** and **KNIME Views**, then restart.
3. Press **Execute all**. The k-NN and Random Forest nodes take several minutes.
4. Open the two Table View nodes to see the metrics and the alert list.

The node scripts were tested in workflow order outside KNIME with a small replacement for `knime.scripting.io`. The workflow was then executed in KNIME Analytics Platform 5.12.1 and gave the same metrics (`outputs/knime_metrics.csv`). Random Forest values can differ slightly if KNIME uses another scikit-learn version.

## Repeat the experiments
```
python src/experiments.py      # about one hour on two CPU cores
python src/cost_analysis.py
python src/figures.py
python knime/build_workflow.py
```
Random seed: 42.

## Source files
| File | Purpose |
|---|---|
| `prepare.py` | Cleaning, features, time-ordered or random split, standardisation |
| `isolation_forest.py` | Isolation Forest from scratch |
| `knn.py` | k-NN from scratch |
| `metrics.py` | Alert limit (best F1 on validation data) and all measures |
| `experiments.py` | Parameter search, tests, cross-validation, bootstrap, ablations |
| `decision_support.py` | Rule-based reasons and cost calculation |
| `cost_analysis.py`, `figures.py`, `app_models.py` | Cost table and error cases, report figures, models for the app |

Data: Machine Learning Group ULB, *Credit Card Fraud Detection*, Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud. The database is available under the Open Database License (ODbL, https://opendatacommons.org/licenses/odbl/1-0/) and its contents under the Database Contents License (DbCL, https://opendatacommons.org/licenses/dbcl/1-0/). The copy in the KNIME workflow, the sample file and the prediction files in `outputs/` come from this database.
