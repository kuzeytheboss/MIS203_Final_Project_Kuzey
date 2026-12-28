# NODE 2 - PREPARE DATA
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
