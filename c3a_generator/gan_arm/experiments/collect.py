"""Merge GAN-arm run outputs into eval_v2 long format and a summary table.

usage: python collect.py wt5.npz OUT_CSV RUN_DIR [RUN_DIR ...]
"""
import sys, os
sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "..")]
import numpy as np, pandas as pd
from c3a import load
from c3a.splits import get_splits

npz, out, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
meta = load(npz).meta
sizes = {n: (int(tr.sum()), int(te.sum())) for n, tr, te in get_splits(meta)}
raw = pd.concat([pd.read_csv(os.path.join(d, "results_raw.csv")) for d in dirs if os.path.exists(os.path.join(d, "results_raw.csv"))])
pl = pd.concat([pd.read_csv(os.path.join(d, "plausibility.csv")) for d in dirs if os.path.exists(os.path.join(d, "plausibility.csv"))])
raw = raw[raw.arm.str.contains("cGAN")].drop_duplicates(["split", "arm", "seed"], keep="first")
pl = pl[pl.arm.str.contains("cGAN")].drop_duplicates(["split", "arm", "seed"], keep="first")
df = raw.merge(pl[["split", "arm", "seed", "generated", "pass_rate", "baseline_gas_leak_f1"]], on=["split", "arm", "seed"], how="left")
df["n_real_train"] = df.split.map(lambda s: sizes[s][0]); df["n_test"] = df.split.map(lambda s: sizes[s][1])
df = df.rename(columns={"n_synth_kept": "n_synth", "pass_rate": "synth_pass_rate"})
cols = ["split", "arm", "seed", "macro_f1", "acc", "n_real_train", "n_synth", "synth_pass_rate", "n_test"]
df[cols].to_csv(out, index=False)
df.to_csv(out.replace(".csv", "_with_leak.csv"), index=False)
print(df.groupby(["arm", "split"]).macro_f1.agg(["mean", "std", "count"]).mul([100, 100, 1]).round(1).to_string())
