"""Summarise run_resp_eval.py rows: per split group, mean over seeds of the per-seed group mean,
95 % CI over seeds (t), and the paired gain over 'conv' on response features.
usage: python summarize.py results/parts/*.csv  (writes results/summary.csv, results/per_split.csv)"""
import sys, os, glob
import numpy as np, pandas as pd
from scipy import stats
out = os.path.join(os.path.dirname(__file__), "..", "results")
d = pd.concat([pd.read_csv(f) for f in sys.argv[1:]]).drop_duplicates(["split", "arm", "seed", "features"])
d["group"] = d.split.str.replace(r"-(\d+|L\d)$", "", regex=True)
d["macro_f1"] *= 100
d.groupby(["split", "arm", "features"]).macro_f1.agg(["mean", "std", "count"]).round(2).to_csv(os.path.join(out, "per_split.csv"))
g = d.groupby(["group", "arm", "features", "seed"]).macro_f1.mean().reset_index()
ref = g[(g.arm == "conv") & (g.features == "response")].set_index(["group", "seed"]).macro_f1
rows = []
def ci(x):
    if len(x) < 2: return (np.nan, np.nan)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return (x.mean() - h, x.mean() + h)
for (grp, arm, f), s in g.groupby(["group", "arm", "features"]):
    s = s.set_index("seed").macro_f1
    gain = s - ref.loc[grp].reindex(s.index)
    lo, hi = ci(s.values); glo, ghi = ci(gain.values)
    rows.append(dict(group=grp, arm=arm, features=f, seeds=len(s), macro_f1=round(s.mean(), 1),
                     ci95=f"{lo:.1f} to {hi:.1f}", gain_vs_conv_response=round(gain.mean(), 2),
                     gain_ci95=f"{glo:+.2f} to {ghi:+.2f}"))
r = pd.DataFrame(rows); r.to_csv(os.path.join(out, "summary.csv"), index=False)
print(r.to_string(index=False))
