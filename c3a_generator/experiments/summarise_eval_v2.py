"""Summarise results_long.csv: mean and 95% CI over seeds, and paired gains vs 'real only'.

usage: python experiments/summarise_eval_v2.py OUTDIR
Split groups: lolo (mean of 6), timeblock, misleading (mean of 4). For each seed the group score is the
mean over the group's splits; CI = t-interval over seeds. Paired gain = arm minus 'real only' with the same
seed and splits.
"""
import sys, os
import numpy as np, pandas as pd
from scipy import stats

out = sys.argv[1]
r = pd.read_csv(os.path.join(out, "results_long.csv"))
r["group"] = r.split.str.extract(r"^(lolo|timeblock|misleading)")[0]
g = r.groupby(["group", "arm", "seed"]).macro_f1.mean().reset_index()
ref = g[g.arm == "real only"].set_index(["group", "seed"]).macro_f1
ref_r = g[g.arm == "real only [response features]"].set_index(["group", "seed"]).macro_f1

def ci(x):
    x = np.asarray(x) * 100
    if len(x) < 2:
        return x.mean(), np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h

rows = []
for (grp, arm), d in g.groupby(["group", "arm"]):
    m, lo, hi = ci(d.macro_f1)
    diff = d.set_index("seed").macro_f1 - ref.loc[grp].reindex(d.seed).values
    dm, dlo, dhi = ci(diff.dropna())
    diff_r = d.set_index("seed").macro_f1 - ref_r.loc[grp].reindex(d.seed).values
    rm, rlo, rhi = ci(diff_r.dropna())
    rows.append(dict(group=grp, arm=arm, seeds=len(d), macro_f1=round(m, 1), ci95=f"{lo:.1f} to {hi:.1f}",
                     gain_vs_real=round(dm, 1), gain_ci95=f"{dlo:+.1f} to {dhi:+.1f}",
                     gain_vs_response_only=round(rm, 1), gain_vs_response_ci95=f"{rlo:+.1f} to {rhi:+.1f}"))
s = pd.DataFrame(rows)
order = ["real only [baseline features]", "real only [response features]", "real only", "real + conventional aug",
         "real + C3A (drift+ventilation)", "real + C3A (drift)", "real + C3A (ventilation)",
         "real + conventional aug [response features]", "real + C3A (drift) [response features]"]
s["o"] = s.arm.map({a: i for i, a in enumerate(order)}).fillna(99)
s = s.sort_values(["group", "o"]).drop(columns="o")
s.to_csv(os.path.join(out, "summary.csv"), index=False)
per = (r.groupby(["split", "arm"]).macro_f1.agg(["mean", "std", "count"]) * [100, 100, 1]).round(1).reset_index()
per.to_csv(os.path.join(out, "per_split.csv"), index=False)
print(s.to_string(index=False))
