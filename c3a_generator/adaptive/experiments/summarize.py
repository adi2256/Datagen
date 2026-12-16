"""Tables and figures from adaptive/results/parts/*/results_raw.jsonl.

usage: python adaptive/experiments/summarize.py adaptive/results
Uncertainty: per seed, average the splits in a group; report mean and 95 % t-interval over seeds.
Differences vs static C3A are paired by (split, seed).
"""
import sys, os, glob
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
res = pd.concat([pd.read_json(f, lines=True) for f in glob.glob(f"{out}/parts/*/results_raw.jsonl")])
res = res.drop_duplicates(["split", "seed", "arm"], keep="last")
res["group"] = res.split.str.extract(r"^(lolo|timeblock|misleading)")[0]
res.to_csv(f"{out}/results_all.csv", index=False)
BASE_ARMS = ["real only", "real + conventional aug", "real + static C3A (drift)",
             "real + adaptive C3A (random cells)", "real + adaptive C3A (error)",
             "real + adaptive C3A (entropy)", "real + adaptive C3A (confusion)"]
ARMS = [a + suf for suf in ["", " [response features]"] for a in BASE_ARMS if a + suf in set(res.arm)]
GROUPS = [("lolo", "Leave one distance out (6)"), ("timeblock", "Time block (1)"),
          ("misleading", "Date shortcut misleads (4)")]


def ci(v):
    v = np.asarray(v, float); n = len(v)
    if n < 2:
        return v.mean(), np.nan
    return v.mean(), stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)


rows = []
for g, gname in GROUPS:
    sub = res[res.group == g]
    if sub.empty:
        continue
    # only splits that every arm in this group has finished for all its seeds, so means are comparable
    cnt = sub.groupby(["arm", "split"]).seed.nunique().unstack()
    full = cnt.columns[(cnt.fillna(0) == cnt.max().max()).all(axis=0)] if len(cnt) else []
    sub = sub[sub.split.isin(full)]
    if sub.empty:
        continue
    per_seed = sub.groupby(["arm", "seed"]).macro_f1.mean().unstack()
    ref = per_seed.loc["real + static C3A (drift)"] if "real + static C3A (drift)" in per_seed.index else None
    ref_r = per_seed.loc["real only [response features]"] if "real only [response features]" in per_seed.index else None
    for arm in ARMS:
        if arm not in per_seed.index:
            continue
        s = per_seed.loc[arm].dropna()
        m, h = ci(100 * s)
        row = dict(group=gname, arm=arm, seeds=len(s), splits=sub[sub.arm == arm].split.nunique(),
                   macro_f1=round(m, 2), ci95=round(h, 2))
        if ref is not None:
            d = 100 * (s - ref.reindex(s.index)).dropna()
            dm, dh = ci(d)
            row.update(vs_static=round(dm, 2), vs_static_ci95=round(dh, 2),
                       p_paired=round(stats.ttest_1samp(d, 0).pvalue, 3) if len(d) > 1 and d.std() > 0 else np.nan)
        if ref_r is not None:
            d = 100 * (s - ref_r.reindex(s.index)).dropna()
            row.update(vs_response_only=round(ci(d)[0], 2), vs_response_only_ci95=round(ci(d)[1], 2))
        rows.append(row)
    rows[-1]["splits_used"] = ";".join(sorted(full))
tab = pd.DataFrame(rows)
tab.to_csv(f"{out}/summary.csv", index=False)
per_split = (100 * res.groupby(["split", "arm"]).macro_f1.mean()).unstack().reindex(columns=ARMS).round(1)
order = sorted(per_split.index, key=lambda s: (["lolo", "timeblock", "misleading"].index(s.split("-")[0]), s))
per_split = per_split.loc[order]
sd = (100 * res.groupby(["split", "arm"]).macro_f1.std()).unstack().reindex(columns=ARMS).loc[order].round(1)
with open(f"{out}/results_table.md", "w") as f:
    f.write("## Macro-F1 (%) by split group, mean over seeds, 95 % CI over seeds\n\n")
    f.write(tab.to_markdown(index=False) + "\n\n")
    f.write("## Macro-F1 (%) per split, mean over seeds (sd in second table)\n\n")
    f.write(per_split.to_markdown() + "\n\n" + sd.to_markdown() + "\n")
print(tab.to_string(index=False)); print(per_split.to_string())

# per-class F1 on the misleading splits
fc = [c for c in res.columns if c.startswith("f1_")]
pc = (100 * res[res.group == "misleading"].groupby("arm")[fc].mean()).reindex(ARMS).round(1)
pc.to_csv(f"{out}/per_class_misleading.csv"); print(pc.to_string())

# ---- figure 1: dot + CI per arm, one panel per split group (one shared x scale per panel)
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
FIG_ARMS = [a for a in ["real only", "real + conventional aug", "real + static C3A (drift)",
                        "real + adaptive C3A (error)", "real + adaptive C3A (confusion)",
                        "real only [response features]", "real + conventional aug [response features]"]
            if a in ARMS]
TXT, TXT2 = "#191919", "#666666"
gs = [(g, n) for g, n in GROUPS if (tab.group == n).any()]
fig, axes = plt.subplots(1, len(gs), figsize=(4.2 * len(gs), 3.6), sharey=True)
axes = np.atleast_1d(axes)
for ax, (g, n) in zip(axes, gs):
    t = tab[tab.group == n].set_index("arm")
    for i, arm in enumerate(FIG_ARMS):
        if arm not in t.index:
            continue
        y = len(FIG_ARMS) - 1 - i
        ax.errorbar(t.macro_f1[arm], y, xerr=t.ci95[arm] if np.isfinite(t.ci95[arm]) else None,
                    fmt="o", ms=8, color=COL[i], ecolor=COL[i], elinewidth=2, capsize=0,
                    mec="white", mew=2)
        ax.text(t.macro_f1[arm], y + 0.28, f"{t.macro_f1[arm]:.1f}", ha="center", va="bottom",
                fontsize=8, color=TXT)
    ax.set_title(n, fontsize=10, color=TXT, loc="left")
    ax.grid(axis="x", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb"); ax.tick_params(colors=TXT2, labelsize=8, length=0)
    ax.set_xlabel("macro-F1 (%)", fontsize=8, color=TXT2)
    t = t.loc[[a for a in FIG_ARMS if a in t.index]]
    lo = min(t.macro_f1 - t.ci95.fillna(0)); hi = max(t.macro_f1 + t.ci95.fillna(0))
    pad = max(0.5, 0.15 * (hi - lo)); ax.set_xlim(lo - pad, hi + pad)
axes[0].set_yticks(range(len(FIG_ARMS)))
axes[0].set_yticklabels([a.replace("real + ", "+ ").replace(" [response features]", " [response feat.]")
                         for a in FIG_ARMS][::-1], fontsize=8, color=TXT)
axes[0].set_ylim(-0.6, len(FIG_ARMS) - 0.3)
fig.suptitle("Gas classifier under unseen conditions: mean over seeds, bars = 95 % CI", fontsize=10,
             color=TXT, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(f"{out}/fig_adaptive_comparison.png", dpi=160); plt.close(fig)

# ---- figure 2: where the error-guided loop put its budget (share vs uniform), misleading splits
ap = f"{out}/parts"
al = pd.concat([pd.read_csv(f) for f in glob.glob(f"{ap}/*/adaptive_allocation.csv")]) if glob.glob(
    f"{ap}/*/adaptive_allocation.csv") else None
if al is not None:
    al.to_csv(f"{out}/adaptive_allocation_all.csv", index=False)
    a = al[al.split.str.startswith("misleading") & (al.arm == "real + adaptive C3A (confusion)")]
    if len(a):
        share = a.groupby(["gas", "donor_gas"]).allocated.sum()
        share = share / share.sum()
        u = a.groupby(["gas", "donor_gas"]).size(); u = u / u.sum()
        ratio = (share / u).unstack()
        gl = [s.split("_")[0] for s in ratio.index]; dl = [s.split("_")[0] for s in ratio.columns]
        fig, ax = plt.subplots(figsize=(5.2, 4))
        from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("div", ["#00a888", "#efefef", "#f47230"])
        v = np.nanmax(np.abs(np.log2(ratio.values)))
        im = ax.imshow(np.log2(ratio.values), cmap=cmap, norm=TwoSlopeNorm(0, -v, v))
        for i in range(ratio.shape[0]):
            for j in range(ratio.shape[1]):
                if np.isfinite(ratio.values[i, j]):
                    ax.text(j, i, f"{ratio.values[i, j]:.2f}x", ha="center", va="center", fontsize=8, color=TXT)
        ax.set_xticks(range(len(dl))); ax.set_xticklabels(dl, fontsize=8, color=TXT)
        ax.set_yticks(range(len(gl))); ax.set_yticklabels(gl, fontsize=8, color=TXT)
        ax.set_xlabel("drift donor: recording period of which gas", fontsize=8, color=TXT2)
        ax.set_ylabel("generated gas", fontsize=8, color=TXT2)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title("Confusion-guided budget vs uniform (misleading splits, all seeds)", fontsize=9, color=TXT, loc="left")
        cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.set_label("log2 share vs uniform", fontsize=8, color=TXT2)
        cb.ax.tick_params(labelsize=7, colors=TXT2); cb.outline.set_visible(False)
        fig.tight_layout(); fig.savefig(f"{out}/fig_adaptive_allocation.png", dpi=160); plt.close(fig)
        ratio.round(3).to_csv(f"{out}/allocation_ratio_misleading.csv")
        print(ratio.round(2).to_string())
