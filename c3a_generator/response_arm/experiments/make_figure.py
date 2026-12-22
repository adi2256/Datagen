"""Bar chart of macro-F1 by split group (response features). usage: python make_figure.py"""
import os
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
here = os.path.join(os.path.dirname(__file__), "..", "results")
s = pd.read_csv(os.path.join(here, "summary.csv"))
s = s[s.features == "response"]
arms = [("real", "Real data only"), ("conv", "Real + simple tricks (old best)"),
        ("resp_driftconv", "Real + new generator, no response model"), ("resp", "Real + new generator (full)")]
groups = [("misleading", "Date misleads\n(4 splits)"), ("timeblock", "Unseen 2 weeks"), ("lolo", "Unseen distance\n(6 splits)")]
cols = ["#9aa5b1", "#5b7fa6", "#c9a66b", "#2e8b57"]
fig, ax = plt.subplots(figsize=(8, 4.2))
w = 0.2
for j, (a, lab) in enumerate(arms):
    vals = [s[(s.group == g) & (s.arm == a)].macro_f1.iloc[0] for g, _ in groups]
    xs = [i + (j - 1.5) * w for i in range(len(groups))]
    ax.bar(xs, vals, w, label=lab, color=cols[j])
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.15, f"{v:.1f}", ha="center", fontsize=7.5)
ax.set_xticks(range(len(groups))); ax.set_xticklabels([g for _, g in groups])
ax.set_ylim(88, 100); ax.set_ylabel("Macro-F1 (%), mean of 5 seeds")
ax.set_title("Gas identification score, offset-subtracted (response) features")
ax.legend(fontsize=8, loc="upper left", frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(here, "fig_response_arm.png"), dpi=150)
