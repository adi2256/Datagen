"""Aggregate results/results_raw.csv into results/results_table.md (mean over seeds, then over split groups)."""
import sys, os
import pandas as pd
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")
r = pd.read_csv(os.path.join(out, "results_raw.csv"))
r["group"] = r.split.str.extract(r"^(lolo|timeblock|misleading)")[0]
metrics = {"macro_f1": "macro-F1 (6 classes)", "gas_f1": "gas-only F1", "far_window": "false-alarm rate (clean windows)",
           "run_false_alarm": "runs with a pre-release alarm", "run_wrong_first_alarm": "first alarm = wrong gas",
           "run_missed": "runs never detected", "latency_median_s": "detection latency median (s)"}
order = ["real", "real + conventional aug", "real + C3A drift cf", "real + C3A drift cf + C3A clean air", "real + conventional aug + C3A clean air"]
lines = []
for model in r.model.unique():
    d = r[r.model == model]
    seeds = d.seed.nunique()
    lines.append(f"\n## {model.upper()} ({seeds} seed{'s' if seeds > 1 else ''}; mean over splits in each group, +- = std over seeds of the group mean)\n")
    per = d.groupby(["group", "arm", "seed"])[list(metrics)].mean().reset_index()
    for g in ["lolo", "misleading", "timeblock"]:
        if g not in set(per.group):
            continue
        p = per[per.group == g]
        m, s = p.groupby("arm")[list(metrics)].mean(), p.groupby("arm")[list(metrics)].std().fillna(0)
        n_split = d[d.group == g].split.nunique()
        lines.append(f"\n### {g} ({n_split} split{'s' if n_split > 1 else ''})\n")
        lines.append("| arm | " + " | ".join(metrics.values()) + " |")
        lines.append("|---" * (len(metrics) + 1) + "|")
        for arm in [a for a in order if a in m.index]:
            cells = []
            for k in metrics:
                if k.startswith("latency"):
                    cells.append(f"{m.loc[arm, k]:.1f}")
                else:
                    cells.append(f"{100*m.loc[arm, k]:.1f} ± {100*s.loc[arm, k]:.1f}" if seeds > 1 else f"{100*m.loc[arm, k]:.1f}")
            lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    # per-split macro-F1
    lines.append("\nPer split macro-F1 (%), mean over seeds:\n")
    t = (d.groupby(["arm", "split"]).macro_f1.mean().unstack() * 100).round(1).reindex([a for a in order if a in set(d.arm)])
    lines.append(t.to_markdown())
open(os.path.join(out, "results_table.md"), "w").write("# ESP32 detector results (all % unless noted)\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
