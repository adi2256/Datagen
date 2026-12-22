"""Summaries and paired significance tests for the shared evaluation.

usage: python experiments/summarize.py RESULTS_DIR [--B 2000]

Statistics (all paired: every method is scored on the same resampled test runs and the same seeds):
- Point estimate per split family: mean over seeds of (mean over the family's splits of macro-F1).
- Drift-clean subset (shortcut-conflicting test runs, c3a_eval/splits.py): balanced accuracy (mean
  per-gas recall) pooled over the family's splits; gases with < 10 such runs are left out.
- 95 % CI: two-stage cluster bootstrap. Within each split and gas, whole recording sessions are
  resampled, then runs within them; seeds are resampled too. So the CI covers test-set sampling
  (correlated within a session) and training randomness, not the choice of splits (those are fixed).
- Paired difference vs a reference method (real only; real only [response]; conventional aug [response], the strongest simple baseline): same bootstrap
  draws for both, CI and two-sided bootstrap p-value; Holm correction across all methods compared
  with the same reference in the same family and subset.
- "wins": in how many of the (split, seed) pairs the method beats the reference.
Writes summary.csv, comparisons.csv, per_split.csv and results_table.md in RESULTS_DIR.
"""
import os, sys, json, re, argparse
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from c3a_eval.splits import family, FAMILIES   # noqa: E402

GASES = ["Ammonia_10000", "Benzene_200", "CO_4000", "Methane_1000", "Toluene_200"]
REFS = ["real only", "real only [response]", "real + conventional aug [response]"]
ORDER = ["shortcut only [clean-air]", "real only", "real only [response]",
         "real + conventional aug", "real + conventional aug [response]",
         "real + static C3A (drift swap)", "real + static C3A (drift swap) [response]",
         "real + adaptive C3A (error)", "real + adaptive C3A (confusion)",
         "real + cGAN plain", "real + cGAN plain [response]", "real + cGAN routed", "real + cGAN routed [response]"]


def slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def load_rows(res):
    rows = []
    for root, _, files in os.walk(os.path.join(res, "parts")):
        for f in files:
            if f == "rows.jsonl":
                rows += [json.loads(l) for l in open(os.path.join(root, f)) if l.strip()]
    df = pd.DataFrame(rows).drop_duplicates(["split", "arm", "seed"], keep="first")
    return df


def boot_weights(sessions, gas, B, rng):
    """Two-stage stratified cluster bootstrap weights (B, n): sessions within gas, then runs within session."""
    n = len(gas)
    W = np.zeros((B, n), np.float32)
    for g in np.unique(gas):
        ss = np.unique(sessions[gas == g])
        cnt = rng.multinomial(len(ss), np.full(len(ss), 1 / len(ss)), size=B)    # (B, n_sess)
        for j, s in enumerate(ss):
            idx = np.flatnonzero((sessions == s) & (gas == g))
            for b in np.flatnonzero(cnt[:, j]):
                W[b, idx] += rng.multinomial(cnt[b, j] * len(idx), np.full(len(idx), 1 / len(idx)))
    return W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("res"); ap.add_argument("--B", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    res, B = a.res, a.B
    rng = np.random.default_rng(a.seed)
    rows = load_rows(res)
    rows["f1"] = 100 * rows.macro_f1
    arms = [x for x in ORDER if x in set(rows.arm)] + sorted(set(rows.arm) - set(ORDER))

    # per-split table (mean +- sd over seeds)
    ps = rows.groupby(["split", "arm"]).f1.agg(["mean", "std", "count"]).reset_index()
    ps.to_csv(os.path.join(res, "per_split.csv"), index=False)

    summ, comp = [], []
    for fam in FAMILIES:
        fr = rows[rows.family == fam]
        if fr.empty:
            continue
        splits = sorted(fr.split.unique())
        # only arms with all 5 seeds on every split of the family are tested; others are listed as partial
        cov = fr.groupby("arm").apply(lambda d: d.groupby("split").seed.nunique().reindex(splits).fillna(0).min())
        seeds_all = sorted(fr.seed.unique())
        full_arms = [x for x in arms if x in cov.index and cov[x] >= len(seeds_all)]
        # load predictions and bootstrap weights per split
        S = {}
        for s in splits:
            z = np.load(os.path.join(res, "splits", f"{s}.npz"), allow_pickle=True)
            y = np.array([GASES.index(g) for g in z["gas"]])
            W = boot_weights(z["sessions"], z["gas"], B, rng)
            P = {}
            for arm in full_arms:
                for sd in seeds_all:
                    p = os.path.join(res, "preds", s, f"{slug(arm)}__s{sd}.npy")
                    if os.path.exists(p):
                        P[(arm, sd)] = np.load(p).astype(int)
            S[s] = dict(y=y, dc=z["drift_clean"], W=W, P=P, labels=np.unique(y))
        seed_draw = rng.integers(len(seeds_all), size=(B, len(seeds_all)))   # resampled seeds per draw

        def f1_stats(s, arm, sd):
            """(point, boot(B,)) macro-F1 on all test runs of split s."""
            d = S[s]; y, p, W = d["y"], d["P"][(arm, sd)], d["W"]
            pt, bt = [], []
            for c in d["labels"]:
                tp = (y == c) & (p == c); fp = (y != c) & (p == c); fn = (y == c) & (p != c)
                T, Fp, Fn = W @ tp, W @ fp, W @ fn
                bt.append(2 * T / np.maximum(2 * T + Fp + Fn, 1e-9))
                pt.append(2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1e-9))
            return 100 * np.mean(pt), 100 * np.mean(bt, 0)

        def dc_counts(arm, sd):
            """pooled over family splits: per-gas (correct, total), point and boot."""
            cor_p, tot_p = np.zeros(5), np.zeros(5)
            cor_b, tot_b = np.zeros((B, 5)), np.zeros((B, 5))
            for s in splits:
                d = S[s]; m = d["dc"]
                if not m.any():
                    continue
                y, p, W = d["y"][m], d["P"][(arm, sd)][m], d["W"][:, m]
                for c in range(5):
                    yc = y == c
                    if yc.any():
                        cor_p[c] += (yc & (p == c)).sum(); tot_p[c] += yc.sum()
                        cor_b[:, c] += W @ (yc & (p == c)); tot_b[:, c] += W @ yc
            return cor_p, tot_p, cor_b, tot_b

        stat = {}   # (arm, subset) -> (point, boot)
        for arm in full_arms:
            per_seed_pt, per_seed_bt = [], []
            dpt, dbt = [], []
            for sd in seeds_all:
                vals = [f1_stats(s, arm, sd) for s in splits]
                per_seed_pt.append(np.mean([v[0] for v in vals])); per_seed_bt.append(np.mean([v[1] for v in vals], 0))
                cp, tp_, cb, tb = dc_counts(arm, sd)
                keep = tp_ >= 10
                if keep.any():
                    dpt.append(100 * np.mean(cp[keep] / tp_[keep]))
                    dbt.append(100 * np.mean(cb[:, keep] / np.maximum(tb[:, keep], 1e-9), 1))
            per_seed_bt = np.array(per_seed_bt)              # (n_seeds, B)
            bt = per_seed_bt[seed_draw.T, np.arange(B)].mean(0)
            stat[(arm, "all")] = (np.mean(per_seed_pt), bt)
            if dpt:
                dbt = np.array(dbt)
                stat[(arm, "drift-clean")] = (np.mean(dpt), dbt[seed_draw.T, np.arange(B)].mean(0))
            # (split, seed) level values for win counts
        for (arm, sub), (pt, bt) in stat.items():
            summ.append(dict(family=fam, subset=sub, arm=arm, estimate=pt, ci_lo=np.percentile(bt, 2.5),
                             ci_hi=np.percentile(bt, 97.5), n_splits=len(splits), n_seeds=len(seeds_all)))
        for x in arms:
            if x not in full_arms and x in cov.index:
                summ.append(dict(family=fam, subset="all", arm=x, estimate=fr[fr.arm == x].f1.mean(), ci_lo=np.nan,
                                 ci_hi=np.nan, n_splits=int((fr[fr.arm == x].groupby("split").size() > 0).sum()),
                                 n_seeds=int(fr[fr.arm == x].seed.nunique()), note="partial: not all seeds/splits"))
        for ref in REFS:
            for sub in ["all", "drift-clean"]:
                if (ref, sub) not in stat:
                    continue
                block = []
                for arm in full_arms:
                    if arm == ref or (arm, sub) not in stat or arm.startswith("shortcut"):
                        continue
                    d_pt = stat[(arm, sub)][0] - stat[(ref, sub)][0]
                    d_bt = stat[(arm, sub)][1] - stat[(ref, sub)][1]
                    p = min(1.0, 2 * min((d_bt <= 0).mean(), (d_bt >= 0).mean()) + 1 / B)
                    col = "f1" if sub == "all" else "dc_bacc"
                    pr = fr[fr.arm.isin([arm, ref])].pivot_table(index=["split", "seed"], columns="arm", values=col)
                    wins = int((pr[arm] > pr[ref]).sum()) if arm in pr and ref in pr else 0
                    block.append(dict(family=fam, subset=sub, reference=ref, arm=arm, diff=d_pt,
                                      ci_lo=np.percentile(d_bt, 2.5), ci_hi=np.percentile(d_bt, 97.5), p=p,
                                      wins=f"{wins}/{len(pr)}"))
                # Holm
                if block:
                    ps_ = np.array([b["p"] for b in block]); o = np.argsort(ps_); m = len(ps_)
                    adj = np.empty(m); run = 0
                    for r, i in enumerate(o):
                        run = max(run, (m - r) * ps_[i]); adj[i] = min(1, run)
                    for b, q in zip(block, adj):
                        b["p_holm"] = q
                comp += block
    summ, comp = pd.DataFrame(summ), pd.DataFrame(comp)
    summ.to_csv(os.path.join(res, "summary.csv"), index=False)
    comp.to_csv(os.path.join(res, "comparisons.csv"), index=False)

    # markdown
    L = ["# Results tables (auto-generated by experiments/summarize.py)", ""]
    fams = [f for f in FAMILIES if f in set(summ.family)]
    for sub, title, unit in [("all", "All test runs: macro-F1 (%)", "F1"),
                             ("drift-clean", "Drift-clean subset (shortcut-conflicting runs): balanced accuracy (%)", "bacc")]:
        t = summ[summ.subset == sub]
        if t.empty:
            continue
        L += [f"## {title}", "", "Mean over 5 seeds, [95 % CI]. * = not all seeds/splits yet (no CI).", "",
              "| method | " + " | ".join(fams) + " |", "|---|" + "---|" * len(fams)]
        for arm in arms:
            cells = []
            for f in fams:
                r = t[(t.family == f) & (t.arm == arm)]
                if r.empty:
                    cells.append("-"); continue
                r = r.iloc[0]
                cells.append(f"{r.estimate:.1f}*" if np.isnan(r.ci_lo) else f"{r.estimate:.1f} [{r.ci_lo:.1f}, {r.ci_hi:.1f}]")
            if any(c != "-" for c in cells):
                L.append(f"| {arm} | " + " | ".join(cells) + " |")
        L.append("")
    if not comp.empty:
        for ref in REFS:
            for sub in ["all", "drift-clean"]:
                t = comp[(comp.reference == ref) & (comp.subset == sub)]
                if t.empty:
                    continue
                L += [f"## Paired difference vs '{ref}' ({'macro-F1' if sub == 'all' else 'drift-clean balanced acc'}, points)",
                      "", "diff [95 % CI], Holm-adjusted p, wins over (split, seed) pairs", "",
                      "| method | " + " | ".join(fams) + " |", "|---|" + "---|" * len(fams)]
                for arm in arms:
                    cells = []
                    for f in fams:
                        r = t[(t.family == f) & (t.arm == arm)]
                        if r.empty:
                            cells.append("-"); continue
                        r = r.iloc[0]
                        star = "**" if r.p_holm < 0.05 else ""
                        cells.append(f"{star}{r['diff']:+.1f}{star} [{r.ci_lo:+.1f}, {r.ci_hi:+.1f}] p={r.p_holm:.3f} ({r.wins})")
                    if any(c != "-" for c in cells):
                        L.append(f"| {arm} | " + " | ".join(cells) + " |")
                L.append("")
    open(os.path.join(res, "results_table.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
