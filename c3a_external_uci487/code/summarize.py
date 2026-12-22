"""Tables and paired tests. usage: summarize.py RESULTS_DIR
Two-way cluster bootstrap: days, mixtures (within CO class) and seeds are resampled; the same draws are used for every method."""
import sys
import numpy as np, pandas as pd
R = sys.argv[1]; B = 2000
rows = pd.read_csv(f"{R}/rows.csv"); z = np.load(f"{R}/preds.npz"); cls, day, slot = z["cls"], z["day"], z["slot"]
rng = np.random.default_rng(0)
rows.pivot_table(index="arm", columns="split", values="macro_f1").round(1).to_csv(f"{R}/per_split.csv")
MAIN = "resp (same equations) [full]"
REFS = ["conventional [response]", "real only [full]", "real only [response]"]
cl_of = np.array([cls[slot == s][0] for s in range(1, 101)])


def f1(y, p, W, labels):
    f = []
    for c in labels:
        t, q = y == c, p == c
        f.append(2 * (W @ (t & q)) / np.maximum(W @ t + W @ q, 1e-9))
    return 100 * np.mean(f, 0)


S, C = [], []
for fam, fr in rows.groupby("family", sort=False):
    splits = fr.split.unique(); arms = fr.arm.unique(); seeds = np.sort(fr.seed.unique())
    boot = {a: np.zeros((len(seeds), B)) for a in arms}
    # days and mixtures are drawn once per family so that splits sharing them move together
    wd = rng.multinomial(13, np.full(13, 1 / 13), B).astype(float)
    ws = np.zeros((B, 101))
    for c in range(3):
        q = np.flatnonzero(cl_of == c) + 1
        ws[:, q] = rng.multinomial(len(q), np.full(len(q), 1 / len(q)), B)
    for s in splits:
        te = z[f"{s}|test"]; W = wd[:, day[te]] * ws[:, slot[te]]; y = cls[te]
        for a in arms:
            for k, sd in enumerate(seeds):
                boot[a][k] += f1(y, z[f"{s}|{sd}|{a}"], W, np.unique(y)) / len(splits)
    sdraw = rng.integers(len(seeds), size=(B, len(seeds)))
    bt = {a: boot[a][sdraw, np.arange(B)[:, None]].mean(1) for a in arms}
    pt = fr.groupby("arm").macro_f1.mean()
    cell = fr.set_index(["split", "seed", "arm"]).macro_f1.unstack()
    for a in arms:
        lo, hi = np.percentile(bt[a], [2.5, 97.5])
        S.append(dict(family=fam, arm=a, f1=pt[a], lo=lo, hi=hi, pass_rate=fr[fr.arm == a].pass_rate.mean()))
    for ref in REFS:
        block = []
        for a in arms:
            if a == ref: continue
            d = bt[a] - bt[ref]
            p = min(1, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (B + 1))
            block.append(dict(family=fam, ref=ref, arm=a, diff=pt[a] - pt[ref], lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), p=p,
                              wins=f"{int((cell[a] > cell[ref]).sum())}/{len(cell)}"))
        b = pd.DataFrame(block).sort_values("p"); m = len(b)
        b["p_holm"] = np.minimum(1, np.maximum.accumulate(b.p.values * (m - np.arange(m))))
        C.append(b)
S, C = pd.DataFrame(S), pd.concat(C)
S.round(2).to_csv(f"{R}/summary.csv", index=False); C.round(4).to_csv(f"{R}/comparisons.csv", index=False)
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
print(S.pivot(index="arm", columns="family", values="f1").round(1)); print(S[S.pass_rate.notna()].groupby("arm").pass_rate.mean())
print(C[C.arm.str.contains(r"\) \[|real only|conventional")].round(3).to_string())
r = pd.read_csv(f"{R}/realism.csv")
print(r.groupby("version")[["err_model", "err_unmoved"]].mean(), r.groupby("version").apply(lambda d: (d.err_model < d.err_unmoved).mean()), len(r) / 2)
