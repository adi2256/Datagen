"""Paired comparison of the additive generator with stored methods. usage: compare.py HARNESS_OUT_DIR RESULTS_DIR
Bootstrap as in c3a_eval/experiments/summarize.py (sessions within gas, runs within session, seeds). Holm over the five families, per reference."""
import sys, os
C3A_EVAL = os.environ.get("C3A_EVAL", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "c3a_eval")))
sys.path[:0] = [C3A_EVAL, os.path.join(C3A_EVAL, "experiments")]
import numpy as np, pandas as pd
from summarize import boot_weights, load_rows, slug, GASES, FAMILIES
SRC, OUT = sys.argv[1:3]; B = 2000
ADD = "real + plugin additive"; ARMS = [ADD, ADD + " [response]", "real + plugin resp_v", "real + plugin resp_v [response]",
        "real only", "real only [response]", "real + conventional aug [response]"]
rows = load_rows(SRC); rows = rows[rows.arm.isin(ARMS)]
assert (rows.groupby("arm").size() == 95).all() and rows.arm.nunique() == 7, rows.groupby("arm").size()
rng = np.random.default_rng(0); summ, comp = [], []
for fam in FAMILIES:
    fr = rows[rows.family == fam]; splits = sorted(fr.split.unique())
    f1 = {a: np.zeros((5, B)) for a in ARMS}; cor = {a: np.zeros((5, B, 5)) for a in ARMS}
    tot = np.zeros((B, 5)); n_p = np.zeros(5); cp = {a: np.zeros((5, 5)) for a in ARMS}; pt = {a: np.zeros(5) for a in ARMS}
    for s in splits:
        z = np.load(f"{SRC}/splits/{s}.npz", allow_pickle=True); y = np.array([GASES.index(g) for g in z["gas"]]); dc = z["drift_clean"]
        W = boot_weights(z["sessions"], z["gas"], B, rng); lab = np.unique(y)
        Y = {c: W @ (y == c) for c in lab}
        for c in lab:
            q = dc & (y == c); tot[:, c] += W @ q; n_p[c] += q.sum()
        for a in ARMS:
            for k in range(5):
                p = np.load(f"{SRC}/preds/{s}/{slug(a)}__s{k}.npy").astype(int); bt = 0; pp = 0
                for c in lab:
                    hit = (y == c) & (p == c)
                    bt = bt + 2 * (W @ hit) / np.maximum(Y[c] + W @ (p == c), 1e-9)
                    pp += 2 * hit.sum() / max((y == c).sum() + (p == c).sum(), 1)
                    cor[a][k][:, c] += W @ (hit & dc); cp[a][k, c] += (hit & dc).sum()
                f1[a][k] += 100 * bt / len(lab) / len(splits); pt[a][k] += 100 * pp / len(lab) / len(splits)
    sd = rng.integers(5, size=(B, 5)); idx = np.arange(B)[:, None]; keep = n_p >= 10
    for sub in ("all", "drift-clean"):
        if sub == "all":
            bt = {a: f1[a][sd, idx].mean(1) for a in ARMS}; pe = {a: pt[a].mean() for a in ARMS}; col, sc = "f1", rows.macro_f1 * 100
        else:
            bt = {a: (100 * np.mean(cor[a][..., keep] / np.maximum(tot[:, keep], 1e-9), -1))[sd, idx].mean(1) for a in ARMS}
            pe = {a: (100 * cp[a][:, keep] / n_p[keep]).mean() for a in ARMS}; sc = rows.dc_bacc
        cell = rows.assign(v=sc)[rows.family == fam].pivot_table(index=["split", "seed"], columns="arm", values="v")
        for a in ARMS:
            summ.append(dict(family=fam, subset=sub, arm=a, estimate=pe[a], lo=np.percentile(bt[a], 2.5), hi=np.percentile(bt[a], 97.5)))
        for ref in ARMS[2:]:
            for a in ARMS[:2]:
                d = bt[a] - bt[ref]
                comp.append(dict(family=fam, subset=sub, arm=a, ref=ref, diff=pe[a] - pe[ref], lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                                 p=min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / B), wins=f"{(cell[a] > cell[ref]).sum()}/{len(cell)}"))
S, C = pd.DataFrame(summ), pd.DataFrame(comp)
def holm(p):
    o = np.argsort(p.values); r = np.empty(len(p)); r[o] = np.minimum(1, np.maximum.accumulate(p.values[o] * (len(p) - np.arange(len(p))))); return pd.Series(r, p.index)
C["p_holm"] = C.groupby(["subset", "arm", "ref"]).p.transform(holm)
S.round(2).to_csv(f"{OUT}/summary.csv", index=False); C.round(4).to_csv(f"{OUT}/comparisons.csv", index=False)
rows.pivot_table(index="split", columns="arm", values="macro_f1").mul(100).round(1).to_csv(f"{OUT}/per_split.csv")
rows[rows.arm.str.contains("additive")].to_csv(f"{OUT}/rows_additive.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
for sub in ("all", "drift-clean"):
    print(sub); print(S[S.subset == sub].pivot(index="arm", columns="family", values="estimate")[FAMILIES].round(1).to_string())
    print(C[(C.subset == sub) & (C.arm == ADD)].drop(columns=["subset", "arm"]).round(3).to_string())
