"""Added AFTER seeing the scores. (1) Does the plausibility filter explain the result? Re-run combo with the filter off.
(2) Direct paired comparison of the two versions. usage: posthoc.py RUNS.npz RESULTS_DIR"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import run_eval as E
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


def one(name, tr, te, seed, ad):
    g = E.Gen(tr, ad); g.lo, g.hi = g.lo - 1e9, g.hi + 1e9; g.cosq = {k: -2 for k in g.cosq}
    b, a, l, rate = g.augment(seed, ("drift", "where", "state", "conv")); assert rate == 1
    i = np.flatnonzero(tr)
    F = lambda B, A: np.hstack([B, A])
    rf = RandomForestClassifier(300, min_samples_leaf=2, random_state=seed).fit(
        np.vstack([F(E.BASE[E.day[i]], E.A[i]), F(b, a)]), np.r_[E.cls[i], l])
    p = rf.predict(F(E.BASE[E.day[te]], E.A[te]))
    return dict(split=name, seed=seed, version="additive" if ad else "same equations", f1=100 * f1_score(E.cls[te], p, average="macro"))


S = {k: v for k, v in E.make_splits().items() if k.startswith("combo")}
r = pd.DataFrame(Parallel(4)(delayed(one)(k, *v, s, ad) for k, v in S.items() for s in range(5) for ad in (False, True)))
r.to_csv(f"{sys.argv[2]}/posthoc_nofilter.csv", index=False)
print(r.groupby("version").f1.mean())
rows, z = pd.read_csv(f"{sys.argv[2]}/rows.csv"), np.load(f"{sys.argv[2]}/preds.npz")
rng = np.random.default_rng(1); B = 2000
wd = rng.multinomial(13, np.full(13, 1 / 13), B).astype(float); ws = np.zeros((B, 101))
cl = np.array([E.cls[E.slot == s][0] for s in range(1, 101)])
for c in range(3):
    q = np.flatnonzero(cl == c) + 1; ws[:, q] = rng.multinomial(len(q), np.full(len(q), 1 / len(q)), B)
d = np.zeros((5, B))
def f1(y, p, W): return 100 * np.mean([2 * (W @ ((y == c) & (p == c))) / np.maximum(W @ (y == c) + W @ (p == c), 1e-9) for c in range(3)], 0)
for k, (tr, te) in S.items():
    W = wd[:, E.day[te]] * ws[:, E.slot[te]]
    for s in range(5):
        d[s] += (f1(E.cls[te], z[f"{k}|{s}|resp (additive) [full]"], W) - f1(E.cls[te], z[f"{k}|{s}|resp (same equations) [full]"], W)) / len(S)
bt = d[rng.integers(5, size=(B, 5)), np.arange(B)[:, None]].mean(1)
print("additive - same equations, combo, full:", np.percentile(bt, [2.5, 50, 97.5]).round(2), "p", 2 * (1 + (bt <= 0).sum()) / (B + 1))
