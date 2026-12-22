"""Evaluate the response arm on the shared splits (same RF, features and checks as eval_v2).

usage: python run_resp_eval.py wt5_board5.npz OUT.csv --splits misleading-1 ... --seeds 0 1 2 3 4
Rows have the eval_v2 columns plus `features` (response | full). Resumable.
"""
import sys, os, time, argparse, gc
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
from c3a_resp import ARMS, extend_check_model, safe_keep
from c3a import load, fit, check_report
from c3a.features import features
from c3a.conventional import conventional_batch
from c3a.splits import get_splits
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score

ap = argparse.ArgumentParser(); ap.add_argument("npz"); ap.add_argument("out")
ap.add_argument("--splits", nargs="+"); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--arms", nargs="+", default=["real", "conv"] + list(ARMS)); ap.add_argument("--k", type=int, default=2)
a = ap.parse_args()
runs = load(a.npz); meta = runs.meta
done = set()
if os.path.exists(a.out):
    o = pd.read_csv(a.out); done = set(zip(o.split, o.arm, o.seed))
t0 = time.time()
ap2 = None
if os.environ.get("C3A_EVAL"):                       # use the evaluation thread's split list (incl. combo-*)
    sys.path.insert(0, os.environ["C3A_EVAL"]); from c3a_eval.splits import all_splits
    split_iter = all_splits(meta)
else:
    split_iter = get_splits(meta)
for name, tr, te in split_iter:
    if a.splits and name not in a.splits: continue
    rtr, rte = runs.subset(np.flatnonzero(tr)), runs.subset(np.flatnonzero(te))
    ytr, yte = rtr.meta.gas.values, rte.meta.gas.values; labels = sorted(set(yte))
    F = {w: (features(rtr.x, rtr.env, rtr.meta.v, w), features(rte.x, rte.env, rte.meta.v, w)) for w in ("response", "full")}
    m = None
    for seed in a.seeds:
        gens = {}
        for arm in a.arms:
            if (name, arm, seed) in done: continue
            if arm == "real":
                Fs = {w: np.zeros((0, F[w][0].shape[1])) for w in F}; ys = np.array([]); pr = np.nan
            elif arm == "conv":
                Xc, Ec = conventional_batch(rtr.x, rtr.env, a.k, seed=100 + seed)
                vc = np.repeat(rtr.meta.v.values, a.k); ys = np.repeat(ytr, a.k)
                Fs = {w: features(Xc, Ec, vc, w) for w in F}; pr = np.nan; del Xc, Ec
            else:
                if m is None: m = fit(rtr)
                spec = ARMS[arm]
                if "g" not in gens: gens["g"] = spec["fit"](rtr, seed)
                X, E, T = spec["augment"](gens["g"], k=a.k, seed=300 + seed)
                extend_check_model(gens["g"], m)
                keep = safe_keep(m, X, E, T)
                vs = np.array([t["v"] for t in T])[keep]; ys = np.array([t["gas"] for t in T])[keep]
                Fs = {w: features(X[keep], E[keep], vs, w) for w in F}; pr = float(keep.mean()); del X, E
            gc.collect()
            rows = []
            for w in F:
                p = RandomForestClassifier(300, n_jobs=2, random_state=seed, min_samples_leaf=2).fit(
                    np.r_[F[w][0], Fs[w]], np.r_[ytr, ys]).predict(F[w][1])
                rows.append(dict(split=name, arm=arm, seed=seed, features=w,
                                 macro_f1=f1_score(yte, p, average="macro", labels=labels), acc=accuracy_score(yte, p),
                                 n_real_train=len(ytr), n_synth=len(ys), synth_pass_rate=pr, n_test=len(yte)))
            pd.DataFrame(rows).to_csv(a.out, mode="a", header=not os.path.exists(a.out), index=False)
            print(name, arm, seed, round(time.time() - t0), flush=True)
