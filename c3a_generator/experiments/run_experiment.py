"""Does counterfactual (drift/ventilation-swapped) augmentation help under unseen condition combinations?

usage: python experiments/run_experiment.py wt5.npz OUTDIR
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import StratifiedKFold
from c3a import load, fit, counterfactual_batch, check_report
from c3a.features import features
from c3a.conventional import conventional_batch

npz, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
runs = load(npz)
meta = runs.meta
y_all = meta.gas.values
K = 2

def clf():
    return RandomForestClassifier(300, n_jobs=4, random_state=0, min_samples_leaf=2)

def splits():
    for loc in sorted(meta["loc"].unique()):
        te = (meta["loc"] == loc).values
        yield f"leave-{loc}-out", ~te, te
    tb = (meta.date >= "2011-05-30") & (meta.date <= "2011-06-13")
    yield "time-block (30 May-13 Jun 2011)", ~tb.values, tb.values

rows = []
t0 = time.time()
# confound reference: random CV on real data
skf = StratifiedKFold(5, shuffle=True, random_state=0)
for which in ["baseline", "full"]:
    F = features(runs.x, runs.env, meta.v, which)
    pred = np.empty(len(F), dtype=object)
    for tr, te in skf.split(F, y_all):
        pred[te] = clf().fit(F[tr], y_all[tr]).predict(F[te])
    rows.append(dict(split="random 5-fold", arm=f"real only [{which} features]",
                     macro_f1=f1_score(y_all, pred, average="macro"), acc=accuracy_score(y_all, pred)))
    print(rows[-1], round(time.time() - t0))

check_rows = []
for name, tr, te in splits():
    rtr, rte = runs.subset(np.flatnonzero(tr)), runs.subset(np.flatnonzero(te))
    Fte = {w: features(rte.x, rte.env, rte.meta.v, w) for w in ["full", "response", "baseline"]}
    yte = rte.meta.gas.values
    labels = sorted(set(yte))
    def score(arm, F, y, which="full"):
        p = clf().fit(F, y).predict(Fte[which])
        rows.append(dict(split=name, arm=arm, macro_f1=f1_score(yte, p, average="macro", labels=labels),
                         acc=accuracy_score(yte, p)))
        print(rows[-1], round(time.time() - t0))
    ytr = rtr.meta.gas.values
    Ftr = {w: features(rtr.x, rtr.env, rtr.meta.v, w) for w in ["full", "response", "baseline"]}
    score("real only [baseline features]", Ftr["baseline"], ytr, "baseline")
    score("real only [response features]", Ftr["response"], ytr, "response")
    score("real only", Ftr["full"], ytr)
    Xc, Ec = conventional_batch(rtr.x, rtr.env, K, seed=1)
    Fc = features(Xc, Ec, np.repeat(rtr.meta.v.values, K))
    score("real + conventional aug", np.r_[Ftr["full"], Fc], np.r_[ytr, np.repeat(ytr, K)])
    m = fit(rtr)                                     # generator sees training runs only
    for swap, arm in [(("drift", "ventilation"), "real + C3A counterfactual (drift+ventilation)"),
                      (("drift",), "real + C3A counterfactual (drift only)"),
                      (("ventilation",), "real + C3A counterfactual (ventilation only)")]:
        X, E, T = counterfactual_batch(m, np.arange(len(rtr)), K, seed=2, swap=swap)
        rep = check_report(m, X, E, T)
        keep = rep.ok.values
        check_rows.append(dict(split=name, arm=arm, generated=len(rep), pass_rate=keep.mean()))
        Fs = features(X[keep], E[keep], np.array([t["v"] for t in T])[keep])
        ys = np.array([t["gas"] for t in T])[keep]
        score(arm, np.r_[Ftr["full"], Fs], np.r_[ytr, ys])
    pd.DataFrame(rows).to_csv(os.path.join(out, "results_raw.csv"), index=False)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(out, "results_raw.csv"), index=False)
pd.DataFrame(check_rows).to_csv(os.path.join(out, "plausibility_by_fold.csv"), index=False)
loo = res[res.split.str.startswith("leave")].groupby("arm")[["macro_f1", "acc"]].agg(["mean", "std"]).round(3)
print(loo)
loo.to_csv(os.path.join(out, "results_leave_location_out.csv"))
