"""Static C3A evaluation v2: every arm x every split (c3a.splits) x several seeds.

usage: python experiments/run_eval_v2.py wt5_board5.npz OUTDIR [--seeds 0 1 2 3 4] [--kinds lolo timeblock misleading]
Writes OUTDIR/results_long.csv (one row per split x arm x seed; resumable: rows already there are skipped)
and OUTDIR/shortcut_diagnostics.csv. Summaries: experiments/summarise_eval_v2.py.
Other arms (adaptive, GAN, CNN) can append rows with the same columns.
"""
import sys, os, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score
from c3a import load, fit, counterfactual_batch, check_report
from c3a.features import features
from c3a.conventional import conventional_batch
from c3a.splits import get_splits, session_table

ap = argparse.ArgumentParser()
ap.add_argument("npz"); ap.add_argument("out")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--kinds", nargs="+", default=["misleading", "lolo", "timeblock"])
ap.add_argument("--k", type=int, default=2, help="synthetic runs per real run")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
runs = load(a.npz); meta = runs.meta
path = os.path.join(a.out, "results_long.csv")
done = set()
if os.path.exists(path):
    old = pd.read_csv(path)
    done = set(zip(old.split, old.arm, old.seed))
COLS = ["split", "arm", "seed", "macro_f1", "acc", "n_real_train", "n_synth", "synth_pass_rate", "n_test"]

def clf(seed):
    return RandomForestClassifier(300, n_jobs=4, random_state=seed, min_samples_leaf=2)

def append(row):
    pd.DataFrame([row], columns=COLS).to_csv(path, mode="a", header=not os.path.exists(path), index=False)

st = session_table(meta)
diag = []
t0 = time.time()
for name, tr, te in get_splits(meta, kinds=tuple(a.kinds)):
    rtr, rte = runs.subset(np.flatnonzero(tr)), runs.subset(np.flatnonzero(te))
    ytr, yte = rtr.meta.gas.values, rte.meta.gas.values
    labels = sorted(set(yte))
    # shortcut diagnostic: predict each test run's gas from the training session closest in time
    trs = st.loc[sorted(rtr.meta.session.unique())]
    t_run = rte.meta.date.astype("int64").values / 864e11
    oracle = trs.gas.values[np.abs(t_run[:, None] - trs.t.values[None, :]).argmin(1)]
    diag.append(dict(split=name, date_oracle_acc=accuracy_score(yte, oracle),
                     date_oracle_macro_f1=f1_score(yte, oracle, average="macro", labels=labels),
                     test_sessions=";".join(sorted(rte.meta.session.unique()))))
    pd.DataFrame(diag).to_csv(os.path.join(a.out, "shortcut_diagnostics.csv"), index=False)
    F = {w: (features(rtr.x, rtr.env, rtr.meta.v, w), features(rte.x, rte.env, rte.meta.v, w))
         for w in ["full", "response", "baseline"]}
    m = None
    for seed in a.seeds:
        def score(arm, Ftr, y, which="full", n_synth=0, pr=np.nan):
            if (name, arm, seed) in done:
                return
            p = clf(seed).fit(Ftr, y).predict(F[which][1])
            append(dict(split=name, arm=arm, seed=seed, macro_f1=f1_score(yte, p, average="macro", labels=labels),
                        acc=accuracy_score(yte, p), n_real_train=len(ytr), n_synth=n_synth,
                        synth_pass_rate=pr, n_test=len(yte)))
            print(name, arm, seed, round(time.time() - t0), flush=True)
        score("real only [baseline features]", F["baseline"][0], ytr, "baseline")
        score("real only [response features]", F["response"][0], ytr, "response")
        score("real only", F["full"][0], ytr)
        if {(name, "real + conventional aug", seed), (name, "real + conventional aug [response features]", seed)} - done:
            Xc, Ec = conventional_batch(rtr.x, rtr.env, a.k, seed=100 + seed)
            vc = np.repeat(rtr.meta.v.values, a.k); yc = np.repeat(ytr, a.k)
            Fc = features(Xc, Ec, vc)
            score("real + conventional aug", np.r_[F["full"][0], Fc], np.r_[ytr, yc], n_synth=len(Fc))
            Fcr = features(Xc, Ec, vc, "response")
            score("real + conventional aug [response features]", np.r_[F["response"][0], Fcr], np.r_[ytr, yc],
                  "response", n_synth=len(Fcr))
        for swap, arm in [(("drift", "ventilation"), "real + C3A (drift+ventilation)"),
                          (("drift",), "real + C3A (drift)"),
                          (("ventilation",), "real + C3A (ventilation)")]:
            arm_r = arm + " [response features]"
            need = {(name, arm, seed)} | ({(name, arm_r, seed)} if swap == ("drift",) else set())
            if not need - done:
                continue
            if m is None:
                m = fit(rtr)                       # generator sees training runs only
            X, E, T = counterfactual_batch(m, np.arange(len(rtr)), a.k, seed=200 + seed, swap=swap)
            keep = check_report(m, X, E, T).ok.values
            vs = np.array([t["v"] for t in T])[keep]
            ys = np.array([t["gas"] for t in T])[keep]
            Fs = features(X[keep], E[keep], vs)
            score(arm, np.r_[F["full"][0], Fs], np.r_[ytr, ys], n_synth=int(keep.sum()), pr=float(keep.mean()))
            if swap == ("drift",):                 # C3A on top of offset-subtracted (response-only) features
                Fsr = features(X[keep], E[keep], vs, "response")
                score(arm_r, np.r_[F["response"][0], Fsr], np.r_[ytr, ys], "response",
                      n_synth=int(keep.sum()), pr=float(keep.mean()))
print("done", round(time.time() - t0))
