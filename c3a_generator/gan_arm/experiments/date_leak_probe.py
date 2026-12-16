"""Date-leak probe: how well does the clean-air baseline alone (before gas release) name the gas?

On real wind-tunnel runs the baseline carries the recording session (drift / residual gas), which is
confounded with the gas label. A generator that breaks the confound should produce synthetic runs whose
baseline does NOT predict their gas label. We fit an RF on baseline-only features of a set of runs and
report cross-validated macro-F1 (5-fold stratified). Chance level for 5 gases is about 20 %.

usage: python gan_arm/experiments/date_leak_probe.py wt5.npz [--split leave-L1-out]
"""
import sys, os, argparse
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from c3a.features import features


def baseline_gas_leak_f1(x, env, v, gas, seed=0, n_jobs=2, max_n=6000):
    """Cross-validated macro-F1 of predicting gas from baseline-only features of (x, env, v)."""
    gas = np.asarray(gas); v = np.asarray(v)
    if len(gas) > max_n:                      # subsample for speed
        idx = np.random.default_rng(seed).choice(len(gas), max_n, replace=False)
        x, env, v, gas = x[idx], env[idx], v[idx], gas[idx]
    F = features(x, env, v, "baseline")
    clf = RandomForestClassifier(200, n_jobs=n_jobs, random_state=seed, min_samples_leaf=2)
    p = cross_val_predict(clf, F, gas, cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    return float(f1_score(gas, p, average="macro"))


if __name__ == "__main__":
    from c3a import load, fit, counterfactual_batch
    ap = argparse.ArgumentParser()
    ap.add_argument("npz"); ap.add_argument("--split", default="leave-L1-out"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(__file__))
    from run_gan_experiment import make_splits
    runs = load(a.npz)
    tr = dict((n, t) for n, t, _ in make_splits(runs.meta))[a.split]
    rtr = runs.subset(np.flatnonzero(tr))
    print("real training runs:", round(baseline_gas_leak_f1(rtr.x, rtr.env, rtr.meta.v.values, rtr.meta.gas.values, a.seed), 3))
    m = fit(rtr)
    X, E, T = counterfactual_batch(m, np.arange(len(rtr)), 1, seed=a.seed, swap=("drift",))
    print("C3A drift-swap synthetic:", round(baseline_gas_leak_f1(X, E, [t["v"] for t in T], [t["gas"] for t in T], a.seed), 3))
