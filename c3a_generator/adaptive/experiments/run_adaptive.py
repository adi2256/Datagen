"""Compare real-only, conventional augmentation, static C3A and adaptive C3A on the same
leave-conditions-out splits, over several seeds.

usage: python adaptive/experiments/run_adaptive.py data/wt5_board5.npz adaptive/results \
           [--seeds 0 1 2 3 4] [--splits leave-L1-out ...] [--arms ...] [--n_jobs 4]
Results are appended per (split, seed, arm) to results_raw.jsonl, so an interrupted run resumes.
"""
import sys, os, time, argparse, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))      # c3a package
sys.path.insert(0, os.path.join(HERE, ".."))            # c3a_adaptive package
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score
from c3a import load, fit, counterfactual_batch, check_report
from c3a.features import features
from c3a.conventional import conventional_batch
from c3a_adaptive import adaptive_augment, AdaptiveConfig, get_splits
from c3a_adaptive.safe import safe_keep

ARMS = ["real only", "real + conventional aug", "real + static C3A (drift)",
        "real + adaptive C3A (random cells)", "real + adaptive C3A (error)",
        "real + adaptive C3A (entropy)", "real + adaptive C3A (confusion)"]
ap = argparse.ArgumentParser()
ap.add_argument("npz"); ap.add_argument("out")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--splits", nargs="*", default=None)
ap.add_argument("--arms", nargs="*", default=ARMS)
ap.add_argument("--K", type=int, default=2, help="synthetic runs per real training run")
ap.add_argument("--rounds", type=int, default=4)
ap.add_argument("--n_jobs", type=int, default=4)
ap.add_argument("--no_shared_splits", action="store_true")
ap.add_argument("--features", default="full", choices=["full", "response"],
                help="detector features; 'response' subtracts the pre-release level (no baseline)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
raw_p = os.path.join(a.out, "results_raw.jsonl")
done = set()                                   # resume: skip anything finished in any sibling part
for f in [raw_p] + [os.path.join(os.path.dirname(a.out.rstrip("/")), d, "results_raw.jsonl")
                    for d in os.listdir(os.path.dirname(a.out.rstrip("/")) or ".")]:
    if os.path.exists(f) and os.path.getsize(f):
        old = pd.read_json(f, lines=True)
        done |= set(zip(old.split, old.seed, old.arm))

runs = load(a.npz)
meta = runs.meta
splits, src = get_splits(meta, use_shared=not a.no_shared_splits)
print("splits from:", src, [s[0] for s in splits], flush=True)
if a.splits:
    by = {s[0]: s for s in splits}
    splits = [by[n] for n in a.splits]            # run in the order given
t0 = time.time()


def log(s):
    print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)


def append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps({k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}) + "\n")


for name, trm, tem in splits:
    suf = "" if a.features == "full" else f" [{a.features} features]"
    todo = [(s, arm) for s in a.seeds for arm in a.arms if (name, s, arm + suf) not in done]
    if not todo:
        continue
    rtr, rte = runs.subset(np.flatnonzero(trm)), runs.subset(np.flatnonzero(tem))
    ytr, yte = rtr.meta.gas.values, rte.meta.gas.values
    FW = a.features
    SUF = "" if FW == "full" else f" [{FW} features]"
    Ftr = features(rtr.x, rtr.env, rtr.meta.v, FW)
    Fte = features(rte.x, rte.env, rte.meta.v, FW)
    labels = sorted(set(yte))
    m = fit(rtr)                                   # generator sees the training fold only
    budget = a.K * len(rtr)
    log(f"{name}: train {len(rtr)}, test {len(rte)}, budget {budget}")
    for seed, arm in todo:
        make_clf = lambda: RandomForestClassifier(300, n_jobs=a.n_jobs, random_state=seed,
                                                  min_samples_leaf=2)
        extra = {}
        if arm == "real only":
            F, y = Ftr, ytr
        elif arm == "real + conventional aug":
            Xc, Ec = conventional_batch(rtr.x, rtr.env, a.K, seed=seed)
            F = np.r_[Ftr, features(Xc, Ec, np.repeat(rtr.meta.v.values, a.K), FW)]
            y = np.r_[ytr, np.repeat(ytr, a.K)]
        elif arm == "real + static C3A (drift)":
            X, E, T = counterfactual_batch(m, np.arange(len(rtr)), a.K, seed=seed, swap=("drift",))
            keep = safe_keep(m, X, E, T)
            F = np.r_[Ftr, features(X[keep], E[keep], np.array([t["v"] for t in T])[keep], FW)]
            y = np.r_[ytr, np.array([t["gas"] for t in T])[keep]]
            extra = dict(generated=len(T), accepted=int(keep.sum()))
        else:
            acq = arm.split("(")[1].rstrip(")")
            acq = "random" if acq == "random cells" else acq
            cfg = AdaptiveConfig(budget=budget, rounds=a.rounds, acquisition=acq, seed=300 + seed, features=FW)
            make_inner = lambda: RandomForestClassifier(cfg.inner_trees, n_jobs=a.n_jobs, random_state=seed,
                                                        min_samples_leaf=2)
            Fs, ys, hist, alloc = adaptive_augment(m, Ftr, ytr, make_clf, cfg, log=log, make_inner=make_inner)
            F, y = np.r_[Ftr, Fs], np.r_[ytr, ys]
            extra = dict(generated=int(hist.generated.sum()), accepted=len(ys),
                         probes=int(hist.n_probes.max()) if "n_probes" in hist else 0)
            tag = dict(split=name, seed=seed, arm=arm + SUF)
            for _, h in hist.iterrows():
                append(os.path.join(a.out, "adaptive_history.jsonl"), {**tag, **h.to_dict()})
            al = alloc.assign(**tag)
            al.to_csv(os.path.join(a.out, "adaptive_allocation.csv"), mode="a",
                      header=not os.path.exists(os.path.join(a.out, "adaptive_allocation.csv")), index=False)
        p = make_clf().fit(F, y).predict(Fte)
        f1c = f1_score(yte, p, average=None, labels=labels)
        row = dict(split=name, seed=seed, arm=arm + SUF, n_train=len(y),
                   macro_f1=f1_score(yte, p, average="macro", labels=labels),
                   acc=accuracy_score(yte, p), **{f"f1_{g}": v for g, v in zip(labels, f1c)}, **extra)
        append(raw_p, row)
        log(f"  seed {seed} {arm}{SUF}: macro-F1 {row['macro_f1']:.4f}")
log("done")
