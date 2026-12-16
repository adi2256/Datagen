"""Train the ESP32 detector on real vs augmented data under the shared C3A splits.

usage: python experiments/run_eval.py ../c3a_generator/data/wt5_board5.npz results [--seeds 0 1 2] [--kinds mlp cnn]
Arms: real | real + conventional aug | real + C3A drift counterfactuals |
      real + C3A drift counterfactuals + C3A clean-air traces
"""
import sys, os, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "c3a_generator")]
import numpy as np, pandas as pd
from c3a import load, fit, counterfactual_batch, check_report
from c3a.splits import get_splits
from c3a.conventional import conventional_batch
from c3a.model import SAT
from esp32det.windows import LABEL
from esp32det.train import Detector, training_set, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("npz"); ap.add_argument("out")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--kinds", nargs="+", default=["mlp"])
ap.add_argument("--splits", nargs="+", default=None)
ap.add_argument("--arms", nargs="+", default=None)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
runs = load(a.npz)
meta = runs.meta
lab = np.array([LABEL[g] for g in meta.gas])
K = 2
raw_path = os.path.join(a.out, "results_raw.csv")
rows = pd.read_csv(raw_path).to_dict("records") if os.path.exists(raw_path) else []
done = {(r["split"], r["arm"], r["model"], r["seed"]) for r in rows}
t0 = time.time()

for name, tr, te in get_splits(meta):
    if a.splits and name not in a.splits:
        continue
    itr, ite = np.flatnonzero(tr), np.flatnonzero(te)
    rtr = runs.subset(itr)
    xte, yte = runs.x[ite], lab[ite]
    ytr = lab[itr]
    # augmentation sets (shared across seeds / models)
    Xc, _ = conventional_batch(rtr.x, rtr.env, K, seed=1)
    m = fit(rtr)
    Xs, Es, T = counterfactual_batch(m, np.arange(len(rtr)), K, seed=2, swap=("drift",))
    keep = check_report(m, Xs, Es, T).ok.values
    Xs, ys = Xs[keep], np.array([LABEL[t["gas"]] for t in T])[keep]
    # C3A clean-air traces: real drift donors with their own gas response removed (one per run)
    R = m.R.copy(); R[m.x >= SAT] = 0
    clean = np.minimum(m.B[:, None, :] + R, SAT)
    arms = {"real": (rtr.x, ytr, None),
            "real + conventional aug": (np.r_[rtr.x, Xc], np.r_[ytr, np.repeat(ytr, K)], None),
            "real + C3A drift cf": (np.r_[rtr.x, Xs], np.r_[ytr, ys], None),
            "real + C3A drift cf + C3A clean air": (np.r_[rtr.x, Xs], np.r_[ytr, ys], clean),
            "real + conventional aug + C3A clean air": (np.r_[rtr.x, Xc], np.r_[ytr, np.repeat(ytr, K)], clean)}
    if a.arms:
        arms = {k: v for k, v in arms.items() if k in a.arms}
    print(name, "generated", len(keep), "kept", keep.mean().round(3), round(time.time() - t0), flush=True)
    for kind in a.kinds:
        for arm, (X, y, cl) in arms.items():
            Xtr, Ytr = training_set(X, y, kind, clean_traces=cl)
            for seed in a.seeds:
                if (name, arm, kind, seed) in done:
                    continue
                det = Detector(kind, seed).fit(Xtr, Ytr)
                r = evaluate(det, xte, yte, kind)
                r.update(split=name, arm=arm, model=kind, seed=seed, n_train_windows=len(Ytr))
                rows.append(r)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()},
                      round(time.time() - t0), flush=True)
            pd.DataFrame(rows).to_csv(raw_path, index=False)
