"""Realism test for the "where" change: can the generator predict a gas at a place it never saw?

For every misleading split, each held-out recording session is one gas at one distance (e.g.
Toluene at L1) that the generator never saw. For every (fan, heater V) cell of that session we
compare the real held-out runs with:
  naive : the same gas's training runs at the same fan and V but other distances, unchanged
  model : the same runs moved to the held-out distance by the generator (ops=("where",) only)
Score = average over sensors of |mean synthetic response size - mean real response size| in
log-count units (smaller is better), using the 'median response during release' feature.
usage: python realism_unseen_place.py wt5_board5.npz OUT.csv
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
from c3a_resp import fit_generator, make_one
from c3a import load
from c3a.features import features
from c3a.splits import get_splits

runs = load(sys.argv[1]); meta = runs.meta
rows = []
for name, tr, te in get_splits(meta, kinds=("misleading",)):
    rtr = runs.subset(np.flatnonzero(tr)); g = fit_generator(rtr, 0)
    rng = np.random.default_rng(0)
    for sess in sorted(meta.session[te].unique()):
        gas, loc = meta.gas[meta.session == sess].iloc[0], sess.split("/")[1]
        for (fan, v), idx_te in meta[te & (meta.session == sess).values].groupby(["fan", "v"]).groups.items():
            real = features(runs.x[idx_te], runs.env[idx_te], meta.v[idx_te], "response")[:, :8]
            src = np.flatnonzero((g.meta.gas == gas).values & (g.meta.fan == fan).values & (g.meta.v == v).values)
            if len(src) == 0:
                continue
            naive = features(rtr.x[src], rtr.env[src], g.meta.v.values[src], "response")[:, :8]
            XS = [make_one(g, int(i), rng, ops=("where",), target=(int(fan), loc))[0] for i in src]
            XS = np.stack(XS)
            mod = features(XS, rtr.env[src], g.meta.v.values[src], "response")[:, :8]
            err = lambda f: float(np.mean(np.abs(f.mean(0) - real.mean(0))))
            rows.append(dict(split=name, session=sess, fan=fan, v=v, n_real=len(real), n_src=len(src),
                             err_naive=err(naive), err_model=err(mod), real_sd=float(real.std(0).mean())))
    print(name, flush=True)
d = pd.DataFrame(rows); d.to_csv(sys.argv[2], index=False)
print(d.groupby("session")[["err_naive", "err_model", "real_sd"]].mean().round(3).to_string())
print("ALL", d[["err_naive", "err_model", "real_sd"]].mean().round(3).to_dict(),
      "model better in", round((d.err_model < d.err_naive).mean() * 100), "% of cells")
