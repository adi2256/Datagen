"""No classifier: predict each sensor's mean response in condition pairs held out of training, both versions.
Error = mean |predicted - real| in log counts, over sensors; one row per held-out gas x fan x distance x voltage cell. usage: realism.py DATA.npz OUT.csv"""
import sys, os
C3A_EVAL = os.environ.get("C3A_EVAL", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "c3a_eval")))
sys.path[:0] = [C3A_EVAL]
import numpy as np, pandas as pd
from c3a_eval.splits import all_splits, family
from c3a import load
from c3a.model import decompose
from c3a_resp.model import _alt_means, FLOOR
runs = load(sys.argv[1]); M = runs.meta.reset_index(drop=True)
A = np.array([decompose(x)[2] for x in runs.x]); meta = M; del runs
gas, v = M.gas.values, M.v.values
gv = (M.gas + "|" + M.v.astype(str)).values; flv = (M.fan.astype(str) + "|" + M["loc"] + "|" + M.v.astype(str)).values
sv = (M.session + "|" + M.v.astype(str)).values
rows = []
for name, tr, te in all_splits(meta, None):
    if family(name) not in ("combo-gf", "combo-gv", "misleading"): continue
    for ver in ("multiply", "add"):
        y = A[tr] if ver == "add" else np.log(np.abs(A[tr]) + FLOOR)
        m, c, _ = _alt_means(y, gv[tr], flv[tr], sv[tr])
        ml, cl = pd.DataFrame(m).groupby(gv[tr]).mean(), pd.DataFrame(c).groupby(flv[tr]).mean()
        def vshift(g, a, b):
            if f"{g}|{b}" in ml.index: return ml.loc[f"{g}|{b}"].values - ml.loc[f"{g}|{a}"].values
            d = [ml.loc[f"{h}|{b}"].values - ml.loc[f"{h}|{a}"].values for h in set(gas) - {g} if f"{h}|{a}" in ml.index and f"{h}|{b}" in ml.index]
            return np.mean(d, 0) if d else np.zeros(8)
        cells = pd.DataFrame(dict(g=gas[te], fl=flv[te], v=v[te], i=np.flatnonzero(te))).groupby(["g", "fl", "v"]).i.apply(np.array)
        for (g, fl, vv), ix in cells.items():
            if len(ix) < 5 or fl not in cl.index: continue
            src = np.flatnonzero(tr & (gas == g)); preds = []
            for f0 in np.unique(flv[src]):
                q = src[flv[src] == f0]; v0 = int(f0.split("|")[2])
                s = cl.loc[fl].values - cl.loc[f0].values + (vshift(g, v0, vv) if v0 != vv else 0)
                preds.append((len(q), (A[q] + s if ver == "add" else A[q] * np.exp(s)).mean(0)))
            p = np.average([b for _, b in preds], 0, [n for n, _ in preds]); t = A[ix].mean(0)
            rows.append(dict(split=name, family=family(name), version=ver, gas=g, cell=fl, err=np.abs(p - t).mean(), err_unmoved=np.abs(A[src].mean(0) - t).mean()))
r = pd.DataFrame(rows); r.to_csv(sys.argv[2], index=False)
print(r.groupby(["family", "version"])[["err", "err_unmoved"]].mean().round(3), r[r.version == "add"].groupby("family").size())
