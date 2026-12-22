"""Checks before scoring: (1) change switched off = resp_v exactly; (2) this machine reproduces stored resp_v predictions."""
import sys, os
C3A_EVAL = os.environ.get("C3A_EVAL", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "c3a_eval")))
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), C3A_EVAL]
import numpy as np
from c3a_eval.splits import all_splits
from c3a_eval import arms as A
from c3a import load, fit
from c3a.features import features
from c3a.data import GASES
from sklearn.ensemble import RandomForestClassifier
import c3a_add, c3a_resp
runs = load(sys.argv[1]); name = "combo-gf-1"
_, trm, tem = next(iter(all_splits(runs.meta, [name])))
tr, te = runs.subset(np.flatnonzero(trm)), runs.subset(np.flatnonzero(tem))
g0 = c3a_resp.ARMS["resp_v"]["fit"](tr, 0); X, E_, T = c3a_resp.ARMS["resp_v"]["augment"](g0, 2, 0)
g1 = c3a_add.fit_generator(tr, 0, additive=False); X1, E1, T1 = c3a_add.augment(g1, k=2, seed=0, ops=c3a_add.OPS)
print("identical to resp_v when switched off:", np.array_equal(X, X1) and np.array_equal(E_, E1), flush=True)
del X1, E1, g1
m = fit(tr); A.CHECK_MODEL["p"] = c3a_resp.extend_check_model
k = A.safe_keep(A.check_model_for("p", g0, m, T), X, E_, T)
F = np.r_[features(tr.x, tr.env, tr.meta.v.values, "full"), features(X[k], E_[k], np.array([t["v"] for t in T])[k], "full")]
y = np.r_[tr.meta.gas.values, np.array([t["gas"] for t in T])[k]]
p = RandomForestClassifier(300, min_samples_leaf=2, random_state=0, n_jobs=3).fit(F, y).predict(features(te.x, te.env, te.meta.v.values, "full"))
old = np.load(sys.argv[2]); new = np.array([GASES.index(q) for q in p])
print("stored resp_v predictions reproduced:", (old == new).mean(), "pass rate", k.mean())
