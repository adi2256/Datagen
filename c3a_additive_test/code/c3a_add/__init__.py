"""Additive version of the C3A gas-response generator, as a plug-in for c3a_eval (see ../../PLAN.md).

resp_v : log(|a|) = m[gas,V] + c[fan,loc,V] + h[session,V]   -> a change of condition multiplies the response
here   :      a   = m[gas,V] + c[fan,loc,V] + h[session,V]   -> a change of condition adds to the response
`a` is the size of each sensor's response in log counts. All other parts are those of c3a_resp.
"""
import os, sys
import numpy as np, pandas as pd
_root = os.environ.get("C3A_ROOT", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "c3a_generator")))
sys.path[:0] = [p for p in (_root, os.path.join(_root, "response_arm")) if p not in sys.path]
import c3a_resp
from c3a_resp.model import _alt_means
from .augment import augment

OPS = ("drift", "where", "state", "conv", "volt")         # as resp_v


def fit_generator(runs, seed=0, additive=True, shrink_h=0.5):
    g = c3a_resp.fit_generator(runs, seed, shrink_h=shrink_h)
    g.additive = additive
    if additive:                                           # refit the three factors on a itself
        meta = g.meta
        gv = (meta.gas + "|" + meta.v.astype(str)).values
        m, c, h = _alt_means(g.A, gv, g.flv, g.sv)
        g.m_log = pd.DataFrame(m).groupby(gv).mean()       # names kept so the shared code can be reused
        g.c_log = pd.DataFrame(c).groupby(g.flv).mean()
        g.h_log = pd.DataFrame(h * shrink_h).groupby(g.sv).mean()
    return g


def extend_check_model(gen, m):
    """As c3a_resp.extend_check_model, but the expected pattern at a never-recorded voltage is the
    gas's mean response at its nearest recorded voltage PLUS the generator's voltage shift."""
    if not gen.additive:
        return c3a_resp.extend_check_model(gen, m)
    mean_a = pd.DataFrame(gen.A).groupby([gen.meta.gas.values, gen.meta.v.values]).mean()
    for gas in gen.gases:
        seen = sorted(v for (g, v) in m.mg if g == gas)
        for v in gen.vs:
            if not seen or (gas, v) in m.mg:
                continue
            vs = min(seen, key=lambda x: abs(x - v)); k0, k = (gas, vs), (gas, v)
            m.mg[k] = mean_a.loc[k0].values + gen.volt_shift(gas, vs, v)
            m.eps[k], m.cos_q01[k], m.comove_q01[k] = m.eps[k0], m.cos_q01[k0], m.comove_q01[k0]
            m.strong[k] = [s for s in range(8) if abs(m.mg[k][s]) >= 0.3 * np.abs(m.mg[k]).max()]


ARMS = {"additive": dict(fit=fit_generator, augment=lambda gen, k=2, seed=0: augment(gen, k=k, seed=seed, ops=OPS))}
