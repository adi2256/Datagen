"""Fit C3A components from real runs.

Each run is decomposed as
    x(t) = b + g(t) a^T + r(t)
  b    baseline (8): set by heater voltage, sensor drift state and room T/RH  -> "sensor health" + env
  g(t) common plume envelope (rank-1, peak-normalised): set by fan speed, distance, heater voltage
  a    gas fingerprint (8) = c[fan, loc] * m[gas, V] * exp(kappa * (b - b_V)) * (1 + eps)
  r(t) everything else (sensor noise, small kinetic differences)
Rank-1 explains a median 99.3 % of the post-onset variance on this board.
"""
import numpy as np
from sklearn.covariance import LedoitWolf
from .data import BASE, REL_ON, REL_OFF, LOG_ADC_MAX

SAT = LOG_ADC_MAX - 1e-3


EVENT_RANK = 3


def decompose(x, return_event=False):
    """x: (T, 8) log counts. Returns b (8), g (T), a (8), residual (T, 8) [, E (T, 8)].
    g, a: rank-1 plume envelope and fingerprint. E: rank-3 reconstruction of the gas response
    (keeps per-sensor kinetic differences). residual = x - b - E (noise, fan-ramp shift)."""
    b = np.median(x[BASE], 0)
    pre_on = np.median(x[REL_ON - 8:REL_ON], 0)        # level just before release (after fan ramp)
    D = x - pre_on                                     # so g(t) starts at ~0 at gas onset
    post = slice(REL_ON, None)
    ok = x[post] < SAT                                   # ADC-saturated samples are censored
    cols = [s for s in range(8) if ok[:, s].all()]
    if not cols:                                       # every sensor hit the ADC ceiling at some point:
        cols = list(np.argsort(-ok.sum(0))[:4])        # fall back to the 4 least-saturated sensors
    u, s, vt = np.linalg.svd(D[post][:, cols], full_matrices=False)
    g = np.zeros(len(x))
    g[post] = u[:, 0] * s[0]
    if vt[0].sum() < 0:
        g = -g
    scale = np.quantile(np.abs(g[REL_ON:REL_OFF]), 0.95) + 1e-9
    g = g / scale
    a = np.zeros(8)
    for k in range(8):
        m = np.r_[np.zeros(REL_ON, bool), ok[:, k]]
        a[k] = (g[m] @ D[m, k]) / (g[m] @ g[m] + 1e-12)
    E = np.zeros_like(x)
    k = EVENT_RANK
    u2, s2, vt2 = np.linalg.svd(D[post], full_matrices=False)
    E[post] = (u2[:, :k] * s2[:k]) @ vt2[:k]
    E[post][~ok] = D[post][~ok]
    r = x - b - E                                      # fan-ramp shift and noise stay in the residual
    if return_event:
        return b, g, a, r, E
    return b, g, a, r


class C3AModel:
    pass


def fit(runs, n_iter=4):
    meta = runs.meta.reset_index(drop=True)
    N = len(runs)
    B, G, A, R, EV = (np.zeros((N, 8)), np.zeros((N, runs.x.shape[1])), np.zeros((N, 8)),
                      np.zeros_like(runs.x), np.zeros_like(runs.x))
    for i in range(N):
        B[i], G[i], A[i], R[i], EV[i] = decompose(runs.x[i], return_event=True)
    m = C3AModel()
    m.meta, m.B, m.G, m.A, m.R, m.EV, m.env = meta, B, G, A, R, EV, runs.env
    m.x = runs.x
    vs = sorted(meta.v.unique())
    m.b_v = {v: B[meta.v.values == v].mean(0) for v in vs}
    dB = B - np.stack([m.b_v[v] for v in meta.v])

    # amplitude model a = c[fan,loc] * m[gas,V] (alternating LS), then kappa from within-cell baseline spread
    fl = list(zip(meta.fan, meta["loc"]))
    gv = list(zip(meta.gas, meta.v))
    c = {k: 1.0 for k in set(fl)}
    for _ in range(n_iter):
        mg = {k: np.mean([A[i] / c[fl[i]] for i in range(N) if gv[i] == k], 0) for k in set(gv)}
        for k in c:
            idx = [i for i in range(N) if fl[i] == k]
            num = sum(A[i] @ mg[gv[i]] for i in idx); den = sum(mg[gv[i]] @ mg[gv[i]] for i in idx)
            c[k] = num / den
        norm = np.mean(list(c.values()))
        c = {k: v / norm for k, v in c.items()}
    mg = {k: np.mean([A[i] / c[fl[i]] for i in range(N) if gv[i] == k], 0) for k in set(gv)}
    ratio = np.array([A[i] / (c[fl[i]] * mg[gv[i]] + 1e-9) for i in range(N)])
    lr = np.log(np.clip(ratio, 0.05, 20))
    # kappa_s: pooled within-(gas,V,fan,loc) regression of log-amplitude ratio on baseline offset
    cell = meta.gas + meta.v.astype(str) + meta.fan.astype(str) + meta["loc"]
    lr_c = lr - pd_group_mean(lr, cell)
    dB_c = dB - pd_group_mean(dB, cell)
    m.kappa = np.array([(dB_c[:, s] @ lr_c[:, s]) / (dB_c[:, s] @ dB_c[:, s] + 1e-12) for s in range(8)])
    m.kappa_r2 = np.array([1 - ((lr_c[:, s] - m.kappa[s] * dB_c[:, s]) ** 2).sum() / ((lr_c[:, s] ** 2).sum() + 1e-12)
                           for s in range(8)])
    m.c, m.mg = c, mg
    # run-to-run fingerprint variability within (gas, V), additive in log-count units
    dev = np.array([A[i] - c[fl[i]] * mg[gv[i]] for i in range(N)])
    m.eps = {k: LedoitWolf().fit(dev[[i for i in range(N) if gv[i] == k]]).covariance_ for k in mg}
    # ASSUMPTION: sensitivity does not change with drift-induced baseline shifts (kappa applied = 0).
    # The fitted kappa explains <8 % of within-cell variance on 7 of 8 sensors, so it is stored, not used.
    m.kappa_used = np.zeros(8)
    m.dB = dB

    # plausibility references
    m.lo = {v: runs.x[meta.v.values == v].min((0, 1)) for v in vs}
    m.hi = {v: runs.x[meta.v.values == v].max((0, 1)) for v in vs}
    m.step_lim = 1.25 * np.quantile(np.abs(np.diff(runs.x, axis=1)).max(1), 0.98, axis=0)
    cos = {}
    for k in mg:
        idx = [i for i in range(N) if gv[i] == k]
        ref = mg[k] / np.linalg.norm(mg[k])
        cs = A[idx] @ ref / (np.linalg.norm(A[idx], axis=1) + 1e-12)
        cos[k] = float(np.quantile(cs, 0.01))
    m.cos_q01 = cos
    # co-movement: sensors with a strong response to this gas must rise together during release
    m.strong, m.comove_q01 = {}, {}
    for k in mg:
        st = [s for s in range(8) if abs(mg[k][s]) >= 0.3 * np.abs(mg[k]).max()]
        idx = [i for i in range(N) if gv[i] == k]
        mins = []
        for i in idx:
            D = (runs.x[i] - B[i])[REL_ON:REL_OFF][:, st]
            ok = D.std(0) > 1e-6
            if ok.sum() > 1:
                mins.append(np.nanmin(np.corrcoef(D[:, ok].T)))
        m.strong[k] = st
        m.comove_q01[k] = float(np.quantile(mins, 0.01)) if mins else -1.0
    from .checks import _longest
    fl_runs = np.array([[_longest(np.abs(np.diff(runs.x[i, REL_ON:REL_OFF, s])) < 1e-12) for s in range(8)]
                        for i in range(0, N, 5)])
    m.flat_lim = np.maximum(20, 1.5 * np.quantile(fl_runs, 0.995, axis=0))
    m.env_lo, m.env_hi = runs.env[:, :, :2].min((0, 1)), runs.env[:, :, :2].max((0, 1))
    return m


def pd_group_mean(X, keys):
    import pandas as pd
    df = pd.DataFrame(X)
    return df.groupby(keys.values).transform("mean").values
