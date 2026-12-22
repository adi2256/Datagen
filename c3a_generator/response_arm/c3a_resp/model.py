"""Gas-response model for the C3A wind-tunnel generator (response arm).

Plain-language summary
----------------------
Each real run is split into two parts, as in the GAN's "routed" design:
  * the clean-air part (baseline): what the sensors read with no gas. It carries the sensor's
    drift state and the recording date, so it is the "shortcut" a classifier must not learn;
  * the gas response: how much and how fast each of the 8 sensors moves once gas arrives.

The original C3A generator only swapped the clean-air part. This module also models the gas
response, as a product of three factors, each fitted from the training runs only:

    response size of sensor s  =  gas strength m[gas, V, s]          (what the gas does to the sensor)
                               x  plume level  c[fan, loc, V, s]     (how much gas reaches the board;
                                                                       shared by all gases)
                               x  sensor state h[session, V, s]      (sensitivity on that day; drift)

All three are fitted on log scale, so "x" becomes "+": log size = m + c + h + noise.
Because the plume level c is shared by all gases, the model can predict a gas at a distance or fan
speed where that gas was never recorded (an "unseen condition combination"). Because the sensor
state h is estimated per recording session, the model can move a run's sensitivity to that of
another day, the response-side version of the drift swap.
"""
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from c3a.model import decompose, SAT
from c3a.data import REL_ON

FLOOR = 0.02          # log-count response below this is treated as "no response" when taking logs


def _alt_means(y, keys_a, keys_b, keys_c, n_iter=15):
    """Additive model y = A[keys_a] + B[keys_b] + C[keys_c] fitted by alternating group means
    (one column at a time). Returns the three per-row components."""
    a = np.zeros_like(y); b = np.zeros_like(y); c = np.zeros_like(y)
    for _ in range(n_iter):
        a = pd.DataFrame(y - b - c).groupby(keys_a).transform("mean").values
        b = pd.DataFrame(y - a - c).groupby(keys_b).transform("mean").values
        c = pd.DataFrame(y - a - b).groupby(keys_c).transform("mean").values
    return a, b, c


class RespGen:
    def volt_shift(self, gas, v, v2):
        """Change in log response size per sensor when `gas` moves from heater voltage v to v2.
        Uses the gas's own runs if it was recorded at both; otherwise the average change seen in
        the other gases (heater voltage sets the sensor temperature, which acts on all gases)."""
        k1, k2 = f"{gas}|{v}", f"{gas}|{v2}"
        if k1 in self.m_log.index and k2 in self.m_log.index:
            return self.m_log.loc[k2].values - self.m_log.loc[k1].values
        diffs = [self.m_log.loc[f"{g2}|{v2}"].values - self.m_log.loc[f"{g2}|{v}"].values
                 for g2 in self.gases if g2 != gas
                 and f"{g2}|{v}" in self.m_log.index and f"{g2}|{v2}" in self.m_log.index]
        return np.mean(diffs, 0) if diffs else np.zeros(self.m_log.shape[1])


def fit_generator(runs, seed=0, shrink_h=0.5):
    """Fit the response model on training runs only. ~1 min for 7,000 runs on one core."""
    meta = runs.meta.reset_index(drop=True)
    N, T, S = runs.x.shape
    B, G, A, R, EV = (np.zeros((N, S)), np.zeros((N, T)), np.zeros((N, S)),
                      np.zeros_like(runs.x), np.zeros_like(runs.x))
    for i in range(N):
        B[i], G[i], A[i], R[i], EV[i] = decompose(runs.x[i], return_event=True)
    la = np.log(np.abs(A) + FLOOR)
    gv = (meta.gas + "|" + meta.v.astype(str)).values
    flv = (meta.fan.astype(str) + "|" + meta["loc"] + "|" + meta.v.astype(str)).values
    sv = (meta.session + "|" + meta.v.astype(str)).values
    m_, c_, h_ = _alt_means(la, gv, flv, sv)
    # sensor state h: shrink toward 0 (a session effect also holds some gas x distance chemistry,
    # which should not be moved across gases at full strength)
    h_ = h_ * shrink_h
    g = RespGen()
    g.runs, g.meta, g.B, g.G, g.A, g.R, g.EV = runs, meta, B, G, A, R, EV
    g.c_log = pd.DataFrame(c_).groupby(flv).mean()           # plume level per (fan, loc, V)
    g.h_log = pd.DataFrame(h_).groupby(sv).mean()            # sensor state per (session, V)
    g.h_row = h_
    g.resid_sd = float(np.std(la - m_ - c_ - h_ / shrink_h))
    # spread of sensor states across sessions: used to sample new, plausible sensitivity states
    H = g.h_log.values
    g.h_cov = LedoitWolf().fit(H - H.mean(0)).covariance_ if len(H) > 8 else np.cov(H.T)
    g.flv, g.sv = flv, sv
    g.m_log = pd.DataFrame(m_).groupby(gv).mean()             # gas strength per (gas, V)
    g.vs = sorted(int(x) for x in meta.v.unique())
    g.gases = sorted(meta.gas.unique())
    g.by_flv = {k: np.array(v) for k, v in meta.groupby(["fan", "loc", "v"]).indices.items()}
    g.by_flvg = {k: np.array(v) for k, v in meta.groupby(["fan", "loc", "v", "gas"]).indices.items()}
    g.by_sv = {k: np.array(v) for k, v in meta.groupby(["session", "v"]).indices.items()}
    g.sessions = meta.groupby("session").gas.first()
    g.sig = np.median(np.abs(np.diff(runs.x, axis=1)), axis=(0, 1)) + 1e-4
    g.seed = seed
    return g
