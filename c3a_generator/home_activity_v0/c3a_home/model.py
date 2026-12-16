"""Fit the interpretable C3A generator components from real windows.

Signal model for sensor s (log resistance) at time t:
    x_s(t) = b_s + beta_s . (env(t) - env_ref)      environment
           + A_s * h(t; tau_r, tau_d, dur)           event (first-order kinetics)
           + e_s(t)                                  AR(1) noise, correlated across sensors
Sensor health effects are applied on top in health.py.
"""
import json
import numpy as np
from sklearn.covariance import LedoitWolf
from .data import T_AXIS_H, SENSORS

TAU_GRID = np.geomspace(0.02, 1.5, 25)   # hours


SMOOTH = 10   # steps (5 min): sensors follow slow T/H changes, not the T/H probe's fast jitter


def smooth_env(e, k=SMOOTH):
    """Centred moving average along time (edge-padded); e: (T, 2)."""
    pad = np.pad(e, ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge")
    ker = np.ones(k) / k
    return np.stack([np.convolve(pad[:, j], ker, mode="valid") for j in range(e.shape[1])], 1)


def event_shape(t, tau_r, tau_d, dur):
    """First-order rise during exposure, exponential recovery after; peak normalised to 1."""
    h = np.zeros_like(t)
    on = (t >= 0) & (t <= dur)
    h[on] = 1 - np.exp(-t[on] / tau_r)
    h_end = 1 - np.exp(-dur / tau_r)
    off = t > dur
    h[off] = h_end * np.exp(-(t[off] - dur) / tau_d)
    return h / max(h_end, 1e-9)


def shrunk_cov(X):
    """Ledoit-Wolf on standardised data (shrinks correlations, keeps each sensor's own variance)."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    C = LedoitWolf().fit((X - mu) / sd).covariance_
    return mu, C * np.outer(sd, sd)


def _fit_event(y, dur):
    """y: (T, 8) env-corrected deviation from pre-onset baseline. Grid-search taus, LS amplitudes."""
    best = None
    for tr in TAU_GRID:
        for td in TAU_GRID:
            h = event_shape(T_AXIS_H, tr, td, dur)
            hh = h @ h
            if hh < 1e-9:
                continue
            A = h @ y / hh
            sse = ((y - np.outer(h, A)) ** 2).sum()
            if best is None or sse < best[0]:
                best = (sse, tr, td, A)
    return best[1], best[2], best[3]


class C3AModel:
    def __init__(self, params):
        self.p = params
        for k, v in params.items():
            setattr(self, k, np.array(v) if isinstance(v, list) else v)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.p, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f))


def fit_model(W, meta):
    S = len(SENSORS)
    pre = T_AXIS_H < 0
    env_ref = W[:, :, 8:].reshape(-1, 2).mean(0)

    # 1) Environment sensitivity: within-window regression on pre-onset + background windows
    rows_x, rows_e = [], []
    for w, ev in zip(W, meta["event"]):
        sel = np.ones(len(w), bool) if ev == "background" else pre
        seg = w[sel]
        rows_x.append(seg[:, :S] - seg[:, :S].mean(0))
        es = smooth_env(seg[:, S:])
        rows_e.append(es - es.mean(0))
    X, E = np.vstack(rows_x), np.vstack(rows_e)
    beta = np.linalg.lstsq(E, X, rcond=None)[0].T          # (8, 2): d logR / d(T,H)

    # 2) Per-window baseline (referred to env_ref), event fit, residuals
    base, events, resid = [], [], []
    for w, (_, r) in zip(W, meta.iterrows()):
        env_dev = smooth_env(w[:, S:]) - env_ref
        x_env = w[:, :S] - env_dev @ beta.T
        b = x_env[pre].mean(0)
        y = x_env - b
        tr, td, A = _fit_event(y, min(r["dt_h"], T_AXIS_H[-1]))
        fit = np.outer(event_shape(T_AXIS_H, tr, td, min(r["dt_h"], T_AXIS_H[-1])), A)
        base.append(b)
        events.append(dict(event=r["event"], tau_r=tr, tau_d=td, A=A, day=r["day"]))
        resid.append(y - fit)
    base = np.array(base)
    days = meta["day"].values.astype(float)

    # 3) Between-window baseline model: b = b0 + drift*day + gamma.(env_mean - env_ref) + u
    #    (the slow env effect on baselines is NOT the same as the fast within-window beta)
    raw_base = np.array([w[pre, :S].mean(0) for w in W])
    env_mean = np.array([w[pre, S:].mean(0) for w in W]) - env_ref
    days = meta["day"].values.astype(float)
    Xd = np.c_[np.ones_like(days), days - days.mean(), env_mean]
    coef = np.linalg.lstsq(Xd, raw_base, rcond=None)[0]
    drift_per_day, gamma = coef[1], coef[2:].T                  # (8,), (8, 2)
    base_mu, base_cov = shrunk_cov(raw_base - Xd[:, 1:] @ coef[1:])

    # 4) Event fingerprints per class
    classes = {}
    for c in sorted(set(meta["event"])):
        ev = [e for e in events if e["event"] == c]
        A = np.array([e["A"] for e in ev])
        cov = shrunk_cov(A)[1] if len(A) > 2 else np.diag(A.var(0) + 1e-6)
        if c == "background":                     # no stimulus by definition
            A, cov = np.zeros_like(A), np.zeros((S, S))
        Ahat = A.mean(0)
        cos = (A @ Ahat) / (np.linalg.norm(A, axis=1) * np.linalg.norm(Ahat) + 1e-12)
        cos = cos if c != "background" else np.ones(1)
        classes[c] = dict(A_mean=Ahat.tolist(), A_cov=cov.tolist(),
                          log_tau_r=[float(np.mean(np.log([e["tau_r"] for e in ev]))),
                                     float(np.std(np.log([e["tau_r"] for e in ev])))],
                          log_tau_d=[float(np.mean(np.log([e["tau_d"] for e in ev]))),
                                     float(np.std(np.log([e["tau_d"] for e in ev])))],
                          dur_h=[e for e in meta.loc[meta.event == c, "dt_h"].tolist()],
                          cos_q01=float(np.quantile(cos, 0.01)), n=len(ev))

    # sensitivity loss over time (all non-background events): log|A| trend
    nb = [e for e in events if e["event"] != "background"]
    # (sensitivity trend over the collection period; used by the 'drift' health state)
    la = np.log(np.abs(np.array([e["A"] for e in nb])) + 1e-6)
    dd = np.array([e["day"] for e in nb], float)
    sens_slope = np.linalg.lstsq(np.c_[np.ones_like(dd), dd], la, rcond=None)[0][1]

    # 5) Noise: AR(1) per sensor with correlated innovations, fitted on clean segments only
    #    (pre-onset part of every window + whole background windows), after env correction
    segs = []
    for w, ev in zip(W, meta["event"]):
        seg = w if ev == "background" else w[pre]
        es = smooth_env(seg[:, S:])
        x_env = seg[:, :S] - (es - es.mean(0)) @ beta.T
        x_env = x_env - x_env.mean(0)
        segs.append(x_env)
    num = sum((r[1:] * r[:-1]).sum(0) for r in segs)
    den = sum((r[:-1] ** 2).sum(0) for r in segs)
    phi = np.clip(num / den, 0, 0.995)
    innov = np.vstack([r[1:] - phi * r[:-1] for r in segs])
    innov_cov = np.cov(innov.T)

    # 6) Env trajectories (deviation shapes) to resample; real bounds for checks
    env_shapes = (W[:, :, S:] - W[:, :, S:].mean(1, keepdims=True))   # raw (probe jitter kept)
    flat = W.reshape(-1, W.shape[2])
    resid_corr = np.corrcoef(np.diff(W[:, :, :S], axis=1).reshape(-1, S).T)   # step co-movement

    params = dict(
        sensors=SENSORS, env_ref=env_ref.tolist(), beta=beta.tolist(), gamma=gamma.tolist(),
        base_mean=base_mu.tolist(), base_cov=base_cov.tolist(),
        base_day_mean=float(days.mean()),
        drift_per_day=drift_per_day.tolist(), sens_logslope_per_day=sens_slope.tolist(),
        classes=classes, phi=phi.tolist(), innov_cov=innov_cov.tolist(),
        env_shapes=env_shapes.round(4).tolist(),
        bounds_lo=np.quantile(flat, 0.0005, axis=0).tolist(),
        bounds_hi=np.quantile(flat, 0.9995, axis=0).tolist(),
        step_lim=(1.25 * np.quantile(np.abs(np.diff(W, axis=1)).max(1), 0.98, axis=0)).tolist(),
        resid_corr=resid_corr.tolist(),
        env_range=[flat[:, 8].min(), flat[:, 8].max(), flat[:, 9].min(), flat[:, 9].max()],
    )
    params = json.loads(json.dumps(params, default=float))
    return C3AModel(params)
