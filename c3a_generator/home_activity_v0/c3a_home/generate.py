"""Generate sequences under explicit event / environment / sensor-health conditions.

Every random draw comes from its own seeded stream (baseline, event, noise, env,
health). Re-running with the same seed and one condition changed therefore gives a
controlled counterfactual: everything else stays identical.
"""
from dataclasses import dataclass, asdict, replace
import numpy as np
from .data import T_AXIS_H, SENSORS, CHANNELS
from .model import event_shape, smooth_env

HEALTH_STATES = ("healthy", "drift", "noisy", "stuck", "spikes")


@dataclass
class Condition:
    event: str = "background"          # background | banana | wine  (dataset classes)
    intensity: float = 1.0             # multiplier on the event response (ASSUMPTION: linear in log R)
    duration_h: float | None = None    # stimulus duration; None = sample from real durations
    temperature_c: float | None = None # window-mean temperature; None = reference (~27.3 C)
    humidity_pct: float | None = None  # window-mean relative humidity; None = reference (~57.6 %)
    health: str = "healthy"            # healthy | drift | noisy | stuck | spikes
    severity: float = 1.0              # drift: age in units of 30 days; noisy: noise x(1+2*sev);
                                       # spikes: count scale; stuck: unused
    sensor: int | None = None          # sensor affected by stuck/spikes (None = random)


def _streams(seed):
    ss = np.random.SeedSequence(seed)
    return dict(zip(["base", "event", "noise", "env", "health"],
                    [np.random.default_rng(s) for s in ss.spawn(5)]))


def generate(model, cond: Condition, seed: int):
    m, S, T = model, len(SENSORS), len(T_AXIS_H)
    rng = _streams(seed)
    beta, env_ref = m.beta, m.env_ref

    # baseline (sensor-to-sensor correlated, at reference environment)
    b = rng["base"].multivariate_normal(m.base_mean, m.base_cov)

    # environment trajectory: a real deviation shape shifted to the requested mean
    shape = m.env_shapes[rng["env"].integers(len(m.env_shapes))]
    mean_env = np.array([cond.temperature_c if cond.temperature_c is not None else env_ref[0],
                         cond.humidity_pct if cond.humidity_pct is not None else env_ref[1]])
    env = shape + mean_env
    # slow (between-window) env effect on baseline + fast within-window fluctuation effect
    x = b + (mean_env - env_ref) @ m.gamma.T + smooth_env(shape) @ beta.T

    # event response
    c = m.classes[cond.event]
    z = rng["event"].standard_normal(S + 3)
    L = np.linalg.cholesky(np.array(c["A_cov"]) + 1e-10 * np.eye(S))
    A = (np.array(c["A_mean"]) + L @ z[:S]) * cond.intensity
    tau_r = np.exp(c["log_tau_r"][0] + c["log_tau_r"][1] * z[S])
    tau_d = np.exp(c["log_tau_d"][0] + c["log_tau_d"][1] * z[S + 1])
    durs = c["dur_h"]
    dur = cond.duration_h if cond.duration_h is not None else durs[int(abs(z[S + 2]) * 1e6) % len(durs)]
    dur = min(dur, T_AXIS_H[-1])

    # sensor health
    hr = rng["health"]
    sensor = cond.sensor if cond.sensor is not None else int(hr.integers(S))
    noise_scale = 1.0
    if cond.health == "drift":
        age_days = 30.0 * cond.severity
        x = x + m.drift_per_day * age_days
        A = A * np.exp(m.sens_logslope_per_day * age_days)
    elif cond.health == "noisy":
        noise_scale = 1.0 + 2.0 * cond.severity
    x = x + np.outer(event_shape(T_AXIS_H, tau_r, tau_d, dur), A)

    # AR(1) noise with correlated innovations
    nr = rng["noise"]
    Li = np.linalg.cholesky(m.innov_cov + 1e-12 * np.eye(S))
    e = np.zeros((T, S))
    e[0] = (Li @ nr.standard_normal(S)) / np.sqrt(1 - m.phi ** 2)
    for t in range(1, T):
        e[t] = m.phi * e[t - 1] + Li @ nr.standard_normal(S)
    x = x + e * noise_scale

    fault_steps = []
    if cond.health == "stuck":
        t0 = int(hr.integers(T // 3, T - 10))
        x[t0:, sensor] = x[t0, sensor]
        fault_steps = list(range(t0, T))
    elif cond.health == "spikes":
        k = max(1, int(round(4 * cond.severity)))
        idx = hr.choice(np.arange(1, T - 1), size=k, replace=False)
        x[idx, sensor] += hr.uniform(0.5, 2.0, size=k)   # ASSUMPTION: sized from raw R5-R8 outliers (up to ~25x R)
        fault_steps = sorted(int(i) for i in idx)

    seq = np.c_[x, env]
    tags = asdict(cond)
    tags.update(seed=seed, duration_h=float(dur), tau_r_h=float(tau_r), tau_d_h=float(tau_d),
                temperature_c=float(env[:, 0].mean()), humidity_pct=float(env[:, 1].mean()),
                sensor=sensor if cond.health in ("stuck", "spikes") else None,
                fault_steps=fault_steps)
    return seq, tags


def generate_batch(model, conds, seed0=0):
    out = [generate(model, c, seed0 + i) for i, c in enumerate(conds)]
    return np.stack([o[0] for o in out]), [o[1] for o in out]


def counterfactuals(model, base: Condition, seed: int, **variations):
    """variations: field=[values...]; returns list of (label, seq, tags) sharing the seed."""
    res = [("base", *generate(model, base, seed))]
    for field, values in variations.items():
        for v in values:
            res.append((f"{field}={v}", *generate(model, replace(base, **{field: v}), seed)))
    return res


def to_frame(seq, tags=None):
    """Return a pandas DataFrame in the dataset's units (R in kOhm, T in C, H in %)."""
    import pandas as pd
    df = pd.DataFrame(seq, columns=CHANNELS)
    df[SENSORS] = np.exp(df[SENSORS])
    df.insert(0, "time_h", T_AXIS_H)
    return df
