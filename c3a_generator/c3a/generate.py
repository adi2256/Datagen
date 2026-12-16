"""Generate runs under explicit event / environment / sensor-health conditions.

A synthetic run = (drift-state donor with its own gas response removed: baseline, room T/RH, noise)
                + (gas response of a real run of the target gas at the target fan speed, distance and
                   heater V, with its fingerprint re-sampled from the fitted gas model)
                + optional sensor faults, then ADC saturation.
Swapping the donor session changes the drift state (baseline, room T/RH, noise) and nothing else;
swapping fan/loc changes ventilation and distance and nothing else.
"""
from dataclasses import dataclass, asdict
import numpy as np
from .data import LOG_ADC_MAX
from .model import SAT


@dataclass
class Condition:
    gas: str                      # event
    fan: int                      # environment: fan set point 0 / 60 / 100 (ventilation)
    loc: str                      # environment: L1 (near source) .. L6 (far)
    v: int                        # sensor operating state: heater set point 400..600 V
    drift_session: str            # sensor drift state: a recording session, e.g. "CO/L3" (dates in meta)
    intensity: float = 1.0        # extra multiplier on the fingerprint (1 = data-fitted)
    fault: str = "none"           # none | stuck | spikes
    fault_sensor: int | None = None


def _pick(rng, idx):
    return int(idx[rng.integers(len(idx))]) if len(idx) else None


def generate(m, cond: Condition, seed: int):
    rng = np.random.default_rng(seed)
    meta = m.meta
    # drift-state donor (same heater voltage; prefer same fan so the room/fan trace matches)
    if not hasattr(m, "_by_sv"):
        m._by_sv = {k: np.array(v) for k, v in meta.groupby(["session", "v"]).indices.items()}
        m._by_flvg = {k: np.array(v) for k, v in meta.groupby(["fan", "loc", "v", "gas"]).indices.items()}
    pool = m._by_sv.get((cond.drift_session, cond.v), np.array([], int))
    same_fan = pool[meta.fan.values[pool] == cond.fan]
    d = _pick(rng, same_fan if len(same_fan) else pool)
    if d is None:
        raise ValueError(f"no donor run for session={cond.drift_session} v={cond.v}")
    # plume envelope library for the target ventilation/distance/voltage
    # (same gas: the grid is fully crossed, so every gas has runs at every fan/loc/V; this keeps
    #  gas-specific sensor kinetics and avoids amplifying noise from weak-response envelopes)
    lib = m._by_flvg.get((cond.fan, cond.loc, cond.v, cond.gas), np.array([], int))
    p = _pick(rng, lib)
    if p is None:
        raise ValueError(f"no plume run for fan={cond.fan} loc={cond.loc} v={cond.v}")

    r = m.R[d].copy()
    r[m.x[d] >= SAT] = 0.0                       # donor residual is unknown where donor was saturated
    base = m.B[d] + r
    key = (cond.gas, cond.v)
    eps = rng.multivariate_normal(np.zeros(8), m.eps[key])
    a = ((m.c[(cond.fan, cond.loc)] * m.mg[key] + eps) * np.exp(m.kappa_used * m.dB[d])
         * cond.intensity)
    # real multi-rank response of the plume run, with its fingerprint moved to the sampled one
    x = base + m.EV[p] + np.outer(m.G[p], a - m.A[p])

    fault_steps, fs = [], None
    if cond.fault != "none":
        fs = cond.fault_sensor if cond.fault_sensor is not None else int(rng.integers(8))
        T = len(x)
        if cond.fault == "stuck":
            t0 = int(rng.integers(T // 4, T - 20))
            x[t0:, fs] = x[t0, fs]; fault_steps = list(range(t0, T))
        elif cond.fault == "spikes":
            idx = rng.choice(np.arange(1, T - 1), size=4, replace=False)
            x[idx, fs] += rng.uniform(0.5, 1.5, size=4); fault_steps = sorted(int(i) for i in idx)
    x = np.minimum(x, LOG_ADC_MAX)               # 12-bit ADC saturation, as on the real board

    env = m.env[d].copy()
    env[:, 3] = m.env[p][:, 3]                   # gas-flow (release timing) from the plume run
    tags = asdict(cond)
    tags.update(seed=seed, donor=int(d), plume=int(p), fault_sensor=fs, fault_steps=fault_steps,
                donor_gas=str(meta.gas.values[d]), donor_date=str(meta.date.values[d])[:16])
    return x, env, tags


def counterfactual_batch(m, idx, k, seed=0, swap=("drift", "ventilation"), exclude_same_gas=True):
    """For each real run in idx make k copies of the same gas (same heater V) with the drift state
    and/or ventilation+distance swapped to other values seen in the model's training data."""
    rng = np.random.default_rng(seed)
    meta = m.meta
    sessions = meta.groupby("session").gas.first()
    fl = sorted(set(zip(meta.fan, meta["loc"])))
    X, E, T = [], [], []
    for i in idx:
        r = meta.iloc[i]
        for j in range(k):
            if "drift" in swap:
                cand = [s for s, g in sessions.items() if (g != r.gas or not exclude_same_gas)]
                sess = cand[rng.integers(len(cand))]
            else:
                sess = r.session
            fan, loc = fl[rng.integers(len(fl))] if "ventilation" in swap else (r.fan, r["loc"])
            c = Condition(gas=r.gas, fan=int(fan), loc=loc, v=int(r.v), drift_session=sess)
            try:
                x, e, t = generate(m, c, int(rng.integers(2**31)))
            except ValueError:
                continue
            X.append(x); E.append(e); T.append(t)
    return np.stack(X), np.stack(E), T
