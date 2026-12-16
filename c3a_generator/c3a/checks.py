"""Plausibility checks for generated runs: ranges, temporal continuity, cross-sensor relations."""
import numpy as np
import pandas as pd
from .data import REL_ON, REL_OFF, LOG_ADC_MAX
from .model import decompose


def check_run(m, x, env, v, gas, fault_sensor=None, fault="none", margin=0.1):
    issues, expected = [], []
    exp_ok = lambda s: fault != "none" and s == fault_sensor
    lo, hi = m.lo[v], m.hi[v]
    span = hi - lo
    for s in range(8):
        bad = x[:, s].min() < lo[s] - margin * span[s] or x[:, s].max() > min(hi[s] + margin * span[s], LOG_ADC_MAX) + 1e-6
        if bad:
            (expected if exp_ok(s) else issues).append(f"range:S{s+1}")
    if (env[:, 0] < m.env_lo[0] - 1).any() or (env[:, 0] > m.env_hi[0] + 1).any():
        issues.append("range:T")
    if (env[:, 1] < max(0, m.env_lo[1] - 3)).any() or (env[:, 1] > min(100, m.env_hi[1] + 3)).any():
        issues.append("range:RH")
    steps = np.abs(np.diff(x, axis=0)).max(0)
    for s in np.flatnonzero(steps > m.step_lim):
        (expected if exp_ok(s) else issues).append(f"jump:S{s+1}")
    if fault != "stuck":
        flat = (np.abs(np.diff(x[REL_ON:REL_OFF], axis=0)) < 1e-12) & (x[REL_ON + 1:REL_OFF] < LOG_ADC_MAX - 1e-3)
        for s in range(8):
            if _longest(flat[:, s]) > m.flat_lim[s]:   # frozen longer than real runs ever are
                issues.append(f"flatline:S{s+1}")
    # cross-sensor: response pattern must match the gas fingerprint, sensors must co-move
    b, g, a, r = decompose(x)
    keep = [s for s in range(8) if not exp_ok(s)]
    ref = m.mg[(gas, v)][keep]
    cos = a[keep] @ ref / (np.linalg.norm(a[keep]) * np.linalg.norm(ref) + 1e-12)
    if cos < min(m.cos_q01[(gas, v)], 0.9):
        issues.append(f"fingerprint:cos={cos:.3f}")
    strong = [s for s in m.strong[(gas, v)] if s in keep]
    D = (x - b)[REL_ON:REL_OFF][:, strong]
    if len(strong) > 1 and D.std(0).min() > 1e-6:
        mc = np.nanmin(np.corrcoef(D.T))
        if mc < m.comove_q01[(gas, v)]:
            issues.append(f"comove:min_corr={mc:.2f}")
    return dict(ok=not issues, issues=issues, expected=expected)


def check_report(m, X, E, tags):
    rows = []
    for x, e, t in zip(X, E, tags):
        r = check_run(m, x, e, t["v"], t["gas"], t.get("fault_sensor"), t.get("fault", "none"))
        rows.append(dict(ok=r["ok"], issues=";".join(r["issues"]), expected=";".join(r["expected"]), **{
            k: t[k] for k in ("gas", "fan", "loc", "v", "drift_session", "fault") if k in t}))
    return pd.DataFrame(rows)


def _longest(f):
    best = cur = 0
    for v in f:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best
