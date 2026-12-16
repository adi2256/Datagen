"""Plausibility checks: value ranges, temporal continuity, cross-sensor relations.

Bounds come from the real data. Faults the health tag declares (stuck sensor,
spikes) are expected to break some checks on the tagged sensor; those are reported
as 'expected' rather than failures.
"""
import numpy as np
from .data import T_AXIS_H, SENSORS, CHANNELS
from .model import smooth_env

S = len(SENSORS)


def check_sequence(model, seq, tags, range_margin=0.1, flat_steps=20, corr_strong=0.7, corr_flip=-0.3):
    m = model
    lo, hi = np.array(m.bounds_lo), np.array(m.bounds_hi)
    span = hi - lo
    lo_m, hi_m = lo - range_margin * span, hi + range_margin * span
    lo_m[9], hi_m[9] = max(lo_m[9], 0), min(hi_m[9], 100)     # RH physical limits
    fault_sensor = tags.get("sensor")
    fault = set(tags.get("fault_steps") or [])
    issues, expected = [], []

    def report(msg, ch=None):
        (expected if ch is not None and ch == fault_sensor and tags["health"] in ("stuck", "spikes")
         else issues).append(msg)

    if not np.isfinite(seq).all():
        issues.append("non-finite values")
    # 1) ranges
    for j, ch in enumerate(CHANNELS):
        if seq[:, j].min() < lo_m[j] or seq[:, j].max() > hi_m[j]:
            report(f"range:{ch}", j if j < S else None)
    # 2) temporal continuity: largest 30 s step vs real (1.25 x 98th pct of per-window max); flat-lining
    steps = np.abs(np.diff(seq, axis=0))
    lim = np.array(m.step_lim)
    for j, ch in enumerate(CHANNELS):
        if (steps[:, j] > lim[j]).any():
            report(f"jump:{ch}", j if j < S else None)
    for j in range(S):
        run = _longest_flat(seq[:, j])
        if run >= flat_steps:
            report(f"flatline:{SENSORS[j]}", j)
    # 3) cross-sensor relations
    ev = tags["event"]
    c = m.classes[ev]
    if ev != "background" and tags.get("intensity", 1) > 0:
        # response pattern across the 8 sensors must look like the class fingerprint
        env_dev = smooth_env(seq[:, S:]) - np.array(m.env_ref)
        x = seq[:, :S] - env_dev @ np.array(m.beta).T
        pre = T_AXIS_H < 0
        on = (T_AXIS_H > 0) & (T_AXIS_H <= tags["duration_h"])
        if fault_sensor is not None and tags["health"] in ("stuck", "spikes"):
            keep = [k for k in range(S) if k != fault_sensor]
        else:
            keep = list(range(S))
        resp = (np.median(x[on], 0) - np.median(x[pre], 0))[keep]
        ref = np.array(c["A_mean"])[keep]
        cos = resp @ ref / (np.linalg.norm(resp) * np.linalg.norm(ref) + 1e-12)
        if cos < min(c["cos_q01"], 0.5):
            issues.append(f"fingerprint:cos={cos:.2f}")
    # sensors that move together in real data must still do so (residual corr. sign)
    d = np.diff(seq[:, :S], axis=0)
    rc = np.array(m.resid_corr)
    if d.std(0).min() > 0:
        gc = np.corrcoef(d.T)
        strong = rc > corr_strong            # e.g. R1-R4 block, R7-R8 pair
        np.fill_diagonal(strong, False)
        bad = strong & (gc < corr_flip)
        if fault_sensor is not None and tags["health"] in ("stuck", "spikes"):
            bad[fault_sensor, :] = bad[:, fault_sensor] = False
        if bad.any():
            issues.append(f"corr_sign:{int(bad.sum() // 2)} pairs")
    return dict(ok=not issues, issues=issues, expected=expected)


def _longest_flat(v, tol=1e-9):
    best = cur = 0
    for dv in np.abs(np.diff(v)):
        cur = cur + 1 if dv < tol else 0
        best = max(best, cur)
    return best


def check_batch(model, seqs, tags):
    res = [check_sequence(model, s, t) for s, t in zip(seqs, tags)]
    return res
