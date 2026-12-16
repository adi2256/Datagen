"""Plausibility check that never crashes the loop.

c3a.checks.check_run raises IndexError when every sensor is ADC-saturated at some point after gas
release (decompose() then has no uncensored column to fit). Such a run is not plausible anyway,
so it is counted as a failed check here. (Shared c3a/ is left untouched.)
"""
import numpy as np
from c3a.checks import check_run


def safe_check(m, x, env, v, gas):
    try:
        return check_run(m, x, env, v, gas)["ok"]
    except (IndexError, ValueError, np.linalg.LinAlgError):
        return False


def safe_keep(m, X, E, T):
    return np.array([safe_check(m, x, e, t["v"], t["gas"]) for x, e, t in zip(X, E, T)], bool)
