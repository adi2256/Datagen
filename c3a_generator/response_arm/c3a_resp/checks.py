"""Let the C3A plausibility checks judge gas x heater-voltage pairs that have no training runs.

c3a.checks.check_run looks up the gas's typical sensor pattern at that voltage (m.mg[(gas, v)])
and fails with KeyError when the pair was never recorded. extend_check_model adds the missing
pairs to the C3A model m, IN PLACE: the pattern is the gas's pattern at its nearest recorded
voltage, shifted by the generator's voltage model; the tolerance thresholds are copied from that
nearest voltage. Pairs that already exist are not touched, so checks of other arms are unchanged.
"""
import numpy as np
from c3a.checks import check_run


def extend_check_model(gen, m):
    added = []
    for gas in gen.gases:
        seen = sorted(v for (g, v) in m.mg if g == gas)
        if not seen:
            continue
        for v in gen.vs:
            if (gas, v) in m.mg:
                continue
            vs = min(seen, key=lambda x: abs(x - v))
            k0 = (gas, vs)
            m.mg[(gas, v)] = m.mg[k0] * np.exp(gen.volt_shift(gas, vs, v))
            m.eps[(gas, v)] = m.eps[k0]
            m.cos_q01[(gas, v)] = m.cos_q01[k0]
            mg = m.mg[(gas, v)]
            m.strong[(gas, v)] = [s for s in range(8) if abs(mg[s]) >= 0.3 * np.abs(mg).max()]
            m.comove_q01[(gas, v)] = m.comove_q01[k0]
            added.append((gas, v))
    return added


def safe_keep(m, X, E, T):
    out = np.zeros(len(T), bool)
    for i, (x, e, t) in enumerate(zip(X, E, T)):
        try:
            out[i] = check_run(m, x, e, int(t["v"]), t["gas"])["ok"]
        except (IndexError, ValueError, KeyError, np.linalg.LinAlgError):
            out[i] = False
    return out
