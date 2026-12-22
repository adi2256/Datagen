"""Make synthetic runs from a fitted RespGen.

For each real training run (the "source") the generator makes k new runs of the same gas and
heater voltage. Each new run is built from up to four changes, switched on by `ops`:

  drift : clean-air part taken from a run of ANOTHER gas's recording session (as in C3A drift swap)
  where : move the run to another fan speed / distance (fan, loc). The plume level and the plume's
          time course come from real runs at the new place; the gas's own sensor pattern is kept.
          This can create gas x place combinations that were never recorded.
  state : change the sensors' sensitivity to that of another recording day ("swap"), or to a new
          one drawn from the spread seen across days ("sample").
  conv  : the conventional tricks (overall size x0.8-1.2, time shift +-5 s, small noise).

All changes are made to the gas response in log-count units, then the 12-bit ADC ceiling is applied.
"""
import numpy as np
from c3a.data import LOG_ADC_MAX, REL_ON

DEFAULT_OPS = ("drift", "where", "state", "conv")


def _pick(rng, idx):
    return int(idx[rng.integers(len(idx))]) if idx is not None and len(idx) else None


def make_one(g, i, rng, ops=DEFAULT_OPS, state_mode="swap", state_scale=1.0, where_p=0.5, target=None,
             volt_p=0.5):
    """target=(fan, loc) forces the new place (for realism tests); otherwise it is random.
    "volt" in ops: with probability volt_p, move the run to another heater voltage (needs "drift")."""
    meta = g.meta
    r = meta.iloc[i]
    gas, v, fan, loc, sess = r.gas, int(r.v), int(r.fan), r["loc"], r.session
    tags = dict(gas=gas, v=v, fan=fan, loc=loc, source=int(i), source_session=sess)

    # 0. heater voltage of the new run (tv); unchanged unless "volt" is switched on
    tv = v
    if "volt" in ops and rng.random() < volt_p:
        tv = int(g.vs[rng.integers(len(g.vs))])
    tags["v"] = tv
    if tv != v:
        tags["volt_from"] = v

    # 1. clean-air part
    d = i
    if "drift" in ops:
        cand = [s for s, gg in g.sessions.items() if gg != gas and (s, tv) in g.by_sv]
        s2 = cand[rng.integers(len(cand))]
        pool = g.by_sv[(s2, tv)]
        same_fan = pool[meta.fan.values[pool] == fan]
        d = _pick(rng, same_fan if len(same_fan) else pool)
        tags["drift_session"] = s2
    rr = g.R[d].copy()
    rr[g.runs.x[d] >= LOG_ADC_MAX - 1e-3] = 0.0
    base = g.B[d] + rr

    # 2. gas response, start from the source run's own response
    a_src = g.A[i]
    log_gain = np.zeros(8)
    env_g = g.G[i]
    tfan, tloc = fan, loc
    moved = target is not None or ("where" in ops and rng.random() < where_p)
    if moved:
        keys = [k for k in g.by_flv if k[2] == tv and (k[0], k[1]) != (fan, loc)]
        tfan, tloc, _ = (*target, tv) if target is not None else keys[rng.integers(len(keys))]
    if moved or tv != v:
        # plume time course from a real run at the new place / voltage (same gas if recorded there)
        p = _pick(rng, g.by_flvg.get((tfan, tloc, tv, gas)))
        if p is None:
            p = _pick(rng, g.by_flv[(tfan, tloc, tv)])
        env_g = g.G[p]
        log_gain += (g.c_log.loc[f"{tfan}|{tloc}|{tv}"].values - g.c_log.loc[f"{fan}|{loc}|{v}"].values)
        tags["where_template"] = int(p)
    if tv != v:
        log_gain += g.volt_shift(gas, v, tv)   # how this gas's sensor pattern changes with heater V
    tags.update(fan=int(tfan), loc=tloc)
    if "state" in ops:
        h_own = g.h_log.loc[f"{sess}|{v}"].values
        if state_mode == "swap":
            s3 = tags.get("drift_session")
            if s3 is None or f"{s3}|{tv}" not in g.h_log.index:
                keys = [k for k in g.h_log.index if k.endswith(f"|{tv}")]
                s3 = keys[rng.integers(len(keys))].rsplit("|", 1)[0]
            h_new = g.h_log.loc[f"{s3}|{tv}"].values
        else:
            h_new = rng.multivariate_normal(np.zeros(8), g.h_cov)
        log_gain += state_scale * (h_new - h_own)
    gain = np.exp(log_gain)
    D = g.EV[i] + np.outer(env_g, a_src * gain) - np.outer(g.G[i], a_src)

    if "conv" in ops:
        D = D * rng.uniform(0.8, 1.2)
        sh = int(rng.integers(-10, 11))
        D = np.roll(D, sh, axis=0)
        if sh > 0: D[:sh] = 0
        elif sh < 0: D[sh:] = D[sh - 1]
        D = D + rng.normal(0, 2 * g.sig, size=D.shape) * (np.arange(len(D))[:, None] >= REL_ON)
    x = np.minimum(base + D, LOG_ADC_MAX)
    env = g.runs.env[d].copy()
    env[:, 3] = g.runs.env[i][:, 3]
    tags["gain"] = np.round(gain, 3).tolist()
    return x, env, tags


def augment(g, k=2, seed=0, idx=None, **kw):
    """Returns X (n, T, 8), E (n, T, 4), tags (list of dicts with gas, v, fan, loc, ...),
    the same format as c3a.counterfactual_batch."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(g.meta)) if idx is None else idx
    X, E, T = [], [], []
    for i in idx:
        for _ in range(k):
            x, e, t = make_one(g, int(i), rng, **kw)
            X.append(x); E.append(e); T.append(t)
    return np.stack(X), np.stack(E), T
