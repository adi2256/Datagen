"""Counterfactual batches from a fitted GAN, in the same format as c3a.counterfactual_batch."""
import numpy as np
from .train import encode_meta, GASES, FANS, LOCS, VS


def counterfactual_gan_batch(gm, runs, K=2, seed=0, swap_day=True):
    """For each training run: K synthetic runs with the same gas, fan, location and heater V, and a
    recording day (drift state) taken from a run of a DIFFERENT gas at the same V (as C3A drift-only).
    Fan trace and gas-flow trace are copied from the source run. Returns X (N*K,520,8), E (N*K,520,4), tags."""
    rng = np.random.default_rng(seed + 7919)
    meta = runs.meta
    c = encode_meta(meta, gm.day0, gm.day1)
    src = np.repeat(np.arange(len(meta)), K)
    cond = {k: v[src] for k, v in c.items()}
    donor = src.copy()
    if swap_day:
        for g in range(5):
            for v in range(5):
                rows = np.flatnonzero((cond["gas"] == g) & (cond["v"] == v))
                pool = np.flatnonzero((c["gas"] != g) & (c["v"] == v))
                if len(rows) and len(pool):
                    donor[rows] = pool[rng.integers(len(pool), size=len(rows))]
        cond["day"] = c["day"][donor]
    Y = gm.sample(cond, seed)
    X = Y[:, :, :8]
    E = np.concatenate([Y[:, :, 8:10], runs.env[src][:, :, 2:4]], 2)
    sess, dates = meta.session.values, meta.date.astype(str).values
    tags = [dict(gas=GASES[cond["gas"][i]], fan=FANS[cond["fan"][i]], loc=LOCS[cond["loc"][i]], v=VS[cond["v"][i]],
                 drift_session=str(sess[donor[i]]), donor_date=dates[donor[i]][:16], source=int(src[i]),
                 donor=int(donor[i]))
            for i in range(len(src))]
    return X, E, tags
