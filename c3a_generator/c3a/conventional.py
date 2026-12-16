"""Conventional fixed-transformation augmentation baseline: noise, amplitude scaling, time shift."""
import numpy as np
from .data import REL_ON


def conventional_batch(x, env, k, seed=0):
    rng = np.random.default_rng(seed)
    X, E = [], []
    sig = np.median(np.abs(np.diff(x, axis=1)), axis=(0, 1)) + 1e-4
    for i in range(len(x)):
        for _ in range(k):
            pre = np.median(x[i, REL_ON - 8:REL_ON], 0)
            D = (x[i] - pre) * rng.uniform(0.8, 1.2)                 # scaling of the response
            sh = int(rng.integers(-10, 11))                           # +-5 s time shift
            D = np.roll(D, sh, axis=0)
            if sh > 0: D[:sh] = D[sh]
            elif sh < 0: D[sh:] = D[sh - 1]
            xx = pre + D + rng.normal(0, 2 * sig, size=D.shape)       # noise injection
            X.append(xx); E.append(env[i])
    return np.stack(X), np.stack(E)
