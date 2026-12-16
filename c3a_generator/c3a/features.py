"""Run-level features for a small gas classifier (stand-in for the later int8 1D CNN)."""
import numpy as np
from .data import BASE, REL_ON, REL_OFF


def features(x, env, v, which="full"):
    """x: (N, T, 8), env: (N, T, 4), v: (N,). which: full | response | baseline."""
    b = np.median(x[:, BASE], 1)
    pre = np.median(x[:, REL_ON - 8:REL_ON], 1)
    D = x - pre[:, None, :]
    med = np.median(D[:, REL_ON:REL_OFF], 1)
    mx = D[:, REL_ON:REL_OFF].max(1)
    fp = med / (np.linalg.norm(med, axis=1, keepdims=True) + 1e-9)
    rec = D[:, -40:].mean(1)
    th = env[:, BASE, :2].mean(1)
    vv = np.asarray(v, float)[:, None]
    if which == "baseline":
        return np.c_[b, th, vv]
    if which == "response":
        return np.c_[med, mx, fp, rec, vv]
    return np.c_[b, th, med, mx, fp, rec, vv]
