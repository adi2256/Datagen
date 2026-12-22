"""UCI 487 csv files -> one row per 15-minute mixture. usage: extract.py CSV_DIR OUT.npz"""
import sys, glob, os
import numpy as np, pandas as pd
EDGES = np.array([0, 2.5, 5, 7.5, 10, 12.5, 15, 20, 25.5])   # seconds since the heater switched on
LAST = 300.0                                                  # use the last 5 minutes of each mixture


def window(t, hv_up, logr, t0, t1):
    """Mean log resistance per (time bin, sensor) over [t0, t1), plus cycle-to-cycle noise."""
    s = (t >= t0) & (t < t1)
    k = np.searchsorted(hv_up, t[s], side="right") - 1
    ph = t[s] - hv_up[k]
    b = np.digitize(ph, EDGES) - 1
    lr = logr[s]
    mean, noise = [], []
    for j in range(len(EDGES) - 1):
        cyc = pd.DataFrame(lr[b == j]).groupby(k[b == j]).mean().values
        mean.append(cyc.mean(0))
        noise.append(np.median(np.abs(np.diff(cyc, axis=0)), 0) / np.sqrt(len(cyc)))
    return np.concatenate(mean), np.concatenate(noise)


def main(src, out):
    X, N, B, M = [], [], [], []
    for day, f in enumerate(sorted(glob.glob(os.path.join(src, "*.csv")))):
        d = pd.read_csv(f).values
        t, co, rh, hv = d[:, 0], d[:, 1], d[:, 2], d[:, 5]
        logr = np.log(d[:, 6:20])
        up = t[1:][(hv[1:] > 0.5) & (hv[:-1] <= 0.5)]
        up = np.r_[up[0] - 25, up]                            # start of the (cut) first cycle
        # set-point blocks: 15-minute grid; short ramps between two set points are skipped
        n = int(round(t[-1] / 900))
        for i in range(n):
            t1 = min((i + 1) * 900, t[-1]) - 40
            t0 = t1 - LAST
            s = (t >= t0) & (t < t1)
            x, nz = window(t, up, logr, t0, t1)
            if i == 0:
                assert co[s].max() == 0, f
                B.append(x); continue
            steady = np.ptp(co[s]) < 0.05
            X.append(x); N.append(nz)
            M.append(dict(day=day, i=i, co=np.median(co[s]), rh=np.median(rh[s]), rh_range=np.ptp(rh[s]),
                          temp=np.median(d[s, 3]), steady=steady))
        print(os.path.basename(f), n, flush=True)
    M = pd.DataFrame(M)
    np.savez_compressed(out, X=np.array(X, np.float32), noise=np.array(N, np.float32), base=np.array(B, np.float32),
                        **{c: M[c].values for c in M})


main(*sys.argv[1:3])
