"""Load the UCI 'Gas sensors for home activity monitoring' data and cut fixed windows.

Each window runs from PRE hours before stimulus onset to POST hours after it,
binned to STEP_S seconds. Sensor resistances are stored as log(R) (MOX sensors
respond roughly log-linearly to gas concentration); temperature and humidity raw.
"""
import numpy as np
import pandas as pd

SENSORS = [f"R{i}" for i in range(1, 9)]
ENV = ["T", "H"]
CHANNELS = SENSORS + ENV
STEP_S = 30
PRE_H, POST_H = 0.5, 1.0
N_STEPS = int(round((PRE_H + POST_H) * 3600 / STEP_S))   # 180
T_AXIS_H = -PRE_H + (np.arange(N_STEPS) + 0.5) * STEP_S / 3600.0


def load_windows(dat_path, meta_path, max_missing=0.05):
    d = pd.read_csv(dat_path, sep=r"\s+", skiprows=1, header=None,
                    names=["id", "time"] + CHANNELS)
    m = pd.read_csv(meta_path, sep=r"\s+")
    m["date"] = pd.to_datetime(m["date"], format="%m-%d-%y")
    day0 = m["date"].min()
    edges = -PRE_H + np.arange(N_STEPS + 1) * STEP_S / 3600.0
    windows, meta = [], []
    for rid, g in d.groupby("id"):
        b = np.digitize(g["time"].values, edges) - 1
        ok = (b >= 0) & (b < N_STEPS)
        if not ok.any():
            continue
        vals = g[CHANNELS].values[ok]
        df = pd.DataFrame(vals, columns=CHANNELS)
        df["bin"] = b[ok]
        binned = df.groupby("bin")[CHANNELS].median().reindex(range(N_STEPS))
        if binned.isna().any(axis=1).mean() > max_missing:
            continue
        binned = binned.interpolate(limit_direction="both")
        arr = binned.values.copy()
        arr[:, :8] = np.log(arr[:, :8])
        row = m.loc[m["id"] == rid].iloc[0]
        windows.append(arr)
        meta.append(dict(id=int(rid), event=row["class"], dt_h=float(row["dt"]),
                         day=int((row["date"] - day0).days)))
    return np.stack(windows), pd.DataFrame(meta)
