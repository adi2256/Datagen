"""Wind tunnel runs (one 8-sensor board) at 2 Hz, as produced by adapters/extract_windtunnel.py.

Per run: 520 steps x [log S1..S8 (raw ADC counts), T, RH, fan_actual, gas_flow].
Phases (seconds): baseline 2-12 s (before the fan ramp at ~13 s), gas release 20-201 s,
recovery 201-260 s.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd

HZ = 2
T_STEPS = 520
BASE = slice(4, 24)
REL_ON, REL_OFF = 40, 402
ADC_MAX = 4095.0
LOG_ADC_MAX = float(np.log(ADC_MAX))
GASES = ["Ammonia_10000", "Benzene_200", "CO_4000", "Methane_1000", "Toluene_200"]
SENSORS = [f"S{i}" for i in range(1, 9)]


@dataclass
class Runs:
    x: np.ndarray        # (N, T, 8) log sensor counts
    env: np.ndarray      # (N, T, 4) T, RH, fan_actual, gas_flow
    meta: pd.DataFrame   # gas, loc, fan, v, date, session

    def subset(self, idx):
        idx = np.asarray(idx)
        return Runs(self.x[idx], self.env[idx], self.meta.iloc[idx].reset_index(drop=True))

    def __len__(self):
        return len(self.x)


def load(npz_path, downsample=5):
    d = np.load(npz_path)
    X = d["X"]
    n, t, c = X.shape
    Y = X.reshape(n, t // downsample, downsample, c).mean(2)
    x = np.log(np.clip(Y[:, :, :8], 1, ADC_MAX))
    meta = pd.DataFrame({k: d[k] for k in ["gas", "loc", "fan", "v", "ts"]})
    meta["fan"] = meta["fan"].astype(int)
    meta["v"] = meta["v"].astype(int)
    meta["date"] = pd.to_datetime(meta["ts"], format="%Y%m%d%H%M")
    meta["session"] = meta["gas"].str.split("_").str[0] + "/" + meta["loc"]
    return Runs(x.astype(np.float64), Y[:, :, 8:].astype(np.float64), meta.drop(columns="ts"))
