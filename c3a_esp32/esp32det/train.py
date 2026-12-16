"""Tiny models (MLP on 32 features, 1D CNN on the raw 20x8 window), training and evaluation."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score
from .windows import (gas_windows, clean_windows_real, clean_windows_trace, stream, REL_ON, REL_OFF,
                      LABEL, N_FEAT, W)


def build(kind, seed):
    tf.keras.utils.set_random_seed(seed)
    if kind == "mlp":
        m = tf.keras.Sequential([tf.keras.Input((N_FEAT,)),
                                 tf.keras.layers.Dense(32, activation="relu"),
                                 tf.keras.layers.Dense(16, activation="relu"),
                                 tf.keras.layers.Dense(6)])
    else:  # 1d cnn on (20, 8)
        m = tf.keras.Sequential([tf.keras.Input((W, 8)),
                                 tf.keras.layers.Conv1D(16, 5, strides=2, activation="relu"),
                                 tf.keras.layers.Conv1D(16, 3, strides=2, activation="relu"),
                                 tf.keras.layers.GlobalAveragePooling1D(),
                                 tf.keras.layers.Dense(16, activation="relu"),
                                 tf.keras.layers.Dense(6)])
    m.compile(tf.keras.optimizers.Adam(3e-3),
              tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    return m


class Detector:
    """Standardisation + keras model. kind: mlp | cnn."""
    def __init__(self, kind="mlp", seed=0, epochs=15):
        self.kind, self.seed, self.epochs = kind, seed, epochs

    def fit(self, X, y):
        ax = 0 if self.kind == "mlp" else (0, 1)
        self.mu = X.mean(ax).astype(np.float32)
        self.sd = (X.std(ax) + 1e-3).astype(np.float32)
        cw = len(y) / (6 * np.bincount(y, minlength=6).clip(1))
        self.m = build(self.kind, self.seed)
        sw = cw[y].astype(np.float32)
        self.m.fit((X - self.mu) / self.sd, y, sample_weight=sw, epochs=self.epochs, batch_size=512,
                   verbose=0, shuffle=True)
        return self

    def proba(self, X):
        sh = X.shape
        Z = ((X.reshape(-1, *sh[-(1 if self.kind == "mlp" else 2):]) - self.mu) / self.sd)
        p = tf.nn.softmax(self.m.predict(Z, batch_size=8192, verbose=0)).numpy()
        return p.reshape(*sh[:-(1 if self.kind == "mlp" else 2)], 6)


def training_set(x, labels, kind, clean_traces=None, hop=30):
    """Gas windows from runs x (real and/or synthetic) + clean windows (real pre-release, optional
    C3A clean traces)."""
    k = "feat" if kind == "mlp" else "raw"
    Xg, yg = gas_windows(x, labels, hop=hop, kind=k)
    parts, ys = [Xg], [yg]
    Xc, yc = clean_windows_real(x, kind=k); parts.append(Xc); ys.append(yc)
    if clean_traces is not None:
        Xt, yt = clean_windows_trace(clean_traces, kind=k); parts.append(Xt); ys.append(yt)
    return np.concatenate(parts), np.concatenate(ys)


def alarms(p, thr=0.6, n_on=3):
    """p: (n_win, 6) -> per-window alarm state (0 none / gas class), device alarm rule (clear after 5 clean)."""
    state, run_k, run_n, clean_n, out = 0, -1, 0, 0, []
    for q in p:
        k = int(q.argmax())
        if k > 0 and q[k] >= thr:
            run_n = run_n + 1 if k == run_k else 1; run_k = k; clean_n = 0
            if run_n >= n_on:
                state = k
        else:
            run_k, run_n = -1, 0
            clean_n = clean_n + 1 if k == 0 else 0
            if clean_n >= 5:
                state = 0
        out.append(state)
    return np.array(out)


def evaluate(det, x, labels, kind):
    """Real test runs x (N,T,8), labels 1..5. Window metrics + streaming alarm metrics."""
    k = "feat" if kind == "mlp" else "raw"
    Xg, yg = gas_windows(x, labels, hop=30, kind=k)
    Xc, yc = clean_windows_real(x, kind=k)
    X, y = np.concatenate([Xg, Xc]), np.concatenate([yg, yc])
    pred = det.proba(X).argmax(-1)
    present = sorted(set(y))
    res = dict(macro_f1=f1_score(y, pred, average="macro", labels=present),
               gas_f1=f1_score(y[y > 0], pred[y > 0], average="macro", labels=[c for c in present if c > 0]),
               far_window=float((pred[y == 0] > 0).mean()),
               miss_window=float((pred[y > 0] == 0).mean()))
    # streaming, hop 1 s
    S, ends = stream(x, hop=2, kind=k)
    P = det.proba(S)
    pre = ends <= REL_ON
    lat, wrong, fa = [], 0, 0
    for i in range(len(x)):
        a = alarms(P[i])
        fa += int((a[pre] > 0).any())
        post = (ends > REL_ON) & (ends <= REL_OFF)
        ap = a[post]; ep = ends[post]
        first = np.flatnonzero(ap > 0)
        if len(first) and ap[first[0]] != labels[i]:
            wrong += 1
        hit = np.flatnonzero(ap == labels[i])
        lat.append((ep[hit[0]] - REL_ON) / 2 if len(hit) else np.nan)
    lat = np.array(lat)
    res.update(run_false_alarm=fa / len(x), run_wrong_first_alarm=wrong / len(x),
               run_missed=float(np.isnan(lat).mean()), latency_median_s=float(np.nanmedian(lat)),
               latency_p90_s=float(np.nanpercentile(lat, 90)))
    return res
