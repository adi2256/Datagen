"""Streaming windows and on-device features (the firmware computes exactly the same thing).

Device loop at 2 Hz: read 8 MOX sensors, take log(ADC counts), keep the last W=20 samples (10 s).
A clean-air reference b (8) is held by the device (here: median of 2-7 s of each run, before the fan
ramp and before gas release). Every hop the window is turned into 32 features:

    d      = x_window - b                       (20 x 8, log-ratio to clean air)
    mean   = mean_t d                            (8)   response level
    last   = d[-1]                               (8)   current level
    slope  = mean(d[-4:]) - mean(d[:4])          (8)   rising / falling
    fp     = mean / (||mean|| + 0.05)            (8)   normalised fingerprint (gas identity)

No absolute baseline, no date, no T/RH: the absolute baseline is what encodes the recording session
(the confound), so the detector only sees change relative to its own clean-air reference.
Labels: 0 = clean air, 1..5 = GASES order below.
"""
import numpy as np

HZ = 2
W = 20                       # 10 s window
REF = slice(4, 14)           # 2-7 s clean-air reference
REL_ON, REL_OFF = 40, 402    # gas release 20 s .. 201 s
CLEAN_REAL = (20, 40)        # 10-20 s: after reference, includes the fan ramp, before release
GAS_FIRST_END = REL_ON + 30  # first gas window ends 15 s after release (plume travel time)
GASES = ["Ammonia_10000", "Benzene_200", "CO_4000", "Methane_1000", "Toluene_200"]
CLASSES = ["clean_air", "ammonia", "benzene", "co", "methane", "toluene"]
LABEL = {g: i + 1 for i, g in enumerate(GASES)}
N_FEAT = 32
FP_EPS = 0.05


def ref_of(x):
    """x: (N, T, 8) -> (N, 8) clean-air reference."""
    return np.median(x[:, REF], 1)


def feats(win, ref):
    """win: (..., W, 8), ref: (..., 8) -> (..., 32) float32."""
    d = win - ref[..., None, :]
    mean = d.mean(-2)
    last = d[..., -1, :]
    slope = d[..., -4:, :].mean(-2) - d[..., :4, :].mean(-2)
    fp = mean / (np.linalg.norm(mean, axis=-1, keepdims=True) + FP_EPS)
    return np.concatenate([mean, last, slope, fp], -1).astype(np.float32)


def raw_window(win, ref):
    """For the 1D CNN: (..., W, 8) log-ratio window."""
    return (win - ref[..., None, :]).astype(np.float32)


def gas_windows(x, labels, hop=30, kind="feat"):
    """Windows inside the release period of gas runs. x: (N, T, 8). labels: (N,) int."""
    ref = ref_of(x)
    ends = np.arange(GAS_FIRST_END, REL_OFF + 1, hop)
    out = []
    for e in ends:
        w = x[:, e - W:e]
        out.append(feats(w, ref) if kind == "feat" else raw_window(w, ref))
    X = np.stack(out, 1).reshape(-1, *out[0].shape[1:])
    y = np.repeat(labels, len(ends))
    return X, y


def clean_windows_real(x, kind="feat"):
    ref = ref_of(x)
    w = x[:, CLEAN_REAL[0]:CLEAN_REAL[1]]
    return (feats(w, ref) if kind == "feat" else raw_window(w, ref)), np.zeros(len(x), int)


def clean_windows_trace(x, hop=40, kind="feat"):
    """Whole-run clean-air traces (C3A: real drift donor with its gas response removed)."""
    ref = ref_of(x)
    ends = np.arange(CLEAN_REAL[1], x.shape[1] + 1, hop)
    out = [(feats(x[:, e - W:e], ref) if kind == "feat" else raw_window(x[:, e - W:e], ref)) for e in ends]
    X = np.stack(out, 1).reshape(-1, *out[0].shape[1:])
    return X, np.zeros(len(X), int)


def stream(x, hop=2, kind="feat"):
    """All windows of one batch of runs, every `hop` steps. Returns (N, n_win, ...) and end indices."""
    ref = ref_of(x)
    ends = np.arange(CLEAN_REAL[0], x.shape[1] + 1, hop)
    out = [(feats(x[:, e - W:e], ref) if kind == "feat" else raw_window(x[:, e - W:e], ref)) for e in ends]
    return np.stack(out, 1), ends
