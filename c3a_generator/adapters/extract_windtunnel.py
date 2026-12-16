"""Stream a subset of the UCI 251 wind tunnel zip (107 GB unpacked) into one compact .npz.

Keeps one sensor board (8 MOX), T, RH, fan speed and gas-flow signal, resampled to 10 Hz
(2600 steps per 260 s run). Never unpacks the whole archive.

usage: python extract_windtunnel.py wt.zip out.npz --board 5 --voltage 500 --gases CO_4000 Ammonia_10000 ...
"""
import argparse, re, zipfile, io
from multiprocessing import Pool
import numpy as np

HZ, DUR_S = 10, 260
N = HZ * DUR_S
PAT = re.compile(r"WTD_upload/(?P<gas>[^/]+)/(?P<loc>L\d)/(?P<ts>\d{12})_board_setPoint_(?P<v>\d+)V_"
                 r"fan_setPoint_(?P<fan>\d+)_mfc_setPoint_[^_]+_(?P<ppm>\d+)ppm_p(?P<pos>\d+)")


def load_one(args):
    zpath, name, board = args
    with zipfile.ZipFile(zpath) as z:
        raw = z.read(name)
    raw = bytes(c for c in raw if c < 128)          # a few files carry stray unicode marks
    try:
        a = np.loadtxt(io.BytesIO(raw), dtype=np.float64)
    except ValueError:
        return None
    if a.ndim != 2 or a.shape[1] != 92:
        return None
    t = a[:, 0] / 1000.0
    s0 = 11 + 9 * (board - 1) + 1
    cols = np.c_[a[:, s0:s0 + 8], a[:, 9], a[:, 10], a[:, 2], a[:, 3:9].sum(1)]
    b = np.clip((t * HZ).astype(int), 0, N - 1)
    out = np.full((N, cols.shape[1]), np.nan)
    cnt = np.bincount(b, minlength=N)
    for j in range(cols.shape[1]):
        out[:, j] = np.bincount(b, weights=cols[:, j], minlength=N) / np.maximum(cnt, 1)
    out[cnt == 0] = np.nan
    # fill gaps by carrying neighbours
    for j in range(out.shape[1]):
        v = out[:, j]; ok = ~np.isnan(v)
        if ok.sum() < N * 0.9:
            return None
        out[:, j] = np.interp(np.arange(N), np.flatnonzero(ok), v[ok])
    return out.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip"); ap.add_argument("out")
    ap.add_argument("--board", type=int, default=5)
    ap.add_argument("--voltage", type=int, nargs="+", default=[500])
    ap.add_argument("--gases", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    with zipfile.ZipFile(a.zip) as z:
        names = z.namelist()
    sel, meta = [], []
    for n in names:
        m = PAT.match(n)
        if m and m["gas"] in a.gases and int(m["v"]) in a.voltage:
            sel.append(n); meta.append(m.groupdict())
    print(len(sel), "files")
    with Pool(a.workers) as p:
        res = p.map(load_one, [(a.zip, n, a.board) for n in sel], chunksize=4)
    keep = [i for i, r in enumerate(res) if r is not None]
    X = np.stack([res[i] for i in keep])
    M = {k: np.array([meta[i][k] for i in keep]) for k in meta[0]}
    np.savez_compressed(a.out, X=X, channels=np.array([f"S{i}" for i in range(1, 9)] + ["T", "RH", "fan", "flow"]),
                        hz=HZ, board=a.board, **M)
    print("kept", len(keep), X.shape)


if __name__ == "__main__":
    main()
