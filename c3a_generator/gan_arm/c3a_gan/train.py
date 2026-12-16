"""Fit the conditional GAN on the training runs of one fold.

variant="plain":  conditional GAN trained on the real (gas, fan, loc, V, day) tuples only.
variant="disent": same networks, plus (1) half of each fake batch uses a counterfactual recording day
                  taken from a run of a DIFFERENT gas at the same heater V, and (2) an adversary that
                  tries to name the requested gas from the pre-release (drift-state) window of the
                  fake; the generator is pushed to make that window uninformative about the gas
                  (KL of the adversary's prediction to uniform).
"""
import time
import numpy as np
import torch
import torch.nn.functional as F
from .nets import Generator, Discriminator, BaselineGasAdversary, N_GAS

GASES = ["Ammonia_10000", "Benzene_200", "CO_4000", "Methane_1000", "Toluene_200"]
FANS = [0, 60, 100]
LOCS = ["L1", "L2", "L3", "L4", "L5", "L6"]
VS = [400, 450, 500, 550, 600]
LOG_ADC_MAX = float(np.log(4095.0))
DEFAULT_STEPS = 3000


def encode_meta(meta, day0, day1):
    days = (meta.date.values.astype("datetime64[m]").astype(np.int64) / 1440.0 - day0) / (day1 - day0)
    return dict(gas=np.array([GASES.index(g) for g in meta.gas]), fan=np.array([FANS.index(f) for f in meta.fan]),
                loc=np.array([LOCS.index(l) for l in meta["loc"]]), v=np.array([VS.index(v) for v in meta.v]),
                day=days.astype(np.float32))


class GanModel:
    def __init__(self, G, mu, sd, day0, day1, variant, seed, history):
        self.G, self.mu, self.sd, self.day0, self.day1 = G, mu, sd, day0, day1
        self.variant, self.seed, self.history = variant, seed, history

    @property
    def sat(self):
        s = np.full(10, np.inf, np.float32)
        s[:8] = (LOG_ADC_MAX - self.mu[:8]) / self.sd[:8]
        return torch.tensor(s)

    def save(self, path):
        torch.save(dict(G=self.G.state_dict(), mu=self.mu, sd=self.sd, day0=self.day0, day1=self.day1,
                        variant=self.variant, seed=self.seed, history=self.history,
                        routed=self.G.routed), path)

    @torch.no_grad()
    def sample(self, cond, seed, batch=512):
        """cond: dict of numpy arrays (gas, fan, loc, v indices; day in [0,1]). Returns (N,520,10) in
        data units: S1..S8 log counts (ADC-clipped), T, RH."""
        self.G.eval()
        g = torch.Generator().manual_seed(int(seed))
        torch.manual_seed(int(seed))
        n, out = len(cond["gas"]), []
        for i in range(0, n, batch):
            c = {k: torch.as_tensor(v[i:i + batch]) for k, v in cond.items()}
            z = torch.randn(len(c["gas"]), self.G.z_dim, generator=g)
            out.append(self.G(c, z, self.sat).permute(0, 2, 1).numpy())
        y = np.concatenate(out) * self.sd + self.mu
        y[:, :, :8] = np.minimum(y[:, :, :8], LOG_ADC_MAX)
        return y


def load_gan(path):
    d = torch.load(path, weights_only=False)
    G = Generator(routed=d.get("routed", False))
    G.load_state_dict(d["G"])
    return GanModel(G, d["mu"], d["sd"], d["day0"], d["day1"], d["variant"], d["seed"], d["history"])


def fit_gan(runs, variant="plain", seed=0, steps=None, batch=64, lam_adv=1.0, log=print, threads=None,
            inst_noise=0.1, d_scale_mult=1.0, lr_d=1e-4, lr_g=2e-4):
    assert variant in ("plain", "disent")
    steps = steps or DEFAULT_STEPS
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Y = np.concatenate([runs.x, runs.env[:, :, :2]], 2).astype(np.float32)        # (N, 520, 10)
    mu, sd = Y.mean((0, 1)), Y.std((0, 1)) + 1e-6
    Yn = torch.tensor(((Y - mu) / sd).transpose(0, 2, 1).copy())                 # (N, 10, 520)
    dmin = runs.meta.date.values.astype("datetime64[m]").astype(np.int64).min() / 1440.0
    dmax = runs.meta.date.values.astype("datetime64[m]").astype(np.int64).max() / 1440.0
    c_np = encode_meta(runs.meta, dmin, dmax)
    C = {k: torch.as_tensor(v) for k, v in c_np.items()}
    Yp = Yn.numpy().reshape(len(Yn), 10, 130, 4).mean(3)
    dstd = 3 * np.diff(Yp, axis=2).std((0, 2)) + 1e-6
    del Yp
    G, D = Generator(routed=(variant == "disent")), Discriminator(dscale=(d_scale_mult / dstd).astype(np.float32), split=(variant == "disent"))
    gm = GanModel(G, mu, sd, dmin, dmax, variant, seed, [])
    sat = gm.sat
    oG = torch.optim.Adam(G.parameters(), lr_g, betas=(0.0, 0.9))
    oD = torch.optim.Adam(D.parameters(), lr_d, betas=(0.0, 0.9))
    A = BaselineGasAdversary() if variant == "disent" else None
    oA = torch.optim.Adam(A.parameters(), 1e-3) if A else None
    N, t0 = len(Yn), time.time()

    def fake_cond(idx):
        c = {k: v[idx] for k, v in C.items()}
        if variant == "disent":                     # half the batch: counterfactual recording day
            h = len(idx) // 2
            cf = c_np["day"][idx[:h]].copy()
            for j in range(h):
                pool = POOLS[(int(c_np["gas"][idx[j]]), int(c_np["v"][idx[j]]))]
                if len(pool):
                    cf[j] = c_np["day"][pool[rng.integers(len(pool))]]
            c["day"] = c["day"].clone()
            c["day"][:h] = torch.as_tensor(cf)
        return c

    POOLS = {(g, v): np.flatnonzero((c_np["gas"] != g) & (c_np["v"] == v)) for g in range(N_GAS) for v in range(5)}
    for it in range(1, steps + 1):
        # --- discriminator
        idx = torch.as_tensor(rng.integers(N, size=batch))
        real, cr = Yn[idx], {k: v[idx] for k, v in C.items()}
        cf = fake_cond(idx.numpy())
        with torch.no_grad():
            fake = G(cf, torch.randn(batch, G.z_dim), sat)
        sig = inst_noise * max(0.0, 1 - it / (0.8 * steps)) + 0.01 * inst_noise   # annealed instance noise
        lD = (F.relu(1 - D(real + sig * torch.randn_like(real), cr)).mean()
              + F.relu(1 + D(fake + sig * torch.randn_like(fake), cf)).mean())
        oD.zero_grad(); lD.backward(); oD.step()
        # --- adversary (on fakes only: can it name the requested gas from the clean-air window?)
        if A is not None:
            lA = F.cross_entropy(A(fake), cf["gas"])
            oA.zero_grad(); lA.backward(); oA.step()
        # --- generator
        idx = torch.as_tensor(rng.integers(N, size=batch))
        cf = fake_cond(idx.numpy())
        fake = G(cf, torch.randn(batch, G.z_dim), sat)
        lG = -D(fake + sig * torch.randn_like(fake), cf).mean()
        lU = torch.tensor(0.0)
        if A is not None:
            p = F.log_softmax(A(fake), 1)
            lU = (p.exp() * p).sum(1).mean() + np.log(N_GAS)        # KL(p || uniform) >= 0
            lG = lG + lam_adv * lU
        oG.zero_grad(); lG.backward(); oG.step()
        if it % 250 == 0 or it == steps:
            h = dict(it=it, lD=float(lD.detach()), lG=float(lG.detach()), kl_uniform=float(lU.detach()),
                     adv_ce=float(lA.detach()) if A is not None else float("nan"), sec=round(time.time() - t0))
            gm.history.append(h)
            log(f"    gan[{variant} s{seed}] {h}")
    G.eval()
    return gm
