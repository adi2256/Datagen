"""Conditional 1D-conv GAN for 2 Hz wind-tunnel runs (520 steps x 10 channels: S1..S8 log counts, T, RH).

Condition = gas (event), fan + location (environment), heater voltage (operating state),
recording day (drift state / sensor age, as Fourier features of the date).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

SN = nn.utils.spectral_norm
N_GAS, N_FAN, N_LOC, N_V = 5, 3, 6, 5
N_FREQ = 7                      # day features: d plus sin/cos at 1, 2, 4, ... 64 cycles per data range
DAY_DIM = 1 + 2 * N_FREQ
T_LEN, C_OUT = 520, 10


def day_features(d):
    """d: (B,) day in [0, 1] over the training date range -> (B, DAY_DIM)."""
    f = 2 * math.pi * torch.pow(2.0, torch.arange(N_FREQ, dtype=d.dtype, device=d.device))
    a = d[:, None] * f[None]
    return torch.cat([d[:, None], torch.sin(a), torch.cos(a)], 1)


class CondEmbed(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.gas, self.fan = nn.Embedding(N_GAS, dim), nn.Embedding(N_FAN, dim // 2)
        self.loc, self.v = nn.Embedding(N_LOC, dim // 2), nn.Embedding(N_V, dim // 2)
        self.day = nn.Sequential(nn.Linear(DAY_DIM, 32), nn.LeakyReLU(0.2), nn.Linear(32, dim))
        self.out_dim = dim + 3 * (dim // 2) + dim

    def forward(self, c):
        return torch.cat([self.gas(c["gas"]), self.fan(c["fan"]), self.loc(c["loc"]), self.v(c["v"]),
                          self.day(day_features(c["day"]))], 1)


class Up(nn.Module):
    def __init__(self, cin, cout, size):
        super().__init__()
        self.size = size
        self.c1, self.c2 = nn.Conv1d(cin, cout, 5, padding=2), nn.Conv1d(cout, cout, 5, padding=2)
        self.n1, self.n2 = nn.GroupNorm(8, cout), nn.GroupNorm(8, cout)

    def forward(self, h):
        h = F.interpolate(h, size=self.size, mode="linear", align_corners=False)
        h = F.leaky_relu(self.n1(self.c1(h)), 0.2)
        return F.leaky_relu(self.n2(self.c2(h)), 0.2)


class Generator(nn.Module):
    """Generates at 0.5 Hz (65 -> 130 steps) and interpolates linearly to 2 Hz (520 steps).
    Real 2 Hz runs are very smooth (median step ~0 log counts), and a full-resolution noise path
    produced step jumps far above any real run.

    routed=False (plain): one network sees every condition.
    routed=True (disent): a drift path sees only (day, heater V, noise) and makes the clean-air
    baseline, T and RH; a response path sees (gas, fan, location, heater V, noise) and adds the gas
    response, gated to zero before the release starts. The gas label therefore cannot reach the
    clean-air part of the run, which is where the recording-date shortcut lives."""

    def __init__(self, z_dim=48, ch=96, routed=False, rel_on=40):
        super().__init__()
        self.z_dim, self.ch, self.routed = z_dim, ch, routed
        self.emb = CondEmbed()
        e = self.emb.out_dim
        if not routed:
            self.fc = nn.Linear(e + z_dim, ch * 65)
            self.ups = nn.Sequential(Up(ch, ch, 130), Up(ch, 64, 130))
            self.out = nn.Sequential(nn.Conv1d(64, 48, 3, padding=1), nn.LeakyReLU(0.2), nn.Conv1d(48, C_OUT, 1))
        else:
            self.zb = z_dim // 3
            self.fc_b = nn.Linear(4 + 8 + self.zb, 64 * 65)          # v emb (4) + day emb (8)
            self.ups_b = nn.Sequential(Up(64, 64, 130), Up(64, 48, 130))
            self.out_b = nn.Conv1d(48, C_OUT, 1)
            self.fc_r = nn.Linear(8 + 2 + 2 + 2 + 4 + z_dim - self.zb, ch * 65)   # gas, fan, loc, v, dummy
            self.ups_r = nn.Sequential(Up(ch, ch, 130), Up(ch, 64, 130))
            self.out_r = nn.Sequential(nn.Conv1d(64, 48, 3, padding=1), nn.LeakyReLU(0.2), nn.Conv1d(48, 8, 1))
            gate = torch.clamp((torch.arange(130, dtype=torch.float32) - rel_on / 4) / 2.0, 0, 1)
            self.register_buffer("gate", gate[None, None])

    def forward(self, c, z, sat=None):
        if not self.routed:
            h = self.fc(torch.cat([self.emb(c), z], 1)).view(len(z), self.ch, 65)
            y = self.out(self.ups(h))
        else:
            E = self.emb
            day = E.day(day_features(c["day"]))
            hb = self.fc_b(torch.cat([E.v(c["v"]), day, z[:, :self.zb]], 1)).view(len(z), 64, 65)
            yb = self.out_b(self.ups_b(hb))
            rc = torch.cat([E.gas(c["gas"]), E.fan(c["fan"])[:, :2], E.loc(c["loc"])[:, :2], E.v(c["v"])[:, :2],
                            E.fan(c["fan"]) * 0, z[:, self.zb:]], 1)
            hr = self.fc_r(rc).view(len(z), self.ch, 65)
            yr = self.out_r(self.ups_r(hr)) * self.gate
            y = torch.cat([yb[:, :8] + yr, yb[:, 8:]], 1)
        y = F.interpolate(y, size=T_LEN, mode="linear", align_corners=True)   # (B, 10, 520)
        if sat is not None:                            # 12-bit ADC ceiling, per channel in normalised units
            y = torch.minimum(y, sat[None, :, None])
        return y


class _Trunk(nn.Module):
    def __init__(self, ch, inp):
        super().__init__()
        self.convs = nn.ModuleList([SN(nn.Conv1d(inp, ch, 5, 1, 2)), SN(nn.Conv1d(ch, 2 * ch, 5, 2, 2)),
                                    SN(nn.Conv1d(2 * ch, 2 * ch, 5, 2, 2)), SN(nn.Conv1d(2 * ch, 2 * ch, 5, 2, 2))])
        self.out_dim = 2 * (2 * ch + 1)

    def forward(self, h):
        for cv in self.convs:
            h = F.leaky_relu(cv(h), 0.2)
        sd = h.std(0, keepdim=True).mean(1, keepdim=True).expand(len(h), 1, h.shape[2])  # minibatch std
        h = torch.cat([h, sd], 1)
        return torch.cat([h.mean(2), h.amax(2)], 1)


class Discriminator(nn.Module):
    """Hinge loss, spectral norm, projection conditioning with one term per factor (additive),
    so counterfactual condition combinations are judged factor by factor.

    split=False (plain): every factor is projected on features of the whole run.
    split=True (disent): a second trunk sees the run with its pre-release clean-air level removed;
    gas, fan and location are judged only there, day (drift state) and heater V only on the whole run.
    Otherwise the critic's gas term learns 'gas g has session-g baselines' from the real data and
    re-imposes the date confound."""

    def __init__(self, ch=64, dscale=None, split=False, win=40):
        super().__init__()
        # first differences are rescaled per channel so the critic can see step-level roughness
        self.register_buffer("dscale", torch.ones(C_OUT) if dscale is None else torch.as_tensor(dscale))
        self.split, self.win = split, win
        self.full = _Trunk(ch, 2 * C_OUT)
        self.resp = _Trunk(ch, 2 * 8) if split else None
        d = self.full.out_dim
        self.lin = SN(nn.Linear(d, 1))
        self.feat = SN(nn.Linear(d, 64))
        if split:
            self.lin_r, self.feat_r = SN(nn.Linear(self.resp.out_dim, 1)), SN(nn.Linear(self.resp.out_dim, 64))
        self.e_gas, self.e_fan = SN(nn.Embedding(N_GAS, 64)), SN(nn.Embedding(N_FAN, 64))
        self.e_loc, self.e_v = SN(nn.Embedding(N_LOC, 64)), SN(nn.Embedding(N_V, 64))
        self.e_v2 = SN(nn.Embedding(N_V, 64))
        self.e_day = SN(nn.Linear(DAY_DIM, 64))

    def _with_diff(self, y):
        dy = torch.cat([y[:, :, :1] * 0, y[:, :, 1:] - y[:, :, :-1]], 2)
        return torch.cat([y, (dy * self.dscale[None, :y.shape[1], None]).clamp(-5, 5)], 1)

    def forward(self, y, c):
        y = F.avg_pool1d(y, 4)                           # critic works at 0.5 Hz (130 steps)
        h = self.full(self._with_diff(y))
        f = self.feat(h)
        day = self.e_day(day_features(c["day"]))
        resp_terms = self.e_gas(c["gas"]) + self.e_fan(c["fan"]) + self.e_loc(c["loc"])
        if not self.split:
            return self.lin(h).squeeze(1) + (f * (resp_terms + self.e_v(c["v"]) + day)).sum(1)
        win = max(1, self.win // 4)
        r = y[:, :8] - y[:, :8, :win].mean(2, keepdim=True)
        hr = self.resp(self._with_diff(r))
        fr = self.feat_r(hr)
        return (self.lin(h).squeeze(1) + (f * (self.e_v(c["v"]) + day)).sum(1)
                + self.lin_r(hr).squeeze(1) + (fr * (resp_terms + self.e_v2(c["v"]))).sum(1))


class BaselineGasAdversary(nn.Module):
    """Reads only the pre-release window (clean air, before the gas arrives) and tries to name the
    requested gas. If it can, the drift-state part of the run still carries the gas label, which is
    exactly the recording-date shortcut; the generator is penalised for that."""

    def __init__(self, win=40):
        super().__init__()
        self.win = win
        self.net = nn.Sequential(nn.Conv1d(C_OUT, 32, 5, 2, 2), nn.LeakyReLU(0.2),
                                 nn.Conv1d(32, 64, 5, 2, 2), nn.LeakyReLU(0.2),
                                 nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, N_GAS))

    def forward(self, y):
        return self.net(y[:, :, :self.win])
