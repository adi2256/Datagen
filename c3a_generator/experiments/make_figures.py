"""Figures + a small sample of generated runs. usage: python experiments/make_figures.py wt5.npz OUTDIR"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from c3a import load, fit, Condition, generate, check_run
from c3a.data import HZ, SENSORS, BASE

npz, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
runs = load(npz); m = fit(runs); meta = runs.meta
t = np.arange(runs.x.shape[1]) / HZ
cols = plt.cm.tab10(np.arange(8))
GAS_COL = dict(zip(sorted(meta.gas.unique()), plt.cm.Set1(np.arange(5))))

# 1) the confound: clean-air baseline of one sensor vs recording date, coloured by gas
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
b = np.median(runs.x[:, BASE], 1)
sel = (meta.v == 500).values
for g in sorted(meta.gas.unique()):
    k = sel & (meta.gas == g).values
    ax[0].scatter(meta.date[k], b[k, 3], s=4, color=GAS_COL[g], label=g.split("_")[0])
    ax[1].scatter(meta.date[k], runs.env[k][:, BASE, 1].mean(1), s=4, color=GAS_COL[g])
ax[0].set_ylabel("S4 clean-air baseline, log counts (500 V)"); ax[0].legend(markerscale=4)
ax[1].set_ylabel("room RH before release (%)")
ax[0].set_title("Each gas was recorded in its own weeks: baseline (drift) gives the gas away")
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(os.path.join(out, "fig1_confound.png"), dpi=120)

# 2) real vs synthetic for the same condition, one per gas
fig, ax = plt.subplots(2, 5, figsize=(18, 6), sharex=True)
for j, g in enumerate(sorted(meta.gas.unique())):
    i = np.flatnonzero(((meta.gas == g) & (meta.v == 500) & (meta.fan == 60) & (meta["loc"] == "L2")).values)[0]
    r = meta.iloc[i]
    other = [s for s in meta.session.unique() if not s.startswith(g.split("_")[0])][j]
    x, e, tg = generate(m, Condition(gas=g, fan=60, loc="L2", v=500, drift_session=other), 7)
    for s in range(8):
        ax[0, j].plot(t, runs.x[i, :, s], color=cols[s], lw=.8)
        ax[1, j].plot(t, x[:, s], color=cols[s], lw=.8)
    ax[0, j].set_title(f"real {g.split('_')[0]} ({r.session}, {r.date:%d %b})", fontsize=9)
    ax[1, j].set_title(f"C3A {g.split('_')[0]}, drift from {other} ({tg['donor_date'][:10]})", fontsize=9)
ax[0, 0].set_ylabel("log counts"); ax[1, 0].set_ylabel("log counts")
for a in ax[1]: a.set_xlabel("s")
fig.suptitle("Same gas, fan 60, L2, 500 V: real run (top) vs counterfactual with another gas's drift state (bottom)")
fig.tight_layout(); fig.savefig(os.path.join(out, "fig2_real_vs_counterfactual.png"), dpi=110)

# 3) counterfactual grid: one condition changed at a time
base = Condition(gas="Toluene_200", fan=60, loc="L2", v=500, drift_session="Toluene/L2")
variants = [("base", base),
            ("drift = Methane/L3 (Feb)", Condition(**{**base.__dict__, "drift_session": "Methane/L3"})),
            ("drift = CO/L5 (Jun)", Condition(**{**base.__dict__, "drift_session": "CO/L5"})),
            ("fan 0 (no ventilation)", Condition(**{**base.__dict__, "fan": 0})),
            ("fan 100", Condition(**{**base.__dict__, "fan": 100})),
            ("loc L6 (far)", Condition(**{**base.__dict__, "loc": "L6"})),
            ("gas = Ammonia", Condition(**{**base.__dict__, "gas": "Ammonia_10000"})),
            ("fault: stuck sensor", Condition(**{**base.__dict__, "fault": "stuck", "fault_sensor": 4}))]
fig, ax = plt.subplots(2, 4, figsize=(17, 6.5), sharex=True, sharey=True)
for a, (lab, c) in zip(ax.flat, variants):
    x, e, tg = generate(m, c, 11)
    ok = check_run(m, x, e, c.v, c.gas, tg["fault_sensor"], c.fault)
    for s in range(8):
        a.plot(t, x[:, s], color=cols[s], lw=.8, label=SENSORS[s])
    a.set_title(f"{lab}\nchecks: {'pass' if ok['ok'] else ';'.join(ok['issues'])}"
                + (f" (expected: {';'.join(ok['expected'])})" if ok['expected'] else ""), fontsize=9)
ax[0, 0].legend(ncol=2, fontsize=7)
fig.suptitle("Counterfactuals from one seed: Toluene, fan 60, L2, 500 V, own drift state; one condition changed per panel")
fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_counterfactual_grid.png"), dpi=110)

# 4) sample export: 200 generated runs (long format, raw counts) + tags
rng = np.random.default_rng(3); recs, tags = [], []
sessions = sorted(meta.session.unique())
for n in range(200):
    g = sorted(meta.gas.unique())[n % 5]
    c = Condition(gas=g, fan=int(rng.choice([0, 60, 100])), loc=f"L{rng.integers(1, 7)}",
                  v=int(rng.choice([400, 450, 500, 550, 600])), drift_session=sessions[rng.integers(len(sessions))])
    x, e, tg = generate(m, c, 1000 + n)
    ok = check_run(m, x, e, c.v, c.gas)
    df = pd.DataFrame(np.round(np.exp(x), 1), columns=SENSORS)
    df["T"], df["RH"], df["fan_actual"], df["gas_flow"] = e[:, 0].round(2), e[:, 1].round(2), e[:, 2].round(0), e[:, 3].round(1)
    df.insert(0, "time_s", t); df.insert(0, "run_id", n)
    recs.append(df)
    tg.update(run_id=n, checks_ok=ok["ok"], issues=";".join(ok["issues"])); tg.pop("fault_steps")
    tags.append(tg)
pd.concat(recs).to_csv(os.path.join(out, "sample_generated_runs.csv.gz"), index=False)
pd.DataFrame(tags).to_csv(os.path.join(out, "sample_generated_tags.csv"), index=False)
print("done", pd.DataFrame(tags).checks_ok.mean())
