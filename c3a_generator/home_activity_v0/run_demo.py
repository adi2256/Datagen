"""Fit C3A on the UCI home-activity gas data, generate, check, and evaluate.

usage: python run_demo.py HT_Sensor_dataset.dat HT_Sensor_metadata.dat OUTDIR
"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, cross_val_predict, StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score
from c3a_home import load_windows, fit_model, Condition, generate, check_sequence, counterfactuals, SENSORS
from c3a_home.data import T_AXIS_H
from c3a_home.generate import to_frame, HEALTH_STATES

dat, metaf, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
W, meta = load_windows(dat, metaf)
model = fit_model(W, meta)
model.save(os.path.join(out, "c3a_model.json"))
rng = np.random.default_rng(0)
lines = []
log = lambda s="": (print(s), lines.append(s))

def feats(seq, dur):
    pre, on = T_AXIS_H < 0, (T_AXIS_H > 0) & (T_AXIS_H <= dur)
    post = T_AXIS_H > 0
    x = seq[:, :8]
    d = np.median(x[on], 0) - np.median(x[pre], 0)
    mn = x[post].min(0) - np.median(x[pre], 0)
    rough = np.abs(np.diff(x, axis=0)).mean(0)
    return np.r_[d, mn, rough, seq[:, 8:].mean(0)]

# --- 1. checks on real data (calibration reference)
real_tags = [dict(event=r.event, duration_h=min(r.dt_h, 1.0), intensity=1, health="healthy", sensor=None)
             for _, r in meta.iterrows()]
real_ok = np.mean([check_sequence(model, w, t)["ok"] for w, t in zip(W, real_tags)])
log(f"Real windows: {len(W)} ({meta.event.value_counts().to_dict()}); pass all checks: {real_ok:.0%}")

# --- 2. condition grid: pass rates
grid = []
seed = 1000
for ev in ["background", "banana", "wine"]:
    for T, H in [(None, None), (25.0, 50.0), (29.5, 65.0)]:
        for hs in HEALTH_STATES:
            for _ in range(20):
                c = Condition(event=ev, temperature_c=T, humidity_pct=H, health=hs, severity=1.0)
                s, t = generate(model, c, seed); seed += 1
                r = check_sequence(model, s, t)
                grid.append(dict(event=ev, env=f"T={T},H={H}", health=hs, ok=r["ok"],
                                 expected=len(r["expected"]) > 0, issues=";".join(r["issues"])))
g = pd.DataFrame(grid)
log("\nSynthetic pass rate (no unexpected violations), 20 sequences per cell:")
pt = g.pivot_table(index=["event"], columns="health", values="ok", aggfunc="mean")
log(pt.round(2).to_string())
log("\nFault caught as 'expected' violation on the tagged sensor:")
log(g.groupby("health").expected.mean().round(2).to_string())
top = g.loc[~g.ok, "issues"].str.split(";").explode().str.split(":").str[0].value_counts()
log("\nMost common unexpected issues: " + top.head(5).to_dict().__repr__())

# --- 3. fidelity: can a classifier tell real from matched synthetic? (AUC 0.5 = indistinguishable)
Xr = np.array([feats(w, min(r.dt_h, 1.0)) for w, (_, r) in zip(W, meta.iterrows())])
Xs, ys_ev = [], []
for k in range(3):
    for w, (_, r) in zip(W, meta.iterrows()):
        c = Condition(event=r.event, duration_h=r.dt_h, temperature_c=w[:, 8].mean(), humidity_pct=w[:, 9].mean())
        s, t = generate(model, c, 50000 + k * 1000 + int(r.id))
        Xs.append(feats(s, t["duration_h"])); ys_ev.append(r.event)
Xs = np.array(Xs)
Xd = np.r_[Xr, Xs]; yd = np.r_[np.ones(len(Xr)), np.zeros(len(Xs))]
cv = StratifiedKFold(5, shuffle=True, random_state=0)
p = cross_val_predict(RandomForestClassifier(300, random_state=0, class_weight="balanced"), Xd, yd, cv=cv, method="predict_proba")[:, 1]
log(f"\nReal-vs-synthetic discriminator AUC: {roc_auc_score(yd, p):.2f} (0.5 = indistinguishable, 1.0 = trivially separable)")

# --- 4. utility: train on synthetic, test on real (TSTR) vs train-real/test-real (TRTR, 5-fold CV)
yr = meta.event.values
Xs_tr, ys_tr = [], []
for i in range(900):
    ev = ["background", "banana", "wine"][i % 3]
    w = W[rng.integers(len(W))]
    c = Condition(event=ev, temperature_c=w[:, 8].mean(), humidity_pct=w[:, 9].mean())
    s, t = generate(model, c, 90000 + i)
    Xs_tr.append(feats(s, t["duration_h"])); ys_tr.append(ev)
clf = RandomForestClassifier(300, random_state=0).fit(np.array(Xs_tr), ys_tr)
tstr = f1_score(yr, clf.predict(Xr), average="macro")
trtr = f1_score(yr, cross_val_predict(RandomForestClassifier(300, random_state=0), Xr, yr, cv=cv), average="macro")
log(f"Event classification macro-F1 on real windows: TRTR (real, 5-fold) {trtr:.2f} | TSTR (synthetic only) {tstr:.2f}")

# --- 5. figures
cols = plt.cm.tab10(np.arange(8))
fig, ax = plt.subplots(3, 2, figsize=(11, 9), sharex=True)
for i, ev in enumerate(["background", "banana", "wine"]):
    w = W[np.where(meta.event == ev)[0][0]]
    s, _ = generate(model, Condition(event=ev, duration_h=meta.loc[meta.event == ev, "dt_h"].iloc[0]), 7)
    for j, (arr, name) in enumerate([(w, "real"), (s, "C3A synthetic")]):
        for k in range(8):
            ax[i, j].plot(T_AXIS_H, arr[:, k] - arr[T_AXIS_H < 0, k].mean(), color=cols[k], lw=1, label=SENSORS[k])
        ax[i, j].axvline(0, color="k", lw=.5); ax[i, j].set_title(f"{ev}: {name}")
        ax[i, j].set_ylabel("Δ log R")
ax[0, 1].legend(ncol=4, fontsize=7); ax[2, 0].set_xlabel("hours from onset"); ax[2, 1].set_xlabel("hours from onset")
fig.tight_layout(); fig.savefig(os.path.join(out, "real_vs_synthetic.png"), dpi=120)

cf = counterfactuals(model, Condition(event="wine", duration_h=0.6), seed=42,
                     temperature_c=[29.5], humidity_pct=[68.0], health=["drift", "stuck", "spikes"],
                     event=["banana", "background"])
fig, ax = plt.subplots(2, 4, figsize=(15, 6), sharex=True, sharey=True)
for a, (lab, s, t) in zip(ax.flat, cf):
    for k in range(8):
        a.plot(T_AXIS_H, s[:, k], color=cols[k], lw=1)
    a.set_title(lab + ("" if t["sensor"] is None else f" (R{t['sensor']+1})"), fontsize=10)
for a in ax[:, 0]: a.set_ylabel("log R (kΩ)")
fig.suptitle("Counterfactuals: same seed, one condition changed at a time (base: wine, 0.6 h, reference env, healthy)")
fig.tight_layout(); fig.savefig(os.path.join(out, "counterfactuals.png"), dpi=120)

# --- 6. sample dataset export
rows = []
seed = 200000
for ev in ["background", "banana", "wine"]:
    for hs in HEALTH_STATES:
        for env in [(None, None), (25.0, 50.0), (29.5, 65.0)]:
            for rep in range(4):
                c = Condition(event=ev, health=hs, temperature_c=env[0], humidity_pct=env[1])
                s, t = generate(model, c, seed)
                r = check_sequence(model, s, t)
                df = to_frame(s)
                df.insert(0, "seq_id", seed)
                rows.append(df)
                t.update(checks_ok=r["ok"], issues=";".join(r["issues"]), expected=";".join(r["expected"]))
                t["fault_steps"] = len(t["fault_steps"])
                lines_tags.append(t) if "lines_tags" in globals() else globals().__setitem__("lines_tags", [t])
                seed += 1
pd.concat(rows).round(5).to_csv(os.path.join(out, "sample_synthetic.csv.gz"), index=False)
pd.DataFrame(lines_tags).to_csv(os.path.join(out, "sample_synthetic_tags.csv"), index=False)
g.to_csv(os.path.join(out, "check_grid.csv"), index=False)
open(os.path.join(out, "results.txt"), "w").write("\n".join(lines) + "\n")
