import sys, numpy as np
from c3a_home import load_windows, fit_model, check_sequence
W, meta = load_windows(sys.argv[1], sys.argv[2])
print(W.shape, meta.event.value_counts().to_dict())
m = fit_model(W, meta)
m.save("c3a_model.json")
print("beta", np.round(m.beta, 4)); print("phi", np.round(m.phi, 3))
print("drift/day", np.round(m.drift_per_day, 4)); print("sens slope", np.round(m.sens_logslope_per_day, 4))
for c, v in m.classes.items(): print(c, v["n"], np.round(v["A_mean"], 3), np.exp(v["log_tau_r"][0]), np.exp(v["log_tau_d"][0]), v["cos_q01"])
# real data must pass its own checks
fails = []
for w, (_, r) in zip(W, meta.iterrows()):
    t = dict(event=r.event, duration_h=min(r.dt_h, 1.0), intensity=1, health="healthy", sensor=None)
    res = check_sequence(m, w, t)
    if not res["ok"]: fails.append((r.id, r.event, res["issues"]))
print("real windows failing checks:", len(fails), "/", len(W)); [print(f) for f in fails]
