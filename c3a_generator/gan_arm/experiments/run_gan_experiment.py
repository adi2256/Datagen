"""Multi-seed comparison: real / conventional / C3A counterfactual / conditional GAN arms.

Same splits, classifier and features as experiments/run_experiment.py (leave-one-location-out and the
30 May-13 Jun 2011 time block), but with several seeds and two cGAN arms. Every synthetic run goes
through the C3A plausibility checks (C3A model fitted on the training fold) and failures are dropped.

usage:
  python gan_arm/experiments/run_gan_experiment.py wt5.npz OUTDIR [--seeds 0 1 2]
      [--splits lolo-L1 timeblock misleading-1] [--arms real conv c3a gan_plain gan_disent]
      [--gan-module-path DIR] [--gan-cache DIR] [--gan-steps N] [--retrain] [--k 2]
Split names (c3a/splits.py): lolo-L1..L6, timeblock, misleading-1..4.
"""
import sys, os, argparse, time, collections
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
GAN_ARM = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score
from c3a import load, fit, counterfactual_batch, check_report
from c3a.features import features
from c3a.conventional import conventional_batch
from date_leak_probe import baseline_gas_leak_f1

ARM_NAMES = {"real": "real only", "conv": "real + conventional aug",
             "c3a": "real + C3A counterfactual (drift only)",
             "gan_plain": "real + cGAN (plain)", "gan_disent": "real + cGAN (routed + date adversary)"}
TB_NAME = "timeblock"
SPLIT_ORDER = [f"lolo-L{i}" for i in range(1, 7)] + ["timeblock"] + [f"misleading-{i}" for i in range(1, 5)]


def make_splits(meta):
    """The shared evaluation splits (c3a/splits.py): lolo-L1..L6, timeblock, misleading-1..4."""
    from c3a.splits import get_splits
    yield from get_splits(meta)


def clf(seed, n_jobs):
    return RandomForestClassifier(300, n_jobs=n_jobs, random_state=seed, min_samples_leaf=2)


def append_csv(row_or_rows, path):
    df = pd.DataFrame(row_or_rows if isinstance(row_or_rows, list) else [row_or_rows])
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def summarize(out):
    raw = pd.read_csv(os.path.join(out, "results_raw.csv"))
    raw["f1"] = 100 * raw.macro_f1
    # per-seed LOLO mean, then mean/std over seeds
    lo = raw[raw.split.str.startswith("lolo")]
    g = raw.groupby(["arm", "split"]).f1.agg(["mean", "std", "count"])
    order = [a for a in ARM_NAMES.values() if a in set(raw.arm)]
    splits = [s for s in SPLIT_ORDER if s in set(raw.split)]
    lines = ["| arm | " + " | ".join(splits) + " | LOLO mean | seeds |", "|" + "---|" * (len(splits) + 3)]
    for a in order:
        cells = []
        for s in splits:
            if (a, s) in g.index:
                r = g.loc[(a, s)]
                cells.append(f"{r['mean']:.1f} ± {0 if np.isnan(r['std']) else r['std']:.1f}")
            else:
                cells.append("-")
        la = lo[lo.arm == a]
        full = la.groupby("seed").split.nunique()
        full_seeds = full[full == lo.split.nunique()].index
        if len(full_seeds):
            per_seed = la[la.seed.isin(full_seeds)].groupby("seed").f1.mean()
            cells.append(f"{per_seed.mean():.1f} ± {0 if len(per_seed) < 2 else per_seed.std():.1f}")
        else:
            cells.append("-")
        cells.append(str(raw[raw.arm == a].seed.nunique()))
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    txt = "Macro-F1 (%) mean ± std over seeds. LOLO mean = mean over the six leave-location-out splits, per seed.\n\n"
    txt += "\n".join(lines) + "\n"
    pc_path = os.path.join(out, "per_class_time_block.csv")
    if os.path.exists(pc_path):
        pc = pd.read_csv(pc_path)
        t = (100 * pc.drop(columns="seed").groupby("arm").mean()).round(1)
        t = t.reindex([a for a in order if a in t.index])
        txt += "\nPer-class F1 (%) on the time-block split, mean over seeds:\n\n" + t.to_markdown() + "\n"
    pl_path = os.path.join(out, "plausibility.csv")
    if os.path.exists(pl_path):
        pl = pd.read_csv(pl_path)
        t = pl.groupby("arm")[["pass_rate", "baseline_gas_leak_f1"]].mean()
        t["pass_rate"] *= 100; t["baseline_gas_leak_f1"] *= 100
        txt += ("\nSynthetic runs: plausibility pass rate (%) and baseline-only gas F1 (%) of kept runs "
                "(lower = date shortcut broken; real training runs listed as 'real only'), mean over splits/seeds:\n\n"
                + t.round(1).to_markdown() + "\n")
    with open(os.path.join(out, "results_table.md"), "w") as f:
        f.write(txt)
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz"); ap.add_argument("out")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--splits", nargs="+", default=None)
    ap.add_argument("--arms", nargs="+", default=list(ARM_NAMES))
    ap.add_argument("--gan-module-path", default=GAN_ARM)
    ap.add_argument("--gan-cache", default="gan_cache")
    ap.add_argument("--gan-steps", type=int, default=None)
    ap.add_argument("--gan-threads", type=int, default=None)
    ap.add_argument("--cache-only", action="store_true", help="only score GAN arms already in the cache")
    ap.add_argument("--which", default="full", choices=["full", "response"], help="classifier feature set")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--no-leak-probe", action="store_true")
    a = ap.parse_args()
    sfx = "" if a.which == "full" else f" [{a.which} features]"
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.gan_cache, exist_ok=True)
    raw_p, pl_p, pc_p = (os.path.join(a.out, f) for f in ["results_raw.csv", "plausibility.csv", "per_class_time_block.csv"])
    runs = load(a.npz)
    t0 = time.time()
    log = lambda *s: print(f"[{time.time() - t0:7.0f}s]", *s, flush=True)
    for name, tr, te in make_splits(runs.meta):
        if a.splits and name not in a.splits:
            continue
        ts = time.time()
        rtr, rte = runs.subset(np.flatnonzero(tr)), runs.subset(np.flatnonzero(te))
        Ftr = features(rtr.x, rtr.env, rtr.meta.v.values, a.which)
        Fte = features(rte.x, rte.env, rte.meta.v.values, a.which)
        ytr, yte = rtr.meta.gas.values, rte.meta.gas.values
        labels = sorted(set(yte))
        m = fit(rtr)                                   # C3A model: generator arm + plausibility checks
        real_tags = [dict(gas=r.gas, fan=int(r.fan), loc=r.loc, v=int(r.v), drift_session=r.session)
                     for r in rtr.meta.itertuples(index=False)]
        log(f"{name}: train {len(rtr)} test {len(rte)}, C3A model fitted")
        for seed in a.seeds:
            for arm in a.arms:
                ta = time.time()
                synth = None
                if arm == "real":
                    synth = None
                elif arm == "conv":
                    X, E = conventional_batch(rtr.x, rtr.env, a.k, seed=seed + 1)
                    T = [t for t in real_tags for _ in range(a.k)]
                    synth = (X, E, T)
                elif arm == "c3a":
                    synth = counterfactual_batch(m, np.arange(len(rtr)), a.k, seed=seed + 2, swap=("drift",))
                elif arm.startswith("gan_"):
                    variant = arm.split("_", 1)[1]
                    if a.gan_module_path not in sys.path:
                        sys.path.insert(0, a.gan_module_path)
                    import c3a_gan
                    cp = os.path.join(a.gan_cache, f"{name}_{variant}_s{seed}.pt")
                    if a.cache_only and not os.path.exists(cp):
                        log(f"  skip {cp} (not cached)"); continue
                    if os.path.exists(cp) and not a.retrain:
                        gm = c3a_gan.load_gan(cp); log(f"  loaded {cp}")
                    else:
                        gm = c3a_gan.fit_gan(rtr, variant=variant, seed=seed, steps=a.gan_steps, log=log,
                                             threads=a.gan_threads)
                        gm.save(cp)
                    synth = c3a_gan.counterfactual_gan_batch(gm, rtr, a.k, seed=seed)
                else:
                    raise ValueError(arm)
                n_kept = 0
                if synth is None:
                    F, y = Ftr, ytr
                    if not a.no_leak_probe:
                        leak = baseline_gas_leak_f1(rtr.x, rtr.env, rtr.meta.v.values, ytr, seed, a.n_jobs)
                        append_csv(dict(split=name, arm=ARM_NAMES[arm] + sfx, seed=seed, generated=0, pass_rate=np.nan,
                                        top_failures="", baseline_gas_leak_f1=leak), pl_p)
                else:
                    X, E, T = synth
                    rep = check_report(m, X, E, T)
                    keep = rep.ok.values; n_kept = int(keep.sum())
                    cnt = collections.Counter(i.split(":")[0] + ":" + i.split(":")[1].split("=")[0]
                                              for s in rep.issues[~keep] for i in s.split(";") if i)
                    vs = np.array([t["v"] for t in T]); gs = np.array([t["gas"] for t in T])
                    leak = (baseline_gas_leak_f1(X[keep], E[keep], vs[keep], gs[keep], seed, a.n_jobs)
                            if (not a.no_leak_probe and n_kept > 50) else np.nan)
                    append_csv(dict(split=name, arm=ARM_NAMES[arm] + sfx, seed=seed, generated=len(rep),
                                    pass_rate=float(keep.mean()),
                                    top_failures="; ".join(f"{k} {v}" for k, v in cnt.most_common(5)),
                                    baseline_gas_leak_f1=leak), pl_p)
                    F = np.r_[Ftr, features(X[keep], E[keep], vs[keep], a.which)]
                    y = np.r_[ytr, gs[keep]]
                p = clf(seed, a.n_jobs).fit(F, y).predict(Fte)
                row = dict(split=name, arm=ARM_NAMES[arm] + sfx, seed=seed,
                           macro_f1=f1_score(yte, p, average="macro", labels=labels),
                           acc=accuracy_score(yte, p), n_synth_kept=n_kept)
                append_csv(row, raw_p)
                if name == TB_NAME:
                    pcf = f1_score(yte, p, average=None, labels=labels)
                    append_csv(dict(arm=ARM_NAMES[arm] + sfx, seed=seed, **dict(zip(labels, pcf))), pc_p)
                log(f"  {name} s{seed} {arm}: F1 {100*row['macro_f1']:.1f} kept {n_kept} ({time.time()-ta:.0f}s)")
        log(f"{name} done in {time.time() - ts:.0f}s")
        summarize(a.out)
    print(summarize(a.out))


if __name__ == "__main__":
    main()
