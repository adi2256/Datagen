"""Shared evaluation harness: every method x every split x 5 seeds, same classifier and features.

usage:
  python experiments/run_eval.py DATA.npz OUTDIR --part NAME [--splits ...] [--seeds 0 1 2 3 4]
         [--arms real conventional c3a gan_plain gan_routed adaptive_error adaptive_confusion plugins | plugin:NAME]
         [--plugin DIR:MODULE ...] [--threads 1] [--gan-steps 2000] [--k 2]

Writes OUTDIR/parts/NAME/rows.jsonl (one row per split x arm x seed; resumable across all parts) and
OUTDIR/preds/SPLIT/ARM__sSEED.npy (predicted gas index per test run, test runs in data order), which
summarize.py uses for paired bootstrap tests. OUTDIR/splits/SPLIT.npz stores the test indices and the
drift-clean (shortcut-conflicting) mask.

Classifier: random forest, 300 trees, min_samples_leaf=2, random_state=seed (as eval_v2).
Features: c3a/features.py "full" (with clean-air level) or "response" (offset-subtracted).
Synthetic runs: K=2 per real training run, then the C3A plausibility checks (fitted on the same
training runs) drop implausible ones (not for conventional aug, as in eval_v2).
"""
import sys, os, time, json, argparse, re
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np, pandas as pd
from c3a_eval.splits import all_splits, drift_clean_mask, family, prerelease_features, shortcut_model, ROOT
from c3a_eval import arms as A
from c3a import load, fit
from c3a.features import features
from c3a.data import GASES
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score

ARM_KEYS = {"conventional": "conventional aug", "c3a": "static C3A (drift swap)",
            "gan_plain": "cGAN plain", "gan_routed": "cGAN routed"}


def slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz"); ap.add_argument("out")
    ap.add_argument("--part", required=True)
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--arms", nargs="+", default=["real", "conventional", "c3a", "adaptive_error",
                                                   "adaptive_confusion", "gan_routed", "gan_plain", "plugins"])
    ap.add_argument("--plugin", nargs="*", default=[A.DEFAULT_PLUGIN])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--gan-steps", type=int, default=2000)
    ap.add_argument("--k", type=int, default=2)
    a = ap.parse_args()
    out = a.out
    pdir = os.path.join(out, "parts", a.part); os.makedirs(pdir, exist_ok=True)
    rows_p = os.path.join(pdir, "rows.jsonl")
    model_dir = os.path.join(out, "..", "models")
    t0 = time.time()
    log = lambda *s: print(f"[{time.time()-t0:7.0f}s]", *s, flush=True)

    gens = [ARM_KEYS[k] for k in a.arms if k in ARM_KEYS]
    want_pl = [k.split(":", 1)[1] for k in a.arms if k.startswith("plugin:")]   # e.g. plugin:resp
    if "plugins" in a.arms or want_pl:
        added = A.load_plugins(a.plugin)
        if want_pl:
            added = [g for g in added if g.split(" ", 1)[1] in want_pl]
        log("plug-ins:", added or "none found")
        gens += added
    adaptive = [k.split("_", 1)[1] for k in a.arms if k.startswith("adaptive_")]

    def done_set():
        d = set()
        for root, _, files in os.walk(os.path.join(out, "parts")):
            for f in files:
                if f == "rows.jsonl":
                    for line in open(os.path.join(root, f)):
                        try:
                            r = json.loads(line); d.add((r["split"], r["arm"], r["seed"]))
                        except Exception:
                            pass
        return d

    runs = load(a.npz)
    meta = runs.meta
    gidx = {g: i for i, g in enumerate(GASES)}
    for name, trm, tem in all_splits(meta, a.splits):
        done = done_set()
        want = []
        for seed in a.seeds:
            want += [("real only", seed), ("real only [response]", seed), ("shortcut only [clean-air]", seed)]
            for g in gens:
                want += [(f"real + {g}", seed), (f"real + {g} [response]", seed)]
            for q in adaptive:
                want += [(f"real + adaptive C3A ({q})", seed)]
        todo = [(arm, s) for arm, s in want if (name, arm, s) not in done]
        if not todo:
            continue
        ts = time.time()
        tr, te = np.flatnonzero(trm), np.flatnonzero(tem)
        rtr, rte = runs.subset(tr), runs.subset(te)
        ytr, yte = rtr.meta.gas.values, rte.meta.gas.values
        labels = sorted(set(yte))
        sp = os.path.join(out, "splits", f"{name}.npz")
        if os.path.exists(sp):
            dc = np.load(sp)["drift_clean"]
        else:
            dcm, info = drift_clean_mask(runs, trm, tem)
            dc = dcm[te]
            os.makedirs(os.path.dirname(sp), exist_ok=True)
            np.savez(sp, test_idx=te, drift_clean=dc, sessions=rte.meta.session.values.astype(str),
                     gas=yte.astype(str))
        F = {w: (features(rtr.x, rtr.env, rtr.meta.v.values, w), features(rte.x, rte.env, rte.meta.v.values, w))
             for w in ["full", "response"]}
        F["clean-air"] = (prerelease_features(rtr), prerelease_features(rte))
        m = fit(rtr)
        ctx = A.SplitContext(name=name, runs_train=rtr, model=m, model_dir=model_dir, gan_steps=a.gan_steps,
                             threads=a.threads)
        log(f"{name}: train {len(tr)} test {len(te)} drift-clean {int(dc.sum())}, {len(todo)} arms to run")
        pred_dir = os.path.join(out, "preds", name); os.makedirs(pred_dir, exist_ok=True)

        def score(arm, seed, Xtr, y, which, extra):
            if (name, arm, seed) in done:
                return
            tc = time.time()
            clf = RandomForestClassifier(300, min_samples_leaf=2, random_state=seed, n_jobs=a.threads)
            p = clf.fit(Xtr, y).predict(F[which][1])
            np.save(os.path.join(pred_dir, f"{slug(arm)}__s{seed}.npy"), np.array([gidx[g] for g in p], np.int8))
            dcl = [g for g in labels if (yte[dc] == g).sum() >= 10]
            row = dict(split=name, family=family(name), arm=arm, seed=seed,
                       macro_f1=float(f1_score(yte, p, average="macro", labels=labels)),
                       acc=float(accuracy_score(yte, p)),
                       dc_bacc=float(balanced_accuracy_score(yte[dc], p[dc])) if dc.sum() and dcl else None,
                       n_test=int(len(yte)), n_dc=int(dc.sum()), n_train_real=int(len(ytr)),
                       sec_clf=round(time.time() - tc, 1), **extra)
            with open(rows_p, "a") as f:
                f.write(json.dumps(row) + "\n")
            log(f"  {name} s{seed} {arm}: F1 {100*row['macro_f1']:.1f}  drift-clean bacc "
                f"{'-' if row['dc_bacc'] is None else round(100*row['dc_bacc'], 1)}")

        for seed in a.seeds:
            arms_s = {arm for arm, s in todo if s == seed}
            if not arms_s:
                continue
            score("shortcut only [clean-air]", seed, F["clean-air"][0], ytr, "clean-air", {})
            score("real only", seed, F["full"][0], ytr, "full", {})
            score("real only [response]", seed, F["response"][0], ytr, "response", {})
            for g in gens:
                if not ({f"real + {g}", f"real + {g} [response]"} & arms_s):
                    continue
                f_fit, f_aug, filt = A.GENERATORS[g]
                tg = time.time()
                try:
                    st = f_fit(ctx, seed)
                    X, E, T = f_aug(st, ctx, a.k, seed)
                except Exception as e:                     # a broken generator must not stop the run
                    log(f"  !! {g} failed on {name} s{seed}: {e!r}")
                    continue
                keep = A.safe_keep(A.check_model_for(g, st, m, T), X, E, T) if filt else np.ones(len(T), bool)
                vs = np.array([int(t["v"]) for t in T])[keep]; ys = np.array([t["gas"] for t in T])[keep]
                extra = dict(n_synth=int(keep.sum()), n_generated=int(len(T)), pass_rate=float(keep.mean()),
                             sec_gen=round(time.time() - tg, 1))
                for which, sfx in [("full", ""), ("response", " [response]")]:
                    Fs = features(X[keep], E[keep], vs, which)
                    score(f"real + {g}{sfx}", seed, np.r_[F[which][0], Fs], np.r_[ytr, ys], which, extra)
                del X, E, T
            for q in adaptive:
                arm = f"real + adaptive C3A ({q})"
                if arm not in arms_s:
                    continue
                ad = os.path.join(ROOT, "adaptive")
                if ad not in sys.path:
                    sys.path.insert(0, ad)
                from c3a_adaptive import adaptive_augment, AdaptiveConfig
                tg = time.time()
                cfg = AdaptiveConfig(budget=a.k * len(rtr), acquisition=q, seed=300 + seed, features="full")
                mk = lambda: RandomForestClassifier(300, n_jobs=a.threads, random_state=seed, min_samples_leaf=2)
                mi = lambda: RandomForestClassifier(cfg.inner_trees, n_jobs=a.threads, random_state=seed,
                                                    min_samples_leaf=2)
                Fs, ys, hist, alloc = adaptive_augment(m, F["full"][0], ytr, mk, cfg, make_inner=mi)
                score(arm, seed, np.r_[F["full"][0], Fs], np.r_[ytr, ys], "full",
                      dict(n_synth=int(len(ys)), n_generated=int(hist.generated.sum()),
                           sec_gen=round(time.time() - tg, 1)))
        log(f"{name} done in {time.time()-ts:.0f}s")
    log("all done")


if __name__ == "__main__":
    main()
