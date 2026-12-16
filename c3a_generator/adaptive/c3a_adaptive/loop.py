"""Adaptive C3A: the detector decides which condition combinations to generate next.

Condition cell c = (gas, fan, loc, heater V, drift-donor gas). The donor gas stands for the drift
state / recording period that the synthetic run inherits (each gas was recorded in its own
sessions, so donor gas = "which period's baseline"). Cells use only conditions present in the
training fold.

Loop (all inside the training fold; the test fold is never touched):
  round 0  spend a share of the budget uniformly over cells (= static C3A on the cell grid)
  round r  1. train the detector on real + synthetic so far
           2. score probe runs (a few fresh counterfactuals per cell, plausibility-checked) with it:
                error   : 1 - p(intended gas)        (needs the label, which a counterfactual has)
                entropy : predictive entropy          (label-free uncertainty)
                margin  : 1 - (p_top1 - p_top2)
                random  : constant (control: same loop, no guidance)
           3. smooth cell scores towards their (gas, donor gas) mean (few probes per cell)
           4. allocate this round's budget: w_c = eps/|C| + (1-eps) * s_c^tau / sum s^tau
           5. generate, drop runs that fail the plausibility checks, add to the pool
  final    train the detector on real + all accepted synthetic runs

acquisition="confusion" replaces step 2 with errors on REAL runs: hold out whole training sessions
(gas x location) in inner folds, train the detector on the other sessions (real + synthetic runs whose
donor and plume both come from those sessions), and predict the held-out real runs. Then
  s_c = err(gas, fan, loc, V)  +  confusion share P(predicted = donor gas | true = gas)
so the loop makes runs of gas g on the baseline/drift state of the gas h that g is mistaken for
(e.g. Toluene on a Benzene-period baseline): the counterfactual that contradicts the shortcut.
The total number of generated training runs equals the static C3A budget, so the comparison
is about where the runs go, not how many there are.
"""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from c3a.generate import Condition, generate
from .safe import safe_check
from c3a.features import features


@dataclass
class AdaptiveConfig:
    budget: int                    # total synthetic runs to generate (before plausibility filtering)
    rounds: int = 4                # round 0 uniform + (rounds-1) guided rounds
    warm_frac: float = 0.25        # budget share of round 0
    acquisition: str = "error"     # error | entropy | margin | random | confusion
    inner_folds: int = 3           # confusion: session-grouped inner folds on the training fold
    inner_trees: int = 100         # confusion: trees of the inner detector
    probes_per_cell: int = 1       # fresh probes per cell per guided round
    eps: float = 0.2               # exploration floor
    tau: float = 1.0               # sharpness of the allocation
    shrink: float = 4.0            # pseudo-count for shrinking cell score to its (gas, donor gas) mean
    exclude_same_gas: bool = True  # donor session of a different gas (breaks gas<->period link)
    seed: int = 0
    features: str = "full"         # detector feature set: full | response (see c3a.features)


def condition_cells(m, exclude_same_gas=True):
    meta = m.meta
    present = set(zip(meta.gas, meta.fan, meta["loc"], meta.v))
    donor_gases = sorted(meta.gas.unique())
    cells = [(g, int(f), l, int(v), dg) for (g, f, l, v) in sorted(present) for dg in donor_gases
             if not (exclude_same_gas and dg == g)]
    return pd.DataFrame(cells, columns=["gas", "fan", "loc", "v", "donor_gas"])


def _sessions_by_gas(m):
    s = m.meta.groupby("session").gas.first()
    return {g: list(s[s == g].index) for g in s.unique()}


def _gen_cells(m, cells, counts, rng, sess_by_gas):
    """Generate counts[i] runs for cell i; returns arrays of accepted runs and per-run tags."""
    X, E, T, n_gen = [], [], [], 0
    for i in np.flatnonzero(counts):
        c = cells.iloc[i]
        for _ in range(int(counts[i])):
            ss = sess_by_gas[c.donor_gas]
            cond = Condition(gas=c.gas, fan=int(c.fan), loc=c["loc"], v=int(c.v),
                             drift_session=ss[rng.integers(len(ss))])
            try:
                x, e, t = generate(m, cond, int(rng.integers(2**31)))
            except ValueError:            # no donor at this V in that session
                continue
            n_gen += 1
            if not safe_check(m, x, e, cond.v, cond.gas):
                continue
            t["cell"] = int(i)
            X.append(x); E.append(e); T.append(t)
    if not X:
        return np.zeros((0,) + m.x.shape[1:]), np.zeros((0,) + m.env.shape[1:]), [], n_gen
    return np.stack(X), np.stack(E), T, n_gen


def _feat(X, E, T, which="full"):
    return features(X, E, np.array([t["v"] for t in T]), which)


def _score(P, classes, y, kind):
    if kind == "random":
        return np.ones(len(P))
    if kind == "error":
        idx = np.searchsorted(classes, y)
        return 1.0 - P[np.arange(len(P)), idx]
    if kind == "entropy":
        return -(P * np.log(P + 1e-12)).sum(1) / np.log(P.shape[1])
    if kind == "margin":
        s = np.sort(P, 1)
        return 1.0 - (s[:, -1] - s[:, -2])
    raise ValueError(kind)


def _confusion_scores(m, cells, F_real, y_real, Fs, ys, srcs, make_inner, cfg, rng):
    """Inner session-grouped CV on real training runs. Returns cell scores and diagnostics."""
    meta = m.meta
    sess = meta.session.values
    us = np.array(sorted(set(sess)))
    # balanced session folds, Methane sessions spread like any other
    perm = rng.permutation(len(us))
    fold_of = {s: i % cfg.inner_folds for i, s in zip(range(len(us)), us[perm])}
    f_run = np.array([fold_of[s] for s in sess])
    pred = np.empty(len(y_real), dtype=object)
    Fsyn = np.concatenate(Fs) if Fs else np.zeros((0, F_real.shape[1]))
    ysyn = np.concatenate(ys) if ys else np.zeros(0, dtype=y_real.dtype)
    src = np.concatenate(srcs) if srcs else np.zeros((0, 2), int)   # (donor run, plume run)
    for k in range(cfg.inner_folds):
        te = f_run == k
        ok = (f_run[src[:, 0]] != k) & (f_run[src[:, 1]] != k) if len(src) else np.zeros(0, bool)
        clf = make_inner().fit(np.r_[F_real[~te], Fsyn[ok]], np.r_[y_real[~te], ysyn[ok]])
        pred[te] = clf.predict(F_real[te])
    df = meta[["gas", "fan", "loc", "v"]].copy()
    df["err"] = pred != y_real
    df["pred"] = pred
    e_cell = df.groupby(["gas", "fan", "loc", "v"]).err.agg(["sum", "count"])
    e_gas = df.groupby("gas").err.mean()
    conf = pd.crosstab(df.gas, df.pred).reindex(columns=sorted(set(y_real)), fill_value=0)
    conf = conf.div(conf.sum(1), axis=0)
    def cell_err(key, g):           # per-condition error, shrunk towards the gas error rate
        if key in e_cell.index:
            s_, n_ = e_cell.loc[key]
            return (s_ + cfg.shrink * e_gas[g]) / (n_ + cfg.shrink)
        return e_gas[g]
    sc = np.array([cell_err((g, f, l, v), g) for g, f, l, v in zip(cells.gas, cells.fan, cells["loc"], cells.v)])
    sc = sc + np.array([conf.loc[g, d] if d in conf.columns else 0.0 for g, d in zip(cells.gas, cells.donor_gas)])
    stats = dict(probe_err=float(df.err.mean()), probe_score=float(sc.mean()), n_probes=int(len(df)))
    return sc, stats


def adaptive_augment(m, F_real, y_real, make_clf, cfg: AdaptiveConfig, log=None, make_inner=None):
    """m: C3A model fitted on the training fold. F_real, y_real: real training features/labels.
    make_clf(): fresh classifier with predict_proba. Returns (F_syn, y_syn, history DataFrame,
    allocation DataFrame per cell)."""
    rng = np.random.default_rng(cfg.seed)
    make_inner = make_inner or make_clf
    cells = condition_cells(m, cfg.exclude_same_gas)
    nC = len(cells)
    sess_by_gas = _sessions_by_gas(m)
    budgets = [int(round(cfg.budget * cfg.warm_frac))]
    rest = cfg.budget - budgets[0]
    for r in range(1, cfg.rounds):
        budgets.append(rest // (cfg.rounds - 1) + (1 if r <= rest % (cfg.rounds - 1) else 0))

    Fs, ys, cell_of, srcs = [], [], [], []
    alloc_total = np.zeros(nC, int)
    probe_F, probe_y, probe_cell = [], [], []
    hist = []
    for r, b in enumerate(budgets):
        if r == 0 or cfg.acquisition == "random":
            w = np.full(nC, 1.0 / nC)
            stats = {}
        elif cfg.acquisition == "confusion":
            sc, stats = _confusion_scores(m, cells, F_real, y_real, Fs, ys, srcs, make_inner, cfg,
                                          np.random.default_rng(cfg.seed + 7))  # same inner folds every round
            sc = np.maximum(sc, 1e-6) ** cfg.tau
            w = cfg.eps / nC + (1 - cfg.eps) * sc / sc.sum()
            stats["top_share"] = float(np.sort(w)[::-1][: nC // 10].sum())
        else:
            clf = make_clf().fit(np.r_[F_real, *Fs] if Fs else F_real,
                                 np.r_[y_real, *ys] if ys else y_real)
            # fresh probes this round (not used for training), added to probes of earlier rounds
            Xp, Ep, Tp, _ = _gen_cells(m, cells, np.full(nC, cfg.probes_per_cell), rng, sess_by_gas)
            if len(Tp):
                probe_F.append(_feat(Xp, Ep, Tp, cfg.features)); probe_y.append(np.array([t["gas"] for t in Tp]))
                probe_cell.append(np.array([t["cell"] for t in Tp]))
            PF, Py, Pc = np.concatenate(probe_F), np.concatenate(probe_y), np.concatenate(probe_cell)
            P = clf.predict_proba(PF)
            s = _score(P, clf.classes_, Py, cfg.acquisition)
            df = pd.DataFrame({"cell": Pc, "s": s, "err": clf.classes_[P.argmax(1)] != Py})
            df = df.join(cells[["gas", "donor_gas"]], on="cell")
            grp = df.groupby(["gas", "donor_gas"]).s.mean()
            cs = df.groupby("cell").s.agg(["sum", "count"]).reindex(range(nC)).fillna(0)
            prior = np.array([grp.get((g, d), df.s.mean()) for g, d in zip(cells.gas, cells.donor_gas)])
            sc = (cs["sum"].values + cfg.shrink * prior) / (cs["count"].values + cfg.shrink)
            sc = np.maximum(sc, 1e-6) ** cfg.tau
            w = cfg.eps / nC + (1 - cfg.eps) * sc / sc.sum()
            stats = dict(probe_err=float(df.err.mean()), probe_score=float(df.s.mean()),
                         n_probes=len(df), top_share=float(np.sort(w)[::-1][: nC // 10].sum()))
        counts = rng.multinomial(b, w)
        X, E, T, n_gen = _gen_cells(m, cells, counts, rng, sess_by_gas)
        alloc_total += counts
        if len(T):
            Fs.append(_feat(X, E, T, cfg.features)); ys.append(np.array([t["gas"] for t in T]))
            cell_of.append(np.array([t["cell"] for t in T]))
            srcs.append(np.array([[t["donor"], t["plume"]] for t in T], int))
        hist.append(dict(round=r, budget=b, generated=n_gen, accepted=len(T), **stats))
        if log:
            log(f"  round {r}: {hist[-1]}")
    alloc = cells.copy()
    alloc["allocated"] = alloc_total
    acc = np.bincount(np.concatenate(cell_of), minlength=nC) if cell_of else np.zeros(nC, int)
    alloc["accepted"] = acc
    F_syn = np.concatenate(Fs) if Fs else np.zeros((0, F_real.shape[1]))
    y_syn = np.concatenate(ys) if ys else np.zeros(0, dtype=y_real.dtype)
    return F_syn, y_syn, pd.DataFrame(hist), alloc
