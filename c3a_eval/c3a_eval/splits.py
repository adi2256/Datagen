"""All evaluation splits for the novelty-claim evaluation, plus the drift-clean test subsets.

Split families (name prefix):
  lolo-L1..L6     leave one distance out (shared, c3a/splits.py)
  timeblock       test = 30 May - 13 Jun 2011 (shared)
  misleading-1..4 held-out sessions whose nearest-in-time training session is another gas (shared)
  combo-gv-1..5   UNSEEN gas x heater-voltage combinations. Latin-square: in fold j, gas g is held out
                  at the two heater voltages with (g + v) % 5 in {j, j+1}. Every gas and every voltage
                  is still in training, but never that pair. Each test voltage has 2 test gases.
  combo-gf-1..3   UNSEEN gas x fan-speed combinations. In fold j, gas g is held out at fan (g + j) % 3.

Drift-clean test subset (after Dennler et al. 2022, arXiv 2108.08793, Sec. 3.5).
  Dennler keep only gases "measured within close temporal proximity" (their subset is methanol,
  ethylene and butanol, not our gases) and accept it because, after offset subtraction, a classifier
  is near chance before gas release. We ran that check on our gases (dennler_check below): even in
  the one interleaved block (24 May - 20 Jun 2011, CO / Ammonia / Toluene alternating), the clean-air
  window names the gas 95 % of the time after offset subtraction, at every distance. So no
  Dennler-style drift-clean subset exists for these five gases.
  We therefore use the standard alternative from shortcut-learning work ("bias-conflicting" test
  samples): per split, a SHORTCUT MODEL is trained on the split's real training runs using ONLY the
  clean-air window (absolute level, offset-subtracted pre-release trend, T, RH, heater V). The
  drift-clean / shortcut-conflicting subset = test runs that this shortcut model gets WRONG, i.e. runs
  whose drift state points to a different gas. On them the recording-period shortcut cannot help, so
  only the gas response can give the right answer. The shortcut model is fixed per split (seed 0) and
  shared by every method. Metric there: balanced accuracy (mean per-gas recall).
"""
import os, sys
import numpy as np
import pandas as pd

ROOT = os.environ.get("C3A_ROOT", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "c3a_generator")))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from c3a.splits import get_splits as shared_splits      # noqa: E402
from c3a.data import BASE, GASES                         # noqa: E402

VS = [400, 450, 500, 550, 600]
FANS = [0, 60, 100]
WINDOW = ("2011-05-24", "2011-06-21")   # interleaved CO / Ammonia / Toluene block
FAMILIES = ["misleading", "combo-gv", "combo-gf", "timeblock", "lolo"]


def family(name):
    for f in FAMILIES:
        if name.startswith(f):
            return f
    return name


def combo_splits(meta):
    g = meta.gas.map({x: i for i, x in enumerate(GASES)}).values
    v = meta.v.map({x: i for i, x in enumerate(VS)}).values
    f = meta.fan.map({x: i for i, x in enumerate(FANS)}).values
    for j in range(5):
        te = np.isin((g + v) % 5, [j, (j + 1) % 5])
        yield f"combo-gv-{j+1}", ~te, te
    for j in range(3):
        te = f == (g + j) % 3
        yield f"combo-gf-{j+1}", ~te, te


def all_splits(meta, names=None):
    out = list(shared_splits(meta)) + list(combo_splits(meta))
    if names:
        by = {n: (n, a, b) for n, a, b in out}
        out = [by[n] for n in names]
    return out


def prerelease_features(runs, idx=None):
    """Clean-air window only: absolute level, offset-subtracted trend (Dennler), T, RH, heater V."""
    x = runs.x if idx is None else runs.x[idx]
    env = runs.env if idx is None else runs.env[idx]
    v = runs.meta.v.values if idx is None else runs.meta.v.values[idx]
    b = np.median(x[:, BASE], 1)
    D = x[:, 4:40] - x[:, 4:5]                    # 2 s .. 20 s minus the value at 2 s
    return np.c_[b, D.mean(1), D[:, -1], D.std(1), env[:, BASE, :2].mean(1), v]


def shortcut_model(runs, tr_mask, seed=0):
    from sklearn.ensemble import RandomForestClassifier
    idx = np.flatnonzero(tr_mask)
    return RandomForestClassifier(300, min_samples_leaf=2, random_state=seed, n_jobs=2).fit(
        prerelease_features(runs, idx), runs.meta.gas.values[idx])


def drift_clean_mask(runs, tr_mask, te_mask, seed=0):
    """Shortcut-conflicting test runs (see module doc). Returns (mask over all runs, info)."""
    te = np.flatnonzero(te_mask)
    sm = shortcut_model(runs, tr_mask, seed)
    p = sm.predict(prerelease_features(runs, te))
    y = runs.meta.gas.values[te]
    wrong = p != y
    mask = np.zeros(len(runs.meta), bool)
    mask[te[wrong]] = True
    from sklearn.metrics import balanced_accuracy_score
    per_gas = pd.Series(wrong).groupby(y).mean()
    info = dict(shortcut_bacc_test=float(balanced_accuracy_score(y, p)), n_conflict=int(wrong.sum()),
                conflict_share=float(wrong.mean()),
                conflict_per_gas=";".join(f"{g.split('_')[0]}={v:.2f}" for g, v in per_gas.items()))
    return mask, info


def dennler_check(runs, seed=0):
    """Dennler-style check on the interleaved block: can the offset-subtracted clean-air window name the gas?"""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.metrics import balanced_accuracy_score
    meta = runs.meta
    rows = []
    inwin = ((meta.date >= WINDOW[0]) & (meta.date < WINDOW[1])).values
    for loc in ["all"] + sorted(meta["loc"].unique()):
        s = inwin & ((meta["loc"] == loc).values if loc != "all" else True)
        idx = np.flatnonzero(s)
        y = meta.gas.values[idx]
        x = runs.x[idx]
        D = x[:, 4:40] - x[:, 4:5]
        for nm, F in [("offset-subtracted pre-release (Dennler)", np.c_[D.mean(1), D[:, -1], D.std(1)]),
                      ("absolute clean-air level", np.c_[np.median(x[:, BASE], 1), meta.v.values[idx]])]:
            p = cross_val_predict(RandomForestClassifier(200, n_jobs=2, random_state=seed), F, y,
                                  cv=StratifiedKFold(5, shuffle=True, random_state=seed))
            rows.append(dict(location=loc, features=nm, gases=";".join(sorted(set(y))), n=len(y),
                             balanced_acc=balanced_accuracy_score(y, p), chance=1 / len(set(y))))
    return pd.DataFrame(rows)


def describe(runs, out_csv=None):
    rows, masks = [], {}
    meta = runs.meta
    for name, tr, te in all_splits(meta):
        m, info = drift_clean_mask(runs, tr, te)
        masks[name] = m
        rows.append(dict(split=name, family=family(name), n_train=int(tr.sum()), n_test=int(te.sum()),
                         test_gases=";".join(sorted(meta.gas[te].unique())), **{f"dc_{k}": v for k, v in info.items()}))
    df = pd.DataFrame(rows)
    if out_csv:
        df.to_csv(out_csv, index=False)
    return df, masks
