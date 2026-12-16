"""Evaluation splits shared by all C3A experiments.

get_splits(meta, kinds=("lolo", "timeblock", "misleading")) yields (name, train_mask, test_mask),
boolean numpy arrays aligned with meta rows (meta = c3a.load(...).meta).

- lolo:        leave one location (distance) out, 6 splits.
- timeblock:   test = runs recorded 30 May to 13 Jun 2011.
- misleading:  "date shortcut misleads" splits. Whole recording sessions (gas x location) are held
               out so that, for EVERY test session, the training session closest in time belongs to a
               DIFFERENT gas. A classifier that keys on recording period / drift state is pushed to the
               wrong answer. Methane (recorded only in Feb 2011, far from everything else) cannot be
               mislead and stays in training. Every gas keeps >= 2 training sessions.
"""
import numpy as np
import pandas as pd

MISLEADING_SEED = 2026
N_MISLEADING = 4


def session_table(meta):
    s = meta.groupby("session").agg(gas=("gas", "first"), t=("date", lambda d: d.astype("int64").mean() / 864e11))
    return s.sort_values("t")


def _nearest_other(st, test):
    tr = st.drop(index=list(test))
    return {s: tr.index[np.argmin(np.abs(tr.t.values - st.t[s]))] for s in test}


def misleading_sets(meta, n=N_MISLEADING, seed=MISLEADING_SEED, size=(6, 8), tries=20000):
    st = session_table(meta)
    cand = [s for s in st.index if not s.startswith("Methane")]
    rng = np.random.default_rng(seed)
    found, seen = [], set()
    for _ in range(tries):
        k = int(rng.integers(size[0], size[1] + 1))
        test = tuple(sorted(rng.choice(cand, size=k, replace=False)))
        if test in seen:
            continue
        seen.add(test)
        tr = st.drop(index=list(test))
        if (tr.gas.value_counts() < 2).any() or tr.gas.nunique() < st.gas.nunique():
            continue
        if st.loc[list(test)].gas.nunique() < 3:
            continue
        nn = _nearest_other(st, test)
        if all(st.gas[nn[s]] != st.gas[s] for s in test):
            # prefer sets that overlap little with ones already chosen
            if all(len(set(test) & set(f)) <= 2 for f in found):
                found.append(test)
        if len(found) == n:
            break
    return found


def get_splits(meta, kinds=("lolo", "timeblock", "misleading")):
    if "lolo" in kinds:
        for loc in sorted(meta["loc"].unique()):
            te = (meta["loc"] == loc).values
            yield f"lolo-{loc}", ~te, te
    if "timeblock" in kinds:
        te = ((meta.date >= "2011-05-30") & (meta.date <= "2011-06-13")).values
        yield "timeblock", ~te, te
    if "misleading" in kinds:
        for i, test in enumerate(misleading_sets(meta)):
            te = meta.session.isin(test).values
            yield f"misleading-{i+1}", ~te, te


def describe(meta):
    rows = []
    for name, tr, te in get_splits(meta):
        rows.append(dict(split=name, n_train=int(tr.sum()), n_test=int(te.sum()),
                         test_sessions=";".join(sorted(meta.session[te].unique())),
                         test_gases=";".join(sorted(meta.gas[te].unique()))))
    return pd.DataFrame(rows)
