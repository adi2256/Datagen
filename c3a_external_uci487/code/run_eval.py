"""Refit the C3A gas-response generator on UCI 487 and score it. usage: run_eval.py RUNS.npz OUT_DIR
Follows ../PLAN.md. Equations follow c3a_generator/response_arm/c3a_resp (model.py, augment.py, checks.py)."""
import sys, os, itertools
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

FLOOR, SHRINK_H, WHERE_P, K, SEEDS = 0.02, 0.5, 0.5, 2, 5
RH_BINS = [25, 35, 45, 55, 65]
z = np.load(sys.argv[1]); OUT = sys.argv[2]
X, NOISE, BASE = z["X"].astype(float), z["noise"].astype(float), z["base"].astype(float)
day, slot, co, rh = z["day"], z["i"], z["co"], z["rh"]
A = X - BASE[day]                                    # response: log resistance minus that day's clean air
level = np.round(co / (20 / 9)).astype(int)          # 0..9
cls = np.digitize(level, [1, 5])                     # 0 clean, 1 low (2.2-8.9 ppm), 2 high (11.1-20 ppm)
slot_rh = pd.Series(rh).groupby(slot).transform("median").values
band = np.digitize(slot_rh, [35, 55])                # 0 dry, 1 middle, 2 humid
rbin = np.digitize(rh, RH_BINS)


# ---------------------------------------------------------------- splits
def make_splits():
    S = {}
    n = 0
    for p in itertools.permutations(range(3)):       # p[c] = humidity band that class c misses
        if p[0] == 0:
            continue                                 # clean x dry is a single mixture
        te = band == np.array(p)[cls]
        n += 1; S[f"combo-{n}"] = (~te, te)
    slots = np.arange(1, 101)
    cl_of = np.array([cls[slot == s][0] for s in slots])
    def half(seed):
        r = np.random.default_rng(100 + seed); a = np.zeros(101, bool)
        for c in range(3):
            q = r.permutation(slots[cl_of == c]); a[q[:len(q) // 2]] = True
        return a[slot]                               # True = training mixture
    for j in range(3):
        h = half(j); owner = (day + j) % 3           # each day belongs to one class
        S[f"daytied-{j+1}"] = (h & (cls == owner), ~h & (cls != owner))
    for j, d0 in enumerate([0, 4, 8]):
        h = half(10 + j); tr = (day >= d0) & (day < d0 + 3)
        S[f"newdays-{j+1}"] = (h & tr, ~h & ~tr)
    for b in range(3):
        S[f"newrh-{b+1}"] = (band != b, band == b)
    for k, (tr, te) in S.items():
        assert not {(s) for s in slot[tr]} & {s for s in slot[te]}, k
    return S


# ---------------------------------------------------------------- generator
def alt_means(y, ka, kb, kc, n_iter=15):
    a = np.zeros_like(y); b = np.zeros_like(y); c = np.zeros_like(y)
    f = lambda r, k: pd.DataFrame(r).groupby(k).transform("mean").values
    for _ in range(n_iter):
        a = f(y - b - c, ka); b = f(y - a - c, kb); c = f(y - a - b, kc)
    return a, b, c


class Gen:
    def __init__(s, tr, additive):
        s.idx, s.additive = np.flatnonzero(tr), additive
        i = s.idx
        y = A[i] if additive else np.log(np.abs(A[i]) + FLOOR)
        m, c, h = alt_means(y, level[i], rbin[i], day[i])
        s.m = pd.DataFrame(m).groupby(level[i]).mean()
        s.c = pd.DataFrame(c).groupby(rbin[i]).mean()
        s.h = pd.DataFrame(h * SHRINK_H).groupby(day[i]).mean()
        s.days, s.bins = s.h.index.values, s.c.index.values
        # plausibility limits from the training runs
        s.lo, s.hi = X[i].min(0), X[i].max(0)
        s.fp = pd.DataFrame(A[i]).groupby(level[i]).mean()
        s.cosq = {l: min(np.quantile(cosine(A[i][level[i] == l], s.fp.loc[l].values), 0.01), 0.9) for l in s.fp.index}
        s.sig = np.median(NOISE[i], 0)

    def move(s, a, shift):
        return a + shift if s.additive else a * np.exp(shift)

    def augment(s, seed, ops):
        r = np.random.default_rng(seed); B, R, L, cnt = [], [], [], 0
        for i in np.repeat(s.idx, K):
            d2 = day[i]
            if "drift" in ops:
                own = cls[s.idx[day[s.idx] == day[i]]]
                cand = [d for d in s.days if d != day[i]]
                if len(set(own)) == 1:               # one class per day: donor day of another class, as in the original
                    cand = [d for d in cand if cls[s.idx[day[s.idx] == d]][0] != cls[i]]
                d2 = r.choice(cand)
            shift = np.zeros(A.shape[1])
            if "where" in ops and r.random() < WHERE_P:
                b2 = r.choice([b for b in s.bins if b != rbin[i]])
                shift += s.c.loc[b2].values - s.c.loc[rbin[i]].values
            if "state" in ops:
                shift += s.h.loc[d2].values - s.h.loc[day[i]].values
            a = s.move(A[i], shift)
            if "conv" in ops:
                a = a * r.uniform(0.8, 1.2) + r.normal(0, 2 * s.sig)
            x = BASE[d2] + a; cnt += 1
            span = s.hi - s.lo
            if (x < s.lo - 0.1 * span).any() or (x > s.hi + 0.1 * span).any():
                continue
            if cosine(a[None], s.fp.loc[level[i]].values)[0] < s.cosq[level[i]]:
                continue
            B.append(BASE[d2]); R.append(a); L.append(cls[i])
        return np.array(B), np.array(R), np.array(L), len(L) / cnt


def cosine(a, ref):
    return a @ ref / (np.linalg.norm(a, axis=1) * np.linalg.norm(ref) + 1e-12)


ARMS = {"real only": None,
        "conventional": (False, ("conv",)),
        "resp (same equations)": (False, ("drift", "where", "state", "conv")),
        "resp (same equations), where only": (False, ("drift", "where", "conv")),
        "resp (additive)": (True, ("drift", "where", "state", "conv")),
        "resp (additive), where only": (True, ("drift", "where", "conv"))}


def feats(b, a, kind):
    return a if kind == "response" else np.hstack([b, a])


def job(name, tr, te, seed):
    out, preds = [], {}
    gens = {ad: Gen(tr, ad) for ad in (False, True)}
    for arm, spec in ARMS.items():
        b, a, l, rate = BASE[day[tr]], A[tr], cls[tr], np.nan
        if spec:
            if arm == "conventional":                # no plausibility filter on the baseline method, as in c3a_eval
                r = np.random.default_rng(seed); ii = np.repeat(np.flatnonzero(tr), K)
                b2, l2 = BASE[day[ii]], cls[ii]
                a2 = A[ii] * r.uniform(0.8, 1.2, (len(ii), 1)) + r.normal(0, 1, (len(ii), A.shape[1])) * 2 * gens[False].sig
            else:
                b2, a2, l2, rate = gens[spec[0]].augment(seed, spec[1])
            b, a, l = np.vstack([b, b2]), np.vstack([a, a2]), np.r_[l, l2]
        for kind in ("full", "response"):
            rf = RandomForestClassifier(300, min_samples_leaf=2, random_state=seed).fit(feats(b, a, kind), l)
            p = rf.predict(feats(BASE[day[te]], A[te], kind))
            preds[f"{arm} [{kind}]"] = p
            out.append(dict(split=name, family=name.split("-")[0], arm=f"{arm} [{kind}]", seed=seed, n_test=int(te.sum()),
                            macro_f1=100 * f1_score(cls[te], p, average="macro", labels=np.unique(cls[te])), pass_rate=rate))
    return out, name, seed, preds


def realism(S):
    """combo splits: predict the mean response of each missing (CO level, humidity bin); no classifier."""
    rows = []
    for name, (tr, te) in S.items():
        if not name.startswith("combo"): continue
        for ad in (False, True):
            g = Gen(tr, ad)
            for l in np.unique(level[te]):
                src = g.idx[level[g.idx] == l]
                for b in np.unique(rbin[te & (level == l)]):
                    q = te & (level == l) & (rbin == b)
                    if b not in g.bins or q.sum() < 5: continue
                    true = A[q].mean(0)
                    pred = np.mean([g.move(A[i], g.c.loc[b].values - g.c.loc[rbin[i]].values) for i in src], 0)
                    rows.append(dict(split=name, version="additive" if ad else "same equations", level=l, rbin=b,
                                     err_model=np.abs(pred - true).mean(), err_unmoved=np.abs(A[src].mean(0) - true).mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    S = make_splits()
    pd.DataFrame([dict(split=k, n_train=tr.sum(), n_test=te.sum(), **{f"test_c{c}": (te & (cls == c)).sum() for c in range(3)},
                  **{f"train_c{c}": (tr & (cls == c)).sum() for c in range(3)}) for k, (tr, te) in S.items()]).to_csv(f"{OUT}/splits.csv", index=False)
    realism(S).to_csv(f"{OUT}/realism.csv", index=False)
    res = Parallel(4)(delayed(job)(k, tr, te, s) for k, (tr, te) in S.items() for s in range(SEEDS))
    pd.DataFrame([r for o in res for r in o[0]]).to_csv(f"{OUT}/rows.csv", index=False)
    np.savez_compressed(f"{OUT}/preds.npz", **{f"{n}|{s}|{a}": p.astype(np.int8) for _, n, s, P in res for a, p in P.items()},
                        **{f"{k}|test": np.flatnonzero(te) for k, (_, te) in S.items()}, cls=cls, day=day, slot=slot)
