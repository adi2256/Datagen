"""Generators (augmentation methods) compared by the harness, behind one interface.

A generator is a pair of callables:
    state = fit(ctx, seed)                 # ctx = SplitContext (training runs only)
    X, E, tags = augment(state, ctx, k, seed)
returning arrays in the c3a.counterfactual_batch format: X (N, 520, 8) log counts, E (N, 520, 4)
env (T, RH, fan, gas flow), tags = list of dicts with at least "gas" and "v".
Each generator is scored with the full feature set and with response-only (offset-subtracted)
features, as two arms: "<name>" and "<name> [response]".

PLUG-IN SLOT for new generators (e.g. the improved gas-response generator):
  a Python package on disk exposing either
      fit_generator(runs_train, seed) -> gen      and   augment(gen, k, seed) -> (X, E, tags)
  or  ARMS = {"short_name": dict(fit=callable(runs_train, seed), augment=callable(gen, k, seed))}
  Register it with   --plugin /path/to/parent_dir:module_name   (default: the response_arm slot
  <repo>/c3a_generator/response_arm:c3a_resp, used automatically when it exists).
  Plug-ins only ever receive the split's training runs. Optional: extend_check_model(gen, m) adds
  plausibility-check entries for gas x heater-V pairs absent from training (called on a copy of m).
"""
import os, sys, importlib
from dataclasses import dataclass, field
import numpy as np

from .splits import ROOT                                # puts c3a on sys.path
from c3a import counterfactual_batch                     # noqa: E402
from c3a.checks import check_run                         # noqa: E402
from c3a.conventional import conventional_batch          # noqa: E402

GAN_ARM = os.path.join(ROOT, "gan_arm")
GAN_OLD_MODELS = os.path.join(GAN_ARM, "models")         # read-only reuse of the GAN thread's models
DEFAULT_PLUGIN = os.path.join(ROOT, "response_arm") + ":c3a_resp"


@dataclass
class SplitContext:
    name: str
    runs_train: object          # c3a.Runs
    model: object               # C3A model fitted on runs_train (plausibility checks, C3A generator)
    model_dir: str              # where to cache fitted generators
    gan_steps: int = 2000
    threads: int = 1
    extra: dict = field(default_factory=dict)


def safe_keep(m, X, E, T):
    """C3A plausibility checks; a check that crashes counts as a failure (see adaptive/c3a_adaptive/safe.py)."""
    out = np.zeros(len(T), bool)
    for i, (x, e, t) in enumerate(zip(X, E, T)):
        try:
            out[i] = check_run(m, x, e, int(t["v"]), t["gas"])["ok"]
        except (IndexError, ValueError, KeyError, np.linalg.LinAlgError):
            out[i] = False
    return out


# ---------------------------------------------------------------- built-in generators
def _conv_fit(ctx, seed):
    return None


def _conv_aug(state, ctx, k, seed):
    r = ctx.runs_train
    X, E = conventional_batch(r.x, r.env, k, seed=100 + seed)
    T = [dict(gas=g, v=int(v)) for g, v in zip(r.meta.gas.values, r.meta.v.values) for _ in range(k)]
    return X, E, T


def _c3a_fit(ctx, seed):
    return ctx.model


def _c3a_aug(m, ctx, k, seed):
    return counterfactual_batch(m, np.arange(len(ctx.runs_train)), k, seed=200 + seed, swap=("drift",))


def _gan(variant):
    def fit(ctx, seed):
        if GAN_ARM not in sys.path:
            sys.path.insert(0, GAN_ARM)
        import c3a_gan
        fn = f"{ctx.name}_{variant}_s{seed}.pt"
        for d in (ctx.model_dir, GAN_OLD_MODELS):
            p = os.path.join(d, fn)
            if os.path.exists(p):
                return c3a_gan.load_gan(p)
        gm = c3a_gan.fit_gan(ctx.runs_train, variant=variant, seed=seed, steps=ctx.gan_steps,
                             threads=ctx.threads, log=lambda *a: None)
        os.makedirs(ctx.model_dir, exist_ok=True)
        gm.save(os.path.join(ctx.model_dir, fn))
        return gm

    def aug(gm, ctx, k, seed):
        import c3a_gan
        return c3a_gan.counterfactual_gan_batch(gm, ctx.runs_train, k, seed=seed)
    return fit, aug


GENERATORS = {
    "conventional aug": (_conv_fit, _conv_aug, False),          # (fit, augment, plausibility filter?)
    "static C3A (drift swap)": (_c3a_fit, _c3a_aug, True),
    "cGAN plain": (*_gan("plain"), True),
    "cGAN routed": (*_gan("disent"), True),
}


CHECK_MODEL = {}   # generator name -> f(state, m) that extends (a copy of) the C3A check model in place


def check_model_for(name, state, m, tags=None):
    """C3A plausibility model to check this generator's runs with. Plug-ins that generate gas x heater-V
    pairs never recorded in training can extend the checks; they get a deep copy, so other arms'
    checks are unchanged."""
    f = CHECK_MODEL.get(name)
    if f is None:
        return m
    if tags is not None and hasattr(m, "mg") and all((t["gas"], int(t["v"])) in m.mg for t in tags):
        return m                                          # nothing new to add: skip the (large) copy
    import copy
    mc = copy.deepcopy(m)
    f(state, mc)                                          # extends mc in place
    return mc


def load_plugins(specs):
    """specs: list of 'parent_dir:module'. Missing plug-ins are skipped quietly. Returns names added."""
    added = []
    for spec in specs:
        d, mod = spec.rsplit(":", 1)
        if not os.path.exists(os.path.join(d, mod)):
            continue
        if d not in sys.path:
            sys.path.insert(0, d)
        M = importlib.import_module(mod)
        arms = getattr(M, "ARMS", None) or {"resp": dict(fit=M.fit_generator, augment=M.augment)}
        ext = getattr(M, "extend_check_model", None)   # optional: add checks for gas x V pairs never recorded
        for short, fa in arms.items():
            name = f"plugin {short}"
            f_fit, f_aug = fa["fit"], fa["augment"]
            GENERATORS[name] = ((lambda c, s, f=f_fit: f(c.runs_train, s)),
                                (lambda st, c, k, s, f=f_aug: f(st, k, s)), True)
            if ext is not None:
                CHECK_MODEL[name] = ext
            added.append(name)
    return added
