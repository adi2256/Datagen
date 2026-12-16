"""Evaluation splits. Uses the shared splits module when another part of the project provides one,
so all arms are scored on exactly the same leave-conditions-out folds.

Looked up in order: c3a.splits.get_splits(meta), experiments/splits.py get_splits(meta).
Fallback: the splits of experiments/run_experiment.py (leave-one-location-out + time block).
Each split is (name, train_mask, test_mask) over rows of runs.meta.
"""
import importlib, importlib.util, os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _shared():
    try:
        mod = importlib.import_module("c3a.splits")
        if hasattr(mod, "get_splits"):
            return mod.get_splits, "c3a.splits"
    except ImportError:
        pass
    p = os.path.join(ROOT, "experiments", "splits.py")
    if os.path.exists(p):
        spec = importlib.util.spec_from_file_location("shared_splits", p)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        if hasattr(mod, "get_splits"):
            return mod.get_splits, "experiments/splits.py"
    return None, None


def default_splits(meta):
    out = []
    for loc in sorted(meta["loc"].unique()):
        te = (meta["loc"] == loc).values
        out.append((f"leave-{loc}-out", ~te, te))
    tb = ((meta.date >= "2011-05-30") & (meta.date <= "2011-06-13")).values
    out.append(("time-block (30 May-13 Jun 2011)", ~tb, tb))
    return out


def get_splits(meta, use_shared=True):
    fn, src = _shared() if use_shared else (None, None)
    if fn is not None:
        sp = [(n, np.asarray(a, bool), np.asarray(b, bool)) for n, a, b in fn(meta)]
        return sp, src
    return default_splits(meta), "default (run_experiment.py)"
