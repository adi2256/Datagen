"""Response arm for C3A: models how each gas moves each sensor (see model.py)."""
import os, sys
_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)            # so `import c3a` works from anywhere
from .model import fit_generator, RespGen
from .augment import augment, make_one
from .checks import extend_check_model, safe_keep

# Arms for the shared evaluation harness: name -> dict(fit=callable(runs_train, seed), augment=callable(gen, k, seed))
def _arm(**kw):
    return dict(fit=lambda runs, seed: fit_generator(runs, seed),
                augment=lambda gen, k=2, seed=0: augment(gen, k=k, seed=seed, **kw))

ARMS = {
    "resp": _arm(ops=("drift", "where", "state", "conv")),          # main arm: all four changes
    "resp_where": _arm(ops=("drift", "where", "conv")),             # ablation: no sensor-state change
    "resp_state": _arm(ops=("drift", "state", "conv")),             # ablation: no change of place
    "resp_driftconv": _arm(ops=("drift", "conv")),                  # ablation: no response model at all
    "resp_v": _arm(ops=("drift", "where", "state", "conv", "volt")),  # + heater-voltage transfer
}
# For "resp_v" the harness should call extend_check_model(gen, c3a_model) once before the plausibility
# checks; otherwise runs at never-recorded gas x voltage pairs fail the check (KeyError) and are dropped.
