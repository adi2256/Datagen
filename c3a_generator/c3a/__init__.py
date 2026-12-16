"""C3A: condition-aware, counterfactual augmentation for MOX gas sensor runs (UCI 251 wind tunnel)."""
from .data import load, Runs
from .model import fit, C3AModel
from .generate import Condition, generate, counterfactual_batch
from .checks import check_run, check_report
