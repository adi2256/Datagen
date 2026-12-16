"""C3A prototype: condition-aware synthetic gas sensor sequences."""
from .data import load_windows, SENSORS
from .model import fit_model, C3AModel
from .generate import Condition, generate, generate_batch, counterfactuals
from .checks import check_sequence, check_batch
