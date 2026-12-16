"""C3A adaptive: detector-guided counterfactual augmentation on top of the static C3A generator (../c3a)."""
from .loop import adaptive_augment, AdaptiveConfig, condition_cells
from .splits import get_splits
