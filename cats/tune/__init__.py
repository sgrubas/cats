"""Parameter tuning of the CATS models with Optuna: the scoring classes and the trace augmentation."""

from .tuners import BaseScoring, DenoiserScoring, DetectorScoring
from .utils import TraceAugmenter
