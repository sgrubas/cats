"""Metrics of detection and denoising quality: binary scores on picks and intervals, norm-based errors."""

from .binary import (binary_crossentropy, f_beta_raw, f_beta, f_beta_on_picks, recall_precision_picks,
                     binary_metric_func, recall_precision_binary)
from .linalg import (calculate_metric, linalg_metric_func, error_linalg_norm,
                     accuracy_exp_linalg_norm, find_word_starting_with)
