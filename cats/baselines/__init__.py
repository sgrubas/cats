"""Baseline detectors and denoisers to compare CATS with: STA/LTA, PSD, bandpass, deep pickers (the
`[deep]` extra), sparse Gabor (the `[sparse]` extra)."""

from .stalta import *
from .psd import *
from .bandpass import *
