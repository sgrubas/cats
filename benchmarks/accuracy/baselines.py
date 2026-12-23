"""The methods of the accuracy benchmark: CATS as shipped, and the baselines of `cats.baselines`
with their parameters calibrated on a separate stream.

Detectors are calibrated by the F1 score of `score.detection_scores` (tolerance 1.0 s), denoisers by
the median signal-to-residual gain of `score.denoising_scores`, over small grids. `fixed_settings`
gives textbook values for quick runs without calibration.
"""

import itertools

import numpy as np

import cats
from cats.pipeline import CATSBase
from cats.baselines import BandpassDenoiser, PSDDenoiser, PSDDetector, STALTADetector

from score import denoising_scores, detection_scores

DURATION_SEC, SEPARATION_SEC = 0.2, 1.0  # minimum event duration and separation given to the baselines


def stalta(dt_sec, short_window_sec, long_window_sec, threshold):
    return STALTADetector(dt_sec=dt_sec, short_window_sec=short_window_sec, long_window_sec=long_window_sec,
                          threshold=threshold, min_duration_sec=DURATION_SEC, min_separation_sec=SEPARATION_SEC)


def psd_detector(dt_sec, threshold, stream):
    model = PSDDetector(dt_sec=dt_sec, threshold=threshold, min_duration_sec=DURATION_SEC,
                        min_separation_sec=SEPARATION_SEC, stft_window_sec=0.5)
    model.set_noise_model_by_intervals(stream.data, stream.noise_intervals_sec())
    return model


def psd_denoiser(dt_sec, threshold, stream):
    model = PSDDenoiser(dt_sec=dt_sec, threshold=threshold, min_duration_sec=DURATION_SEC,
                        min_separation_sec=SEPARATION_SEC, stft_window_sec=0.5)
    model.set_noise_model_by_intervals(stream.data, stream.noise_intervals_sec())
    return model


def bandpass(dt_sec, f1_Hz, f2_Hz):
    return BandpassDenoiser(dt_sec=dt_sec, f1_Hz=f1_Hz, f2_Hz=f2_Hz)


GRIDS = {
    "STA/LTA": {"short_window_sec": [0.2, 0.5, 1.0], "long_window_sec": [5.0, 10.0, 20.0], "threshold": [2.0, 3.0, 4.0, 6.0]},
    # the PSD threshold of 0.065 quoted in misc/psd.py gives no detection on these streams:
    # F1 0.04 at 0.2, 0.51 at 0.5, 0.45 at 1, 0.31 at 5 on the quick stream
    "PSD detector": {"threshold": [0.2, 0.35, 0.5, 0.75, 1.0, 2.0, 5.0]},
    "Bandpass": {"f1_Hz": [1.0, 2.0, 5.0], "f2_Hz": [20.0, 40.0, 60.0]},
    "PSD denoiser": {"threshold": [0.2, 0.5, 1.0, 2.0, 5.0]},
}
FIXED = {
    "STA/LTA": {"short_window_sec": 0.5, "long_window_sec": 10.0, "threshold": 3.0},
    "PSD detector": {"threshold": 0.5},
    "Bandpass": {"f1_Hz": 2.0, "f2_Hz": 40.0},
    "PSD denoiser": {"threshold": 0.5},
}


def build(name, params, stream):
    dt = stream.dt_sec
    if name == "STA/LTA":
        return stalta(dt, **params)
    if name == "PSD detector":
        return psd_detector(dt, params["threshold"], stream)
    if name == "PSD denoiser":
        return psd_denoiser(dt, params["threshold"], stream)
    if name == "Bandpass":
        return bandpass(dt, **params)
    raise KeyError(name)


def _input(model, stream):
    # the pretuned CATS models expect (component, station, time) and aggregate the clustering over the
    # component axis (axis 0, as the sample data); every trace of the stream is a station with one component
    return stream.data[None, :, :] if isinstance(model, CATSBase) else stream.data


def run_detector(model, stream):
    return model.detect(_input(model, stream), verbose=False, full_info=False)


def run_denoiser(model, stream):
    return model.denoise(_input(model, stream), verbose=False)


def calibrate(name, stream, tolerance_sec=1.0):
    """Best grid point of `GRIDS[name]` on `stream`; returns `(params, score)`."""
    grid = GRIDS[name]
    keys = list(grid)
    best, best_score = None, -np.inf
    for values in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, values))
        try:
            model = build(name, params, stream)
            if name in ("STA/LTA", "PSD detector"):
                _, summary, _ = detection_scores(run_detector(model, stream), stream, tolerance_sec)
                score = summary["f1"]
            else:
                _, summary, _ = denoising_scores(run_denoiser(model, stream), stream)
                score = summary["gain_db"]
        except Exception as error:  # a grid point the method cannot run; the calibration goes on
            print(f"  {name} {params}: {type(error).__name__}: {error}")
            continue
        if score > best_score:
            best, best_score = params, score
    return best, best_score


def cats_detector(stream):
    return cats.load_pretuned_CATS("detector", dt_sec=stream.dt_sec)


def cats_denoiser(stream):
    return cats.load_pretuned_CATS("denoiser", dt_sec=stream.dt_sec)
