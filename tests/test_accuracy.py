"""Accuracy of the pretuned CATS models against the ground truth of a synthetic stream.

The floors come from a run of the suite `benchmarks/accuracy`: on the 6-minute, 20-event stream with seed 0 the detector reached recall 0.67 for
arrivals with SNR >= 10 and 0.12 below SNR 3 with precision 0.96, and the denoiser a median gain
of 15.6 dB with a correlation of 0.83. The floors leave room for one more missed event; a drop below them means a
change in the pipeline, not noise (the stream is deterministic).
"""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "benchmarks" / "accuracy"))

from baselines import cats_denoiser, cats_detector, run_denoiser, run_detector  # noqa: E402
from generate import make_stream  # noqa: E402
from score import denoising_scores, detection_scores  # noqa: E402

pytestmark = pytest.mark.accuracy

RECALL_HIGH_SNR_FLOOR = 0.5   # measured 0.67
GAIN_DB_FLOOR = 6.0           # measured 15.6 dB
CORRELATION_FLOOR = 0.6       # measured 0.83


@pytest.fixture(scope="module")
def stream():
    return make_stream(duration_sec=360.0, n_events=20, seed=0)


def test_detector_recall_and_precision(stream):
    result = run_detector(cats_detector(stream), stream)
    per_bin, summary, table = detection_scores(result, stream)
    high = table[table["snr"] >= 10.0]["detected"].mean()
    low = table[table["snr"] < 3.0]["detected"].mean()
    print(f"recall SNR >= 10: {high:.2f}, SNR < 3: {low:.2f}, precision {summary['precision']:.2f}")
    assert high >= RECALL_HIGH_SNR_FLOOR
    assert high > low
    assert summary["precision"] >= 0.8


def test_denoiser_gain_and_correlation(stream):
    result = run_denoiser(cats_denoiser(stream), stream)
    per_bin, summary, table = denoising_scores(result, stream)
    print(f"gain {summary['gain_db']:.1f} dB, correlation {summary['correlation']:.2f}")
    assert summary["gain_db"] >= GAIN_DB_FLOOR
    assert summary["correlation"] >= CORRELATION_FLOOR
    assert (per_bin["gain_db"] > 0).all()
