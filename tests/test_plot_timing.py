"""Measured tier: render times of the default `figure()` on the sample.

The floors are twice the times measured on a laptop: `figure()` 0.37 s plus 0.80 s for the PNG.
"""

import io
import time

import pytest

matplotlib = pytest.importorskip("matplotlib")  # the core install has no plotting extras
matplotlib.use("Agg")

import cats
from tests.regression_utils import load_model

pytest.importorskip("holoviews")
pytestmark = pytest.mark.measured


@pytest.fixture(scope="module")
def detection():
    sample = cats.import_sample_data()
    dt = float(sample["dt"])
    return load_model("detector", dt).detect(sample["data"], verbose=False, full_info="plot")


def best_of(fn, repeats=3):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def test_figure_of_the_sample_under_one_second_and_png_under_two(detection):
    import matplotlib.pyplot as plt
    seconds = best_of(lambda: plt.close(detection.figure(ind=(0, 0))))
    fig = detection.figure(ind=(0, 0))
    t0 = time.perf_counter()
    fig.savefig(io.BytesIO(), format="png", dpi=80)
    png_seconds = time.perf_counter() - t0
    plt.close(fig)
    print(f"\nfigure(): {seconds:.2f} s, PNG: {png_seconds:.2f} s")
    assert seconds < 1.0 and png_seconds < 2.0
