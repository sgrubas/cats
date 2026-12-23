"""Lean results: what a result holds by default, on request, and how an empty field answers."""

import numpy as np
import pandas as pd
import pytest

import cats
from cats.baseclass import MissingIntermediateError
from tests.regression_utils import load_model

INTERMEDIATES = ["spectrogram", "spectrogram_SNR", "spectrogram_event_ID", "spectrogram_trim_mask_aggr",
                 "spectrogram_cluster_ID", "spectrogram_trim_mask", "coefficients", "signal"]


@pytest.fixture(scope="module")
def sample():
    data = cats.import_sample_data()
    return data["data"][..., :30000], float(data["dt"])


def models(dt):
    return [("detector", load_model("detector", dt), "detect", lambda x: x),
            ("denoiser", load_model("denoiser", dt), "denoise", lambda x: x),
            ("cwt", load_model("denoiser", dt, base="CWT"), "denoise", lambda x: x[:, 0, :])]


@pytest.mark.parametrize("which", ["detector", "denoiser", "cwt"])
def test_default_result_holds_deliverables_only(sample, which):
    x, dt = sample
    name, model, method, take = next(m for m in models(dt) if m[0] == which)
    result = getattr(model, method)(take(x), verbose=False)
    for key in INTERMEDIATES:
        assert not result.is_available(key), key
        with pytest.raises(MissingIntermediateError, match=f"`{key}` is empty.*full_info=\\['{key}'\\]"):
            getattr(result, key)
        assert getattr(result, key, None) is None
    assert result.is_available("cluster_catalogs") and result.is_available("noise_std")
    held = set(result.available())
    assert held >= {"cluster_catalogs", "noise_std", "noise_threshold_conversion"}
    assert not held & set(INTERMEDIATES)
    if which == "detector":
        assert {"detected_intervals", "picked_features"} <= held
    else:
        assert "signal_denoised" in held
    arrays_bytes = sum(v.nbytes for v in vars(result).values() if isinstance(v, np.ndarray))
    assert arrays_bytes < 1e6 if which == "detector" else arrays_bytes < 2 * take(x).nbytes + 1e6


@pytest.mark.parametrize("which", ["detector", "denoiser", "cwt"])
def test_catalog_is_the_same_with_and_without_intermediates(sample, which):
    x, dt = sample
    name, model, method, take = next(m for m in models(dt) if m[0] == which)
    lean = getattr(model, method)(take(x), verbose=False)
    full = getattr(model, method)(take(x), verbose=False, full_info=True)
    pd.testing.assert_frame_equal(lean.cluster_catalogs, full.cluster_catalogs)
    if which == "detector":
        for ind in np.ndindex(full.detected_intervals.shape):
            assert np.array_equal(lean.detected_intervals[ind], full.detected_intervals[ind])
    else:
        assert np.array_equal(lean.signal_denoised, full.signal_denoised)
    assert all(full.is_available(key) for key in INTERMEDIATES if key != "coefficients" or which != "detector")


def test_requested_intermediate_is_kept(sample):
    x, dt = sample
    result = load_model("detector", dt).detect(x, verbose=False, full_info=["spectrogram_SNR"])
    assert result.is_available("spectrogram_SNR") and result.spectrogram_SNR.shape[-2:] == result.spectrogram_SNR.shape[-2:]
    assert not result.is_available("spectrogram")


def test_plot_set_and_plotting(sample):
    hv = pytest.importorskip("holoviews")
    x, dt = sample
    result = load_model("detector", dt).detect(x, verbose=False, full_info="plot")
    for key in ("signal", "spectrogram", "spectrogram_SNR", "spectrogram_trim_mask", "spectrogram_cluster_ID"):
        assert result.is_available(key), key
    assert isinstance(result.plot(ind=(0, 0)), hv.Layout)


def test_chunked_default_result_concatenates(sample, monkeypatch):
    x, dt = sample
    detector = load_model("detector", dt)
    monkeypatch.setattr(type(detector), "split_data_by_memory", lambda self, x, /, full_info, to_file: 2)
    result = detector.detect(x, verbose=False)
    assert result.time_npts == x.shape[-1] and result.memory_info["n_chunks"] == 2
    assert not result.is_available("spectrogram")


def test_old_style_none_checks_still_work(sample):
    x, dt = sample
    result = load_model("detector", dt).detect(x, verbose=False)
    assert not hasattr(result, "spectrogram")
    assert getattr(result, "spectrogram", None) is None
    assert result.memory_info is not None and result.stats is None  # fields outside the intermediates behave as before


def test_save_with_stats_on_an_obspy_result(sample, tmp_path):
    """`save(stats=...)` on a result read from an obspy stream (an object array of `Stats`, one per
    trace) merges the given values into every trace's stats."""
    obspy = pytest.importorskip("obspy")
    x, dt = sample
    stream = obspy.Stream([obspy.Trace(np.asarray(x)[0, c, :20000].astype(np.float32),
                                       header={"delta": dt, "network": "XX", "station": "STA", "channel": ch})
                           for c, ch in enumerate(("EHZ", "EHN", "EHE"))])
    result = load_model("detector", dt).detect(stream, verbose=False)
    assert result.stats is not None and np.asarray(result.stats, dtype=object).size == 3
    result.save(tmp_path / "with_stats", stats={"network": "YY"})
    assert all(s.network == "YY" and s.station == "STA" for s in np.asarray(result.stats, dtype=object).ravel())
    loaded = type(result).load(tmp_path / "with_stats.npz")
    assert loaded.cluster_catalogs.shape == result.cluster_catalogs.shape
