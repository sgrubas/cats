"""Numerical regression tests for cats against stored references (tests/reference/).

Tolerance tiers (see tests/regression_utils.py): A exact integers; B grid-aligned quantities,
rtol 1e-6; C float32-derived values, rtol 1e-4; D higher moments and entropies, rtol 1e-3.
"""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import cats
from cats.stages.phaseseparation import TopoPhaseSeparator1D, TopoPhaseSeparator2D
from tests.regression_utils import (RTOL, WINDOW_TRACES, block_rms, catalog_table, column_tier,
                                    intervals_table, load_model, picks_table)

pytestmark = pytest.mark.regression


def assert_close(actual, expected, tier, what):
    actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape, f"{what}: shape {actual.shape} vs {expected.shape}"
    if tier == "A":
        assert np.array_equal(actual, expected), f"{what}: tier A mismatch"
    else:
        assert np.allclose(actual, expected, rtol=RTOL[tier], atol=0.0, equal_nan=True), \
            f"{what}: tier {tier} mismatch, max rel diff " \
            f"{np.nanmax(np.abs(actual - expected) / np.maximum(np.abs(expected), 1e-300)):.3e}"


# ----------------------------------------------------------------------------- detector references
def test_reference_inputs_unchanged(reference, sample, dt_sec):
    meta = reference["meta"]
    assert list(sample["data"].shape) == meta["data_shape"]
    assert dt_sec == meta["dt_sec"]


def test_detector_intervals_and_picks(detection, reference, dt_sec):
    got, ref = intervals_table(detection), reference["intervals"]
    assert list(got["ind"]) == list(ref["ind"]) and list(got["k"]) == list(ref["k"])  # counts per trace (A)
    for col in ("start_sec", "end_sec"):
        assert_close(np.rint(got[col] / dt_sec), np.rint(ref[col] / dt_sec), "A", f"intervals {col} in samples")
    got, ref = picks_table(detection), reference["picks"]
    assert list(got["ind"]) == list(ref["ind"]) and list(got["k"]) == list(ref["k"])
    assert_close(np.rint(got["f0"] / dt_sec), np.rint(ref["f0"] / dt_sec), "A", "pick time in samples")
    for col in [c for c in ref.columns if c.startswith("f") and c != "f0"]:
        assert_close(got[col], ref[col], "C", f"pick feature {col}")


def test_detector_cluster_catalog(detection, reference):
    got, ref = catalog_table(detection.cluster_catalogs), reference["catalog"]
    assert list(got.columns) == list(ref.columns)
    assert len(got) == len(ref)
    assert list(detection.history.history) == reference["meta"]["stages"]
    for col in ref.columns:
        assert_close(got[col].to_numpy(), ref[col].to_numpy(), column_tier(col), f"catalog column {col}")


@pytest.mark.parametrize("name, separator_class", [("2d", TopoPhaseSeparator2D), ("1d", TopoPhaseSeparator1D)])
def test_phase_separated_catalogs(sample, dt_sec, reference, name, separator_class):
    """The detector with a topological separator on the first trace against the stored catalog."""
    separator = separator_class(dt_sec=dt_sec, on_distribution_name="spectrogram_SNR", infer_params_from_cats=True)
    result = load_model("detector", dt_sec, phase_separation=separator).detect(sample["data"][0, :1], verbose=False)
    got, ref = catalog_table(result.cluster_catalogs), reference[f"phases_{name}"]
    assert list(got.columns) == list(ref.columns) and len(got) == len(ref)
    for col in ref.columns:
        assert_close(got[col].to_numpy(), ref[col].to_numpy(), column_tier(col), f"phases {name} column {col}")


# ----------------------------------------------------------------------------- denoiser references
def test_denoiser_stft_windows(denoiser, sample, reference):
    denoised = denoiser.denoise(sample["data"], verbose=False).signal_denoised
    assert denoised.shape == sample["data"].shape
    atol = 1e-5 * float(np.abs(sample["data"]).max())
    ref = reference["denoiser"]
    for w, (a, b) in enumerate(reference["meta"]["windows_samples"]):
        got = np.stack([denoised[i, j, a:b] for i, j in WINDOW_TRACES])
        assert np.allclose(got, ref[f"stft_w{w}"], rtol=0.0, atol=atol), f"STFT denoiser window {w}"
    assert np.allclose(block_rms(denoised), ref["stft_block_rms"], rtol=RTOL["C"], atol=atol)


def test_denoiser_cwt_windows(denoiser_cwt, sample, reference):
    x = sample["data"][:, 0, :]
    denoised = denoiser_cwt.denoise(x, verbose=False).signal_denoised
    assert denoised.shape == x.shape
    atol = 1e-5 * float(np.abs(x).max())
    ref = reference["denoiser"]
    for w, (a, b) in enumerate(reference["meta"]["windows_samples"]):
        assert np.allclose(denoised[:, a:b], ref[f"cwt_w{w}"], rtol=0.0, atol=atol), f"CWT denoiser window {w}"
    assert np.allclose(block_rms(denoised), ref["cwt_block_rms"], rtol=RTOL["C"], atol=atol)


# ----------------------------------------------------------------------------- behaviours
def test_chunked_equals_unchunked(detector, detection, sample, dt_sec, monkeypatch):
    x = sample["data"]
    monkeypatch.setattr(type(detector), "split_data_by_memory", lambda self, x, /, full_info, to_file: 2)
    chunked = detector.detect(x, verbose=False, full_info=True)
    t_split = chunked.memory_info["chunk_context"]["cores"][1][0] * dt_sec  # the cut, at a frame boundary

    assert np.array_equal(chunked.signal, detection.signal)
    assert chunked.time_npts == detection.time_npts == x.shape[-1]
    frames = np.asarray(chunked.time_frames)  # the record's frames, whatever the chunks
    np.testing.assert_allclose(frames, np.asarray(detection.time_frames), atol=1e-9)
    assert np.all(np.diff(frames.ravel()) > 0), "time_frames must increase across the chunk boundary"

    hop_sec = detector.stft_hop_sec
    window_sec = detector.stft_window_len * dt_sec
    for ind in np.ndindex(detection.detected_intervals.shape):
        ref = np.asarray(detection.detected_intervals[ind]).reshape(-1, 2)
        got = np.asarray(chunked.detected_intervals[ind]).reshape(-1, 2)
        far = np.abs(ref - t_split).min(axis=1) > window_sec
        assert len(got) >= far.sum()
        for a, b in ref[far]:
            assert np.any((np.abs(got[:, 0] - a) <= hop_sec) & (np.abs(got[:, 1] - b) <= hop_sec)), \
                f"interval {(a, b)} of trace {ind} not reproduced within one hop by the chunked run"
    whole_rows = detection.cluster_catalogs
    crossing = (whole_rows["Time_start_sec"] - hop_sec <= t_split) & (t_split <= whole_rows["Time_end_sec"] + hop_sec)
    assert len(chunked.cluster_catalogs) == len(whole_rows) + crossing.sum()  # a crossing cluster is two rows


def test_memory_env_forces_chunks(detector, sample):
    x = sample["data"]
    info = detector.memory_usage_estimate(x, full_info=False)
    # a limit that holds the fixed part (input and results) but not the whole processing: two chunks
    limit = int((info["fixed"] + info["variable"] / 2) / type(detector).CHUNK_BUDGET_SHARE) + 1
    original = cats.get_max_memory_available_for_cats()
    try:
        cats.set_max_memory_for_cats(limit)
        assert detector.split_data_by_memory(x, full_info=False, to_file=False) >= 2  # the context adds a chunk
    finally:
        cats.set_max_memory_for_cats(int(original))
    assert detector.split_data_by_memory(x, full_info=False, to_file=False) == 1


def params_equal(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(params_equal(u, v) for u, v in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(params_equal(a[k], b[k]) for k in a)
    return a == b


def test_model_save_load(detector, tmp_path):
    assert detector.save(tmp_path / "detector").name == "detector.json"
    loaded = type(detector).load(tmp_path / "detector")  # the stem: .json is found
    got, ref = loaded.main_params, detector.main_params
    assert set(got) == set(ref)
    for key in ref:
        assert params_equal(got[key], ref[key]), key


def test_result_save_load(detection, tmp_path):
    assert detection.save(tmp_path / "result").name == "result.npz"
    loaded = type(detection).load(tmp_path / "result.npz")
    assert np.array_equal(loaded.signal, detection.signal)
    for ind in np.ndindex(detection.detected_intervals.shape):
        assert np.array_equal(loaded.detected_intervals[ind], detection.detected_intervals[ind])
    pd.testing.assert_frame_equal(loaded.cluster_catalogs, detection.cluster_catalogs)


def test_stream_input_matches_array(detector, sample, dt_sec):
    obspy = pytest.importorskip("obspy")
    x = sample["data"].reshape(-1, sample["data"].shape[-1])
    stream = cats.io.convert_dict_to_stream({"data": x, "stats": [obspy.core.trace.Stats({"delta": dt_sec})] * len(x)})
    from_array = detector.detect(x, verbose=False)
    from_stream = detector.detect(stream, verbose=False)
    assert detector.dt_sec == dt_sec
    assert from_stream.stats.shape == (len(x),)
    for ind in np.ndindex(from_array.detected_intervals.shape):
        assert np.array_equal(from_stream.detected_intervals[ind], from_array.detected_intervals[ind])
    pd.testing.assert_frame_equal(from_stream.cluster_catalogs, from_array.cluster_catalogs)


def test_params_round_trip_idempotent(detector, sample):
    once = type(detector)(**detector.main_params)
    twice = type(detector)(**once.main_params)
    assert len(once.resolved.cluster_catalogs_funcs) == len(twice.resolved.cluster_catalogs_funcs)
    assert once.resolved.cluster_feature_distributions == twice.resolved.cluster_feature_distributions
    assert set(once.main_params) == set(twice.main_params)
    x = sample["data"][..., :20000]
    a, b = once.detect(x, verbose=False), twice.detect(x, verbose=False)
    pd.testing.assert_frame_equal(a.cluster_catalogs, b.cluster_catalogs)


def test_validate_assignment_bounds(detector, dt_sec):
    import pydantic
    model = load_model("detector", dt_sec)
    with pytest.raises(pydantic.ValidationError):
        model.stft_overlap = 5.0


def test_update_cluster_id_option_persists(sample, dt_sec):
    model = load_model("detector", dt_sec, cluster_catalogs_opts={"update_cluster_ID": False})
    x = sample["data"][..., :20000]
    model.detect(x, verbose=False)
    assert model.cluster_catalogs_opts["update_cluster_ID"] is False
    model.detect(x, verbose=False)
    assert model.cluster_catalogs_opts["update_cluster_ID"] is False


def test_plot_construction(detection, reference, dt_sec):
    hv = pytest.importorskip("holoviews")
    a, b = reference["meta"]["windows_samples"][0]
    window_sec = (a * dt_sec, b * dt_sec)
    layout = detection.plot(ind=(0, 0), time_interval_sec=window_sec)
    assert isinstance(layout, hv.Layout) and len(layout) >= 4
    traces = detection.plot_traces(intervals=True)
    assert isinstance(traces, (hv.Layout, hv.Overlay, hv.Element))


def test_import_is_lazy():
    optional = ("holoviews", "bokeh", "obspy", "tqdm", "ssqueezepy", "cats.misc", "cats.baselines",
                "cats.tune", "cats.metrics")
    code = f"import sys, cats; print(*[m in sys.modules for m in {optional}])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=600)
    assert out.stdout.split()[-len(optional):] == ["False"] * len(optional), out.stdout
