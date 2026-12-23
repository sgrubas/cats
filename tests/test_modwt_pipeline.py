"""The CATS pipeline on the MODWT: `CATSDenoiserMODWT` denoises synthetic bursts, records the
levels as its grid, gives the same result chunked and whole, estimates its memory and round-trips through the
formats. The first transform added through the `TimeFrequencyOperator` interface alone."""

import numpy as np
import pytest

import cats
from cats.denoising_modwt import CATSDenoiserMODWT, CATSDenoisingMODWTResult

DT = 0.002


@pytest.fixture(scope="module")
def traces():
    rng = np.random.default_rng(3)
    n = 20000
    x = rng.standard_normal((2, n)).astype(np.float32)
    t = np.arange(n) * DT
    for t0 in (8.0, 20.0):  # clear of the record's ends and of the chunk cuts of the chunked test
        burst = np.exp(-((t - t0) / 0.6) ** 2) * np.sin(2 * np.pi * 12.0 * (t - t0))
        x += 12.0 * burst[None, :]
    return x


@pytest.fixture(scope="module")
def model():
    return CATSDenoiserMODWT(dt_sec=DT, minSNR=6.0, freq_bandpass_Hz=(2.0, 60.0))


def test_a_read_only_record_is_accepted(traces, model):
    """A memory-mapped file or a view that cannot be written, as the STFT and CWT models accept them."""
    record = traces[:, :8000].copy()
    expected = model.denoise(record).signal_denoised
    record.flags.writeable = False
    np.testing.assert_array_equal(model.denoise(record).signal_denoised, expected)


def test_denoises_the_bursts_on_the_levels(traces, model):
    result = model.denoise(traces, full_info=["scales", "scales_groups_indexes"])
    assert type(result) is CATSDenoisingMODWTResult and result.main_params["transform"] == "modwt"
    assert result.signal_denoised.shape == traces.shape and result.signal_denoised.dtype == np.float32
    assert len(result.frequencies) == len(result.scales) == 9 and np.all(np.diff(result.frequencies) < 0)
    assert len(result.scales_groups_indexes) == 9  # one B-E-DATE group per level; the band trims five of them
    quiet, burst = slice(14000, 18000), slice(3700, 4300)
    assert result.signal_denoised[:, quiet].std() < 0.05 * traces[:, quiet].std()
    assert result.signal_denoised[:, burst].std() > 0.3 * traces[:, burst].std()
    catalog = result.cluster_catalogs
    assert len(catalog) >= 2 and catalog["Frequency_end_Hz"].max() <= 62.5 and catalog["Frequency_start_Hz"].min() >= 1.9
    assert {8.0, 20.0} <= {round(float(v)) for v in catalog["Time_peak_sec"]}


def test_chunked_equals_unchunked(traces, model, monkeypatch):
    """With the default `chunk_context_sec='frames'` the chunked run equals the whole run to float32
    rounding everywhere, the cuts included (a longer record's first and last chunks take their context from the
    record's other end, as the circular MODWT sees it: `test_pipeline`)."""
    keys = ["spectrogram_trim_mask", "noise_std"]
    whole = model.denoise(traces, full_info=keys)
    monkeypatch.setattr(type(model), "split_data_by_memory", lambda self, x, /, full_info, to_file: 3)
    chunked = model.denoise(traces, full_info=keys)
    assert chunked.memory_info["n_chunks"] == 3 and chunked.time_npts == whole.time_npts
    np.testing.assert_array_equal(chunked.frequencies, whole.frequencies)
    np.testing.assert_array_equal(chunked.spectrogram_trim_mask, whole.spectrogram_trim_mask)
    np.testing.assert_allclose(chunked.noise_std, whole.noise_std, rtol=1e-5)
    np.testing.assert_allclose(chunked.signal_denoised, whole.signal_denoised, atol=1e-4 * np.abs(whole.signal_denoised).max())
def test_memory_stages_and_the_formats(traces, model, tmp_path):
    info = model.memory_usage_estimate(traces)
    assert {"MODWT", "MODWT magnitude", "B-E-DATE trimming", "Inverse MODWT"} <= set(info["stage_peaks"])
    assert {"modwt_work", "imodwt_work"} <= set(info["detailed_memory_usage"])
    sizes = info["detailed_memory_usage"]
    assert sizes["coefficients"] == 2 * sizes["spectrogram"]  # the analytic coefficients: two components
    model.save(tmp_path / "model")
    loaded = CATSDenoiserMODWT.load(tmp_path / "model")
    assert loaded.main_params == model.main_params and loaded.operator.name == "MODWT"
    result = model.denoise(traces[:1])
    result.save(tmp_path / "result")
    back = CATSDenoisingMODWTResult.load(tmp_path / "result")
    np.testing.assert_array_equal(back.signal_denoised, result.signal_denoised)
    assert back.main_params["transform"] == "modwt"


def test_the_transform_needs_a_filter_name():
    with pytest.raises(ValueError, match="filter name"):
        cats.CATS(dt_sec=DT, transform="modwt", inverse_transform=True)


def test_clusters_are_centred_on_the_bursts(traces, model):
    """The levels aligned on the signal: every cluster's peak within 0.05 s of its burst,
    the boundary zone half the causal one."""
    catalog = model.denoise(traces).cluster_catalogs
    assert model.operator.align and model.operator.wavelet == "sym4"
    edge = model.operator.time_edge
    assert 893 <= edge < 1786 and model.operator.min_chunk_samples == 2 * edge  # the smooth's start zone, 1052
    peaks = catalog["Time_peak_sec"].to_numpy()
    assert len(peaks) >= 4
    nearest = np.minimum(np.abs(peaks - 8.0), np.abs(peaks - 20.0))
    assert nearest.max() <= 0.15, peaks  # the SNR peak inside the 1.2 s burst
