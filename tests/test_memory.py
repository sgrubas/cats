"""Memory estimate and limiting: the estimate against the measured peak of the process.

The peak is the resident set of the process sampled every 2 ms around a call, minus the baseline
after garbage collection. Estimates below `MIN_ASSERTED_BYTES` are not asserted against the peak:
allocator noise of a few tens of MB would decide the outcome.
"""

import gc
import sys
import threading
import time

import numpy as np
import psutil
import pytest

import cats
from cats.baseclass import CATSBase
from cats.common.noise import powerlaw_psd_gaussian

pytestmark = pytest.mark.measured

GB = 1024 ** 3
MIN_ASSERTED_BYTES = 0.15 * GB
# Accepted band of measured peak / estimate. The upper bound is the
# settled tolerance and holds on every platform. The lower bound (an estimate that is too
# conservative is a defect too) is checked on Windows only, whose heap keeps freed large blocks
# resident so the peak is the sum of the arrays alive at once (measured 0.90 to
# 0.96); glibc on Linux unmaps freed arrays immediately and the same runs
# measured 0.57 to 0.77, below any meaningful floor.
LOW, HIGH = 0.8, 1.25
CHECK_LOWER_BOUND = sys.platform == "win32"


def peak_rss(fn):
    """Peak resident-set increase (bytes) during `fn()`."""
    process = psutil.Process()
    gc.collect()
    stop = False
    base = process.memory_info().rss
    peak = [base]

    def sampler():
        while not stop:
            peak[0] = max(peak[0], process.memory_info().rss)
            time.sleep(0.002)

    thread = threading.Thread(target=sampler, daemon=True)
    thread.start()
    out = fn()
    stop = True
    thread.join()
    del out
    gc.collect()
    return peak[0] - base


def synthetic_minutes(minutes, n_traces=10, fs=500.0, seed=0):
    """Pink noise with a few Ricker events, float32 `(n_traces, N)`."""
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 * fs)
    x = powerlaw_psd_gaussian(1.0, (n_traces, n), rng=rng).astype(np.float32)
    t = np.arange(0.0, 1.0, 1.0 / fs)
    for onset in np.linspace(10.0, minutes * 60 - 10.0, 6):
        f0 = rng.uniform(5.0, 40.0)
        a = (np.pi * f0 * (t - 0.5)) ** 2
        wavelet = ((1 - 2 * a) * np.exp(-a) * np.hanning(len(t))).astype(np.float32)
        i0 = int(onset * fs)
        x[:, i0:i0 + len(t)] += 10.0 * x.std() * wavelet
    return x, 1.0 / fs


@pytest.fixture(scope="module")
def sample():
    data = cats.import_sample_data()
    return data["data"], float(data["dt"])


@pytest.fixture(scope="module")
def synthetic():
    return synthetic_minutes(5.0)


def check_band(model, method, x, full_info):
    info = model.memory_usage_estimate(x, full_info=full_info)
    estimate = max(info["min_required"], info["required_by_info"])
    getattr(model, method)(x, verbose=False, full_info=full_info)  # warm-up: numba, FFT plans, allocator
    peak = peak_rss(lambda: getattr(model, method)(x, verbose=False, full_info=full_info))
    ratio = peak / estimate
    print(f"{model.name} {method} full_info={full_info}: estimate {estimate / GB:.3f} GB, peak {peak / GB:.3f} GB, ratio {ratio:.2f}")
    if estimate >= MIN_ASSERTED_BYTES:
        assert ratio <= HIGH, f"measured peak / estimate {ratio:.2f} above {HIGH}: the estimate is too low"
        if CHECK_LOWER_BOUND:
            assert ratio >= LOW, f"measured peak / estimate {ratio:.2f} below {LOW}: the estimate is too conservative"
    return info


@pytest.mark.parametrize("mode, method", [("detector", "detect"), ("denoiser", "denoise")])
@pytest.mark.parametrize("full_info", [False, True])
def test_estimate_matches_measured_peak_sample(sample, mode, method, full_info):
    x, dt = sample
    check_band(cats.load_pretuned_CATS(mode, dt_sec=dt), method, x, full_info)


@pytest.mark.parametrize("mode, method", [("detector", "detect"), ("denoiser", "denoise")])
def test_estimate_matches_measured_peak_synthetic(synthetic, mode, method):
    x, dt = synthetic
    check_band(cats.load_pretuned_CATS(mode, dt_sec=dt), method, x, False)


def test_estimate_matches_measured_peak_cwt(sample):
    x, dt = sample
    check_band(cats.load_pretuned_CATS("denoiser", time_frequency_base="CWT", dt_sec=dt), "denoise", x[:, 0, :], False)


def test_forced_limit_is_respected(synthetic):
    x, dt = synthetic
    model = cats.load_pretuned_CATS("denoiser", dt_sec=dt)
    info = model.memory_usage_estimate(x, full_info=False)
    # a limit that three chunks without context would meet: budget share x
    # limit = fixed + variable / 3; the context on both sides of every chunk asks for more
    limit = int((info["fixed"] + info["variable"] / 3) / CATSBase.CHUNK_BUDGET_SHARE) + 1
    model.denoise(x, verbose=False)
    try:
        cats.set_max_memory_for_cats(limit)
        n_chunks = model.split_data_by_memory(x, full_info=False, to_file=False)
        assert n_chunks >= 3
        peak = peak_rss(lambda: model.denoise(x, verbose=False))
        result = model.denoise(x, verbose=False)
    finally:
        cats.set_max_memory_for_cats(-1)
    print(f"forced limit {limit / GB:.3f} GB -> {n_chunks} chunks, peak {peak / GB:.3f} GB, ratio {peak / limit:.2f}")
    assert peak <= HIGH * limit
    assert result.memory_info["n_chunks"] == n_chunks and result.memory_info["budget_bytes"] == limit


def test_required_by_info_counts_signal_once(sample):
    x, dt = sample
    model = cats.load_pretuned_CATS("detector", dt_sec=dt)
    info = model.memory_usage_estimate(x, full_info=True)
    sizes = info["detailed_memory_usage"]
    base = sizes["signal"] + sizes["frequencies"] + sizes["time_frames"]
    assert info["required_by_info"] == pytest.approx(base + info["kept"])
    assert info["required_by_info"] <= info["max_required"]
    assert info["fixed"] == pytest.approx(base + 2 * info["kept"])
    assert info["variable"] == pytest.approx(info["min_required"] - base)


def test_memory_chunks_arithmetic():
    share = CATSBase.CHUNK_BUDGET_SHARE
    info = {"available_for_cats": 10.0 / share, "required_by_info": 3.0, "kept": 2.0, "fixed": 5.0, "variable": 4.0}
    assert CATSBase.memory_chunks(info, to_file=False) == 1  # 5 + 4 fits in the planned 10
    info["variable"] = 12.0
    assert CATSBase.memory_chunks(info, to_file=False) == 3  # ceil(12 / (10 - 5))
    assert CATSBase.memory_chunks(info, to_file=True) == 2  # only the base (1.0) is fixed: ceil(12 / 9)
    with pytest.raises(MemoryError):
        CATSBase.memory_chunks(info, to_file=False, n_samples=1000, min_chunk_samples=400)  # 3 chunks need 1200 samples
    info["fixed"] = 11.0
    with pytest.raises(MemoryError):
        CATSBase.memory_chunks(info, to_file=False)


def test_results_record_memory(sample, tmp_path):
    x, dt = sample
    model = cats.load_pretuned_CATS("detector", dt_sec=dt)
    result = model.detect(x[..., :20000], verbose=False)
    record = result.memory_info
    assert record["n_chunks"] == 1 and record["budget_bytes"] > 0
    assert record["per_chunk_estimate"] == pytest.approx(record["fixed"] + record["variable"])
    assert set(record["stage_peaks"]) >= {"STFT", "B-E-DATE trimming", "Clustering", "Cluster catalog"}
    model.detect_to_file(x[..., :20000], tmp_path / "result", verbose=False)
    saved = [p for p in tmp_path.iterdir() if p.is_file()]
    assert len(saved) == 1 and saved[0].name == "result.npz"
    loaded = cats.CATSDetectionResult.load(saved[0])
    assert loaded.memory_info["n_chunks"] == 1


def test_estimate_matches_measured_peak_modwt(sample):
    """The MODWT pipeline: real coefficients, one level per row, the kernels' smooth buffers."""
    x, dt = sample
    check_band(cats.CATSDenoiserMODWT(dt_sec=dt, freq_bandpass_Hz=(2.0, 60.0)), "denoise", x[:, 0, :], False)
