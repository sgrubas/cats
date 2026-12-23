"""Extensive checks of the 'fft' STFT backend on synthetic signals.

Two kinds of evidence: parity with ssqueezepy (bit-identical forward, inverse to 1e-6 relative)
over windows, overlaps, FFT sizes, signal lengths from 1 sample to 2**20, batch shapes and long
multi-trace inputs; and analytic expectations that do not depend on any other library: exact
peak magnitudes and leakage of sinusoids, impulse coefficients equal to the window, frequency and
time axes, linearity, exact reconstruction for a sweep of lengths, and band-masked denoising.
"""

import numpy as np
import pytest

from cats.core.timefrequency import STFTOperator

DT = 0.001
WINDOWS = ["hann", "hamming", "blackman", "ones"]
OVERLAPS = [0.0, 0.5, 0.75, 0.9]


def operator(wtype="hann", window_sec=0.256, overlap=0.75, nfft=0, backend="fft", dtype="float32"):
    return STFTOperator(window_specs=(wtype, window_sec), overlap=overlap, dt_sec=DT, nfft=nfft,
                        backend=backend, dtype=dtype)


def pair(**kwargs):
    pytest.importorskip("ssqueezepy")
    return operator(backend="fft", **kwargs), operator(backend="ssqueezepy", **kwargs)


def signal_bank(n, seed=0):
    """Noise, sinusoid, chirp, impulses, trend and a DC offset: everything float32."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * DT
    sinus = 3.0 * np.cos(2 * np.pi * 125.0 * t)
    chirp = np.cos(2 * np.pi * (10.0 * t + 200.0 * t ** 2 / max(t[-1], DT)))
    impulses = np.zeros(n)
    impulses[::max(n // 7, 1)] = 5.0
    trend = 0.5 + 2.0 * t / max(t[-1], DT)
    noise = rng.standard_normal(n)
    return np.stack([noise, sinus + 0.1 * noise, chirp, impulses, trend]).astype(np.float32)


def assert_forward_identical(fft_op, ssq_op, x):
    a, b = fft_op.forward(x), ssq_op.forward(x)
    assert a.shape == b.shape and a.dtype == b.dtype == np.complex64
    assert np.array_equal(a, b), "forward transform differs from ssqueezepy"
    return a


def assert_inverse_close(fft_op, ssq_op, coefficients):
    a, b = fft_op.inverse(coefficients), ssq_op.inverse(coefficients)
    assert a.shape == b.shape and a.dtype == b.dtype
    scale = np.abs(b).max() or 1.0
    assert np.abs(a - b).max() <= 1e-6 * scale, "inverse transform differs from ssqueezepy beyond 1e-6"


# ---------------------------------------------------------------- parity with ssqueezepy
@pytest.mark.parity
@pytest.mark.parametrize("wtype", WINDOWS)
@pytest.mark.parametrize("overlap", OVERLAPS)
def test_parity_windows_and_overlaps(wtype, overlap):
    fft_op, ssq_op = pair(wtype=wtype, overlap=overlap)
    for x in (signal_bank(4097), signal_bank(20000, seed=1)[:2]):
        assert_inverse_close(fft_op, ssq_op, assert_forward_identical(fft_op, ssq_op, x))


@pytest.mark.parity
@pytest.mark.parametrize("window_sec, nfft", [(0.256, -1), (0.256, 1024), (0.255, 0), (0.255, -1), (0.1, 0), (0.037, 128)])
def test_parity_fft_sizes_and_odd_windows(window_sec, nfft):
    """Forward parity for every size; inverse parity for even windows, exact reconstruction for odd.

    ssqueezepy's inverse derives its window norm from the sample count instead of the frames it
    overlap-adds; with CATS's `inverse_time_samples` formula an odd window gives it one phantom
    frame, and its reconstruction is off by up to 27 % in the last window (measured: 2.7e-1 for
    255 samples, 5.1e-2 for 37). The 'fft' backend counts real frames and reconstructs exactly.
    """
    fft_op, ssq_op = pair(window_sec=window_sec, nfft=nfft)
    assert fft_op.nperseg == ssq_op.nperseg and fft_op.nfft == ssq_op.nfft and fft_op.hop == ssq_op.hop
    x = signal_bank(9001)
    n = x.shape[-1]
    coefficients = assert_forward_identical(fft_op, ssq_op, x)
    if fft_op.nperseg % 2 == 0:
        assert_inverse_close(fft_op, ssq_op, coefficients)
    else:
        ours, theirs = fft_op.inverse(coefficients), ssq_op.inverse(coefficients)
        scale = np.abs(x).max()
        assert np.abs(ours[..., :n] - x).max() <= 1e-6 * scale  # exact reconstruction
        assert np.abs(ours - theirs)[..., :n - fft_op.nfft].max() <= 1e-6 * scale  # identical away from the tail
        assert np.abs(theirs[..., :n] - x).max() > 1e-3 * scale  # the old backend's tail error


@pytest.mark.parity
@pytest.mark.parametrize("n", [1, 2, 3, 8, 100, 255, 256, 257, 511, 4097, 70000, 2 ** 20])
def test_parity_signal_lengths(n):
    fft_op, ssq_op = pair(nfft=-1)
    x = np.random.default_rng(n).standard_normal((2, n)).astype(np.float32)
    coefficients = assert_forward_identical(fft_op, ssq_op, x)
    assert coefficients.shape[-1] == (n - 1) // fft_op.hop + 1 == len(fft_op.forward_time_axis(n))
    assert_inverse_close(fft_op, ssq_op, coefficients)


@pytest.mark.parity
@pytest.mark.parametrize("shape", [(3000,), (1, 3000), (4, 3000), (2, 3, 3000), (2, 2, 2, 3000)])
def test_parity_batch_shapes(shape):
    fft_op, ssq_op = pair()
    x = np.random.default_rng(1).standard_normal(shape).astype(np.float32)
    coefficients = assert_forward_identical(fft_op, ssq_op, x)
    assert coefficients.shape[:-2] == x.shape[:-1]
    assert_inverse_close(fft_op, ssq_op, coefficients)


@pytest.mark.parity
def test_parity_float64_input_is_computed_in_float32():
    fft_op, ssq_op = pair()
    x = np.random.default_rng(2).standard_normal((2, 5000))
    assert_forward_identical(fft_op, ssq_op, x)


@pytest.mark.parity
def test_parity_long_multitrace():
    fft_op, ssq_op = pair()
    x = np.random.default_rng(3).standard_normal((8, 300_000)).astype(np.float32)
    assert_inverse_close(fft_op, ssq_op, assert_forward_identical(fft_op, ssq_op, x))


# ---------------------------------------------------------------- analytic expectations
def interior_frames(op, n):
    """Frames whose whole support lies inside the signal (no reflect-padded samples)."""
    left_pad = op.nfft - 1 - (op.nfft - 1) // 2
    return [k for k in range((n - 1) // op.hop + 1)
            if k * op.hop - left_pad >= 0 and k * op.hop - left_pad + op.nfft <= n]


def test_frequency_axis():
    op = operator(nfft=0)
    assert op.nfft == 256 and len(op.f) == op.nfft // 2 + 1
    assert np.allclose(op.f, np.arange(op.nfft // 2 + 1) * (1 / DT) / op.nfft)
    assert np.isclose(op.df, 1 / DT / op.nfft)


@pytest.mark.parametrize("amplitude", [1.0, 2.0, 1e-3, 1e3])
def test_sinusoid_rectangular_window(amplitude):
    op = operator("ones", nfft=0)
    k0 = 32
    t = np.arange(8192) * DT
    x = (amplitude * np.cos(2 * np.pi * k0 * op.df * t)).astype(np.float32)[None]  # integer cycles per frame
    magnitude = np.abs(op.forward(x)[0])[:, interior_frames(op, 8192)]
    expected = amplitude * op.nperseg / 2
    assert np.allclose(magnitude[k0], expected, rtol=1e-5)
    assert np.delete(magnitude, k0, axis=0).max() <= 1e-6 * expected  # no leakage


def test_sinusoid_hann_window():
    op = operator("hann", nfft=0)
    k0, amplitude = 32, 2.0
    t = np.arange(8192) * DT
    x = (amplitude * np.cos(2 * np.pi * k0 * op.df * t)).astype(np.float32)[None]
    magnitude = np.abs(op.forward(x)[0])[:, interior_frames(op, 8192)]
    peak = amplitude * op.window.sum() / 2
    assert np.allclose(magnitude[k0], peak, rtol=1e-5)
    assert np.allclose(magnitude[k0 - 1], peak / 2, rtol=1e-5)  # Hann kernel: (-1/4, 1/2, -1/4)
    assert np.allclose(magnitude[k0 + 1], peak / 2, rtol=1e-5)
    assert np.delete(magnitude, [k0 - 1, k0, k0 + 1], axis=0).max() <= 1e-6 * peak


def test_impulse_gives_window_samples_and_time_alignment():
    op = operator("hann", nfft=0)
    n, n0 = 12000, 5000
    x = np.zeros((1, n), np.float32)
    x[0, n0] = 1.0
    magnitude = np.abs(op.forward(x)[0])
    left_pad = op.nfft - 1 - (op.nfft - 1) // 2
    window = op.forw_kw["window"]
    checked = 0
    for k in range(magnitude.shape[-1]):
        offset = n0 - (k * op.hop - left_pad)
        if 0 <= offset < op.nfft:
            assert np.allclose(magnitude[:, k], window[offset], atol=1e-6)  # flat spectrum times the window
            checked += 1
        else:
            assert magnitude[:, k].max() == 0.0
    assert checked == int(np.ceil(op.nfft / op.hop))
    peak_frame = magnitude.sum(0).argmax()
    assert peak_frame == round(n0 / op.hop)
    assert np.isclose(op.forward_time_axis(n)[peak_frame], peak_frame * op.hop * DT)


def test_zero_and_constant_inputs():
    op = operator("ones", nfft=0)
    zeros = np.zeros((2, 3000), np.float32)
    assert not op.forward(zeros).any()
    assert not op.inverse(op.forward(zeros)).any()
    constant = np.full((1, 3000), 1.5, np.float32)
    magnitude = np.abs(op.forward(constant)[0])[:, interior_frames(op, 3000)]
    assert np.allclose(magnitude[0], 1.5 * op.nperseg, rtol=1e-6)
    assert magnitude[1:].max() <= 1e-6 * magnitude[0].min()


def test_linearity():
    op = operator()
    rng = np.random.default_rng(4)
    x, y = rng.standard_normal((2, 6000)).astype(np.float32), rng.standard_normal((2, 6000)).astype(np.float32)
    a, b = np.float32(0.7), np.float32(-1.3)
    combined = op.forward(a * x + b * y)
    separate = a * op.forward(x) + b * op.forward(y)
    assert np.abs(combined - separate).max() <= 1e-5 * np.abs(separate).max()


@pytest.mark.parametrize("wtype", ["hann", "ones", "blackman"])
def test_round_trip_length_sweep(wtype):
    op = operator(wtype, nfft=-1)
    rng = np.random.default_rng(5)
    for n in range(op.nfft, 3000, 37):
        x = rng.standard_normal((2, n)).astype(np.float32)
        rec = op.inverse(op.forward(x))
        assert rec.shape[-1] >= n  # the crop [..., :n] applied by the pipeline is always valid
        assert np.abs(rec[..., :n] - x).max() <= 1e-5 * np.abs(x).max()


def test_round_trip_float64_precision():
    op = operator(dtype="float64")
    x = np.random.default_rng(6).standard_normal((3, 45678))
    rec = op.inverse(op.forward(x))[..., :x.shape[-1]]
    assert np.abs(rec - x).max() <= 1e-12 * np.abs(x).max()


def test_band_mask_denoising():
    """Keeping five bins around a sinusoid and inverting must recover it from strong white noise."""
    op = operator("hann", nfft=0)
    rng = np.random.default_rng(7)
    k0, amplitude, sigma = 32, 10.0, 1.0
    n = 40000
    t = np.arange(n) * DT
    clean = amplitude * np.cos(2 * np.pi * k0 * op.df * t)
    noisy = (clean + sigma * rng.standard_normal(n)).astype(np.float32)[None]
    coefficients = op.forward(noisy)
    mask = np.zeros(coefficients.shape[-2], bool)
    mask[k0 - 2:k0 + 3] = True
    denoised = op.inverse(coefficients * mask[:, None])[0, :n]
    inner = slice(op.nfft, n - op.nfft)
    rms_error = np.sqrt(np.mean((denoised[inner] - clean[inner]) ** 2))
    assert rms_error <= 0.05 * amplitude
    snr_in = 10 * np.log10(np.mean(clean[inner] ** 2) / np.mean((noisy[0, inner] - clean[inner]) ** 2))
    snr_out = 10 * np.log10(np.mean(clean[inner] ** 2) / rms_error ** 2)
    assert snr_out - snr_in > 10.0
