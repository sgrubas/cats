"""CWT 'fft' backend: parity with ssqueezepy, analytic expectations, Ricker wavelet."""

import numpy as np
import pytest

from cats.tf import cwt as cwt_module
from cats.core.timefrequency import CWTOperator

DT = 0.002
MORLET = ("morlet", {"mu": 5})


def operator(backend="fft", wavelet=MORLET, scales="log", nv=16, dtype="float32", **kwargs):
    return CWTOperator(dt_sec=DT, wavelet=wavelet, scales=scales, nv=nv, backend=backend, dtype=dtype, **kwargs)


def pair(**kwargs):
    """fft operator in ssqueezepy-parity mode (one-integral inverse) and the ssqueezepy operator."""
    pytest.importorskip("ssqueezepy")
    return operator("fft", inverse_method="one_integral", **kwargs), operator("ssqueezepy", **kwargs)


def rel_diff(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


def signals(n, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * DT
    chirp = np.cos(2 * np.pi * (2.0 * t + 40.0 * t ** 2 / max(t[-1], DT)))
    impulse = np.zeros(n)
    impulse[n // 3] = 1.0
    noise = rng.standard_normal(n)
    return np.stack([chirp, impulse, noise]).astype(np.float32)


# ----------------------------------------------------------------------- parity: grids and frequencies
@pytest.mark.parity
@pytest.mark.parametrize("nv", [8, 16, 32])
@pytest.mark.parametrize("n", [1000, 4097, 70000])
def test_scale_grid_and_frequencies_match(nv, n):
    fft_op, ssq_op = pair(nv=nv)
    a, b = fft_op.get_scales(n), ssq_op.get_scales(n)
    assert a.shape == b.shape and np.array_equal(a, b)
    # ssqueezepy takes the FFT-bin argmax of the float32 wavelet response, which ties across the plateau of the
    # peak (about 1e-4 of the padded length in bins); the closed-form peak bin (`cwt.peak_bins`)
    # lies inside that plateau
    fa, fb = fft_op.get_frequencies(n), ssq_op.get_frequencies(n)
    n_padded = cwt_module.p2up(n)[0]
    plateau_bins = max(1, round(1e-4 * n_padded))
    assert np.all(np.abs(fa - fb) <= plateau_bins / (n_padded * DT) * 1.001)
    assert np.array_equal(fft_op.get_freqs_from_scales(a, n), fa)


@pytest.mark.parity
def test_bandpass_scales_match():
    fft_op, ssq_op = pair()
    n = 20000
    a = fft_op.get_scales_from_freqs((2.0, 60.0), n)
    b = ssq_op.get_scales_from_freqs((2.0, 60.0), n)
    assert np.allclose(a, b, rtol=1e-6, atol=0)  # measured 2e-7: float32 wavelet evaluations


@pytest.mark.parametrize("wavelet", [("morlet", {"mu": 5}), ("morlet", {"mu": 13.4}), "gmw", ("gmw", {"gamma": 3, "beta": 20}),
                                     ("cmhat", {"mu": 0.0, "s": 1.0})])
@pytest.mark.parity
def test_scale_grid_other_wavelets(wavelet):
    fft_op, ssq_op = pair(wavelet=wavelet)
    assert np.array_equal(fft_op.get_scales(5000), ssq_op.get_scales(5000))


# ----------------------------------------------------------------------- parity: coefficients and inverse
@pytest.mark.parity
@pytest.mark.parametrize("n", [1000, 4097, 20000, 2 ** 18])
def test_coefficients_match(n):
    fft_op, ssq_op = pair()
    x = signals(n)
    a, b = fft_op.forward(x), ssq_op.forward(x)
    assert a.shape == b.shape and a.dtype == b.dtype == np.complex64
    assert rel_diff(a, b) < 1e-5
    ra, rb = fft_op.inverse(a), ssq_op.inverse(b)
    assert ra.shape == rb.shape and ra.dtype == rb.dtype
    assert rel_diff(ra, rb) < 1e-5


@pytest.mark.parity
def test_sample_data_match(sample):
    fft_op, ssq_op = pair()
    x = sample["data"][0, :2, :]
    a, b = fft_op.forward(x), ssq_op.forward(x)
    assert rel_diff(a, b) < 1e-5
    assert rel_diff(fft_op.inverse(a), ssq_op.inverse(b)) < 1e-5


@pytest.mark.parity
@pytest.mark.parametrize("shape", [(3000,), (1, 3000), (2, 3, 3000)])
def test_batch_shapes_match(shape):
    fft_op, ssq_op = pair()
    x = np.random.default_rng(1).standard_normal(shape).astype(np.float32)
    a, b = fft_op.forward(x), ssq_op.forward(x)
    assert a.shape == b.shape and rel_diff(a, b) < 1e-5


@pytest.mark.parity
@pytest.mark.parametrize("wavelet", ["gmw", ("cmhat", {"mu": 0.0, "s": 1.0})])
def test_other_wavelets_match(wavelet):
    fft_op, ssq_op = pair(wavelet=wavelet)
    x = signals(6000)
    a, b = fft_op.forward(x), ssq_op.forward(x)
    assert rel_diff(a, b) < 1e-5
    assert rel_diff(fft_op.inverse(a), ssq_op.inverse(b)) < 1e-5


@pytest.mark.parity
def test_explicit_scales_and_linear_match():
    fft_op, ssq_op = pair()
    n = 8000
    scales = fft_op.get_scales(n)[20:80]
    fft_op.reset_params(scales=scales)
    ssq_op.reset_params(scales=scales)
    x = signals(n)
    a, b = fft_op.forward(x), ssq_op.forward(x)
    assert rel_diff(a, b) < 1e-5 and rel_diff(fft_op.inverse(a), ssq_op.inverse(b)) < 1e-5
    lin_fft, lin_ssq = pair(scales="linear", nv=8)
    la, lb = lin_fft.get_scales(n), lin_ssq.get_scales(n)
    assert np.array_equal(la, lb)
    a, b = lin_fft.forward(x[:1]), lin_ssq.forward(x[:1])
    assert rel_diff(a, b) < 1e-5 and rel_diff(lin_fft.inverse(a), lin_ssq.inverse(b)) < 1e-5


@pytest.mark.parity
@pytest.mark.parametrize("n", [7000, 20000, 70000])
def test_log_piecewise_grid_matches(n):
    """The pretuned CWT denoiser uses scales='log-piecewise' with 4 voices per octave."""
    fft_op, ssq_op = pair(scales="log-piecewise", nv=4)
    a, b = fft_op.get_scales(n), ssq_op.get_scales(n)
    assert a.shape == b.shape and np.array_equal(a, b)
    n_padded = cwt_module.p2up(n)[0]
    plateau_bins = max(1, round(1e-4 * n_padded))  # the float32 plateau of the peak, see the log grid test
    assert np.all(np.abs(fft_op.get_frequencies(n) - ssq_op.get_frequencies(n)) <= plateau_bins / (n_padded * DT) * 1.001)


@pytest.mark.parity
def test_log_piecewise_coefficients_and_bandpass_subarray():
    fft_op, ssq_op = pair(scales="log-piecewise", nv=4)
    x = signals(20000)
    a, b = fft_op.forward(x), ssq_op.forward(x)
    assert rel_diff(a, b) < 1e-5 and rel_diff(fft_op.inverse(a), ssq_op.inverse(b)) < 1e-5
    # CATSDenoiserCWT with define_scales_by_bandpass resets the operator to a sub-array that can
    # span the transition between the two voice densities
    sub = fft_op.get_scales(20000)[10:38]
    fft_op.reset_params(scales=sub)
    ssq_op.reset_params(scales=sub)
    a, b = fft_op.forward(x), ssq_op.forward(x)
    assert rel_diff(a, b) < 1e-5 and rel_diff(fft_op.inverse(a), ssq_op.inverse(b)) < 1e-5


# ----------------------------------------------------------------------- analytic expectations
def band_limited(n, seed=2):
    """Sum of 25 sinusoids between 2 and 100 Hz with random phases, zero mean."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * DT
    x = sum(np.cos(2 * np.pi * f + p) for f, p in zip(np.linspace(2, 100, 25)[:, None] * t, rng.uniform(0, 2 * np.pi, 25)))
    return x - x.mean()


def test_reconstruction_accuracy():
    """Dual-frame inverse (default): full-record error below 2e-3 on a band-limited signal and
    1e-2 on white noise (measured 8e-4 and 4e-3; the remainder is record-scale drift from the
    finite reflect-padded record, which shrinks with length). The one-integral inverse of
    ssqueezepy loses amplitude near Nyquist (measured 4e-3 and 4e-2) and is kept for parity.
    """
    x = band_limited(12000)[None]
    rng = np.random.default_rng(8)
    white = rng.standard_normal((1, 12000))
    white -= white.mean()
    for dtype in ("float32", "float64"):
        op = operator(dtype=dtype)
        assert np.abs(op.inverse(op.forward(x)) - x).max() <= 2e-3 * np.abs(x).max()
        assert np.abs(op.inverse(op.forward(white)) - white).max() <= 1e-2 * np.abs(white).max()
        one = operator(dtype=dtype, inverse_method="one_integral")
        assert np.abs(one.inverse(one.forward(x)) - x).max() <= 5e-3 * np.abs(x).max()
    fft_op, ssq_op = pair()
    ours, theirs = fft_op.inverse(fft_op.forward(x)), ssq_op.inverse(ssq_op.forward(x))
    assert rel_diff(ours, theirs) < 1e-5


@pytest.mark.parametrize("f0", [5.0, 60.0, 150.0, 240.0])
def test_dual_inverse_recovers_tone_amplitude(f0):
    """Amplitude exact to 1e-6 at every frequency the grid covers; the one-integral inverse
    gives 0.89 at 240 Hz (fs = 500 Hz) because its scale coverage ends at Nyquist."""
    n = 12000
    t = np.arange(n) * DT
    x = np.cos(2 * np.pi * f0 * t)[None]
    inner = slice(1000, n - 1000)
    op = operator(dtype="float64")
    rec = op.inverse(op.forward(x))[0]
    assert abs(np.sqrt(2 * np.mean(rec[inner] ** 2)) - 1.0) < 1e-6
    if f0 == 240.0:
        one = operator(dtype="float64", inverse_method="one_integral")
        assert np.sqrt(2 * np.mean(one.inverse(one.forward(x))[0][inner] ** 2)) < 0.95


def test_dual_inverse_is_better_for_masked_coefficients():
    """Least-squares reconstruction from a masked band: measured 1.6e-2 against 8.6e-2."""
    n = 12000
    t = np.arange(n) * DT
    x = (np.cos(2 * np.pi * 60.0 * t) + 0.5 * np.cos(2 * np.pi * 150.0 * t))[None]
    target = np.cos(2 * np.pi * 60.0 * t)
    inner = slice(1000, n - 1000)
    dual, one = operator(dtype="float64"), operator(dtype="float64", inverse_method="one_integral")
    W = dual.forward(x)
    freqs = dual.get_frequencies(n)
    W = W * ((freqs > 40) & (freqs < 90))[None, :, None]
    err_dual = np.abs(dual.inverse(W)[0] - target)[inner].max()
    err_one = np.abs(one.inverse(W)[0] - target)[inner].max()
    assert err_dual < 3e-2 and err_dual < err_one / 3


def test_sinusoid_peaks_at_its_frequency():
    op = operator()
    n = 16000
    t = np.arange(n) * DT
    f0 = 20.0
    x = np.cos(2 * np.pi * f0 * t).astype(np.float32)[None]
    W = op.forward(x)[0]
    freqs = op.get_frequencies(n)
    inner = slice(n // 4, 3 * n // 4)
    magnitude = np.abs(W[:, inner])
    peak_scale = magnitude.mean(-1).argmax()
    assert abs(freqs[peak_scale] - f0) <= abs(np.diff(freqs)).max() * 2  # nearest scales
    row = magnitude[peak_scale]
    assert row.max() / row.min() < 1.001  # constant envelope of a stationary sinusoid


def test_linearity():
    op = operator()
    rng = np.random.default_rng(3)
    x, y = rng.standard_normal((1, 5000)).astype(np.float32), rng.standard_normal((1, 5000)).astype(np.float32)
    combined = op.forward(np.float32(0.7) * x + np.float32(-1.3) * y)
    separate = np.float32(0.7) * op.forward(x) + np.float32(-1.3) * op.forward(y)
    assert rel_diff(combined, separate) < 1e-5


@pytest.mark.parity
def test_ricker_wavelet():
    w = cwt_module.Wavelet("ricker", dtype=np.float64)
    assert w.fn(np.array([0.0]))[0] == 0.0  # admissible: no DC response
    grid = np.linspace(0, 6, 60001)
    psi = w.fn(grid)
    assert abs(grid[np.argmax(psi)] - np.sqrt(2)) < 1e-3  # peak of w^2 exp(-w^2/2)
    half = grid[psi >= psi.max() / 2]
    assert 1.6 < np.log2(half.max() / half.min()) < 1.9  # measured 1.76 octaves at half maximum
    # one-integral reconstruction of a band-limited signal: measured 1.5e-2 (Morlet: 3.7e-3)
    op = operator(wavelet="ricker", nv=16, dtype="float64")
    x = band_limited(8000, seed=4)[None]
    rec = op.inverse(op.forward(x))
    assert np.abs(rec - x).max() <= 2e-2 * np.abs(x).max()
    # parity with ssqueezepy's complex Mexican hat at mu = 0, s = 1
    pytest.importorskip("ssqueezepy")
    a = operator("fft", wavelet="ricker").forward(x.astype(np.float32))
    b = operator("ssqueezepy", wavelet=("cmhat", {"mu": 0.0, "s": 1.0})).forward(x.astype(np.float32))
    assert rel_diff(a, b) < 1e-5


def test_backend_default_and_fallback():
    assert operator().backend == "fft"
    op = operator()
    assert not hasattr(op, "_wavelet") or op._wavelet.name == "morlet"
