"""MODWT: exact inversion, shift invariance, energy, filter tables, PyWavelets parity, analytic checks."""

import numpy as np
import pytest

from cats.tf.modwt import MODWTOperator, edge_samples, imodwt, max_levels, modwt, modwt_filters
from cats.tf.wavelet_filters import SCALING_FILTERS, wavelet_filter

WAVELETS = sorted(SCALING_FILTERS)


@pytest.mark.parametrize("wavelet", WAVELETS)
@pytest.mark.parametrize("n", [7, 64, 1000, 4097])
def test_perfect_reconstruction_float64(wavelet, n):
    x = np.random.default_rng(n).standard_normal((2, n))
    W = modwt(x, wavelet)
    assert W.shape == (2, max_levels(n, len(SCALING_FILTERS[wavelet])) + 1, n)
    rec = imodwt(W, wavelet)
    # Daubechies tables are orthonormal to 1e-17 and reconstruct to 1e-16; the published symlet
    # tables are orthonormal to about 5e-13 only (sym4, sym6, sym7) and reconstruct to 2e-12
    assert np.abs(rec - x).max() <= 5e-12 * np.abs(x).max()


@pytest.mark.parametrize("wavelet", ["haar", "db4", "sym8"])
def test_perfect_reconstruction_float32_and_long(wavelet):
    x = np.random.default_rng(1).standard_normal((3, 70000)).astype(np.float32)
    W = modwt(x, wavelet)
    assert W.dtype == np.float32
    rec = imodwt(W, wavelet)
    assert np.abs(rec - x).max() <= 1e-5 * np.abs(x).max()


def test_batch_shapes_and_operator():
    op = MODWTOperator(wavelet="db4", levels=5, dt_sec=0.01)
    x = np.random.default_rng(2).standard_normal((2, 3, 3000))
    W = op * x
    assert W.shape == (2, 3, 6, 3000)
    assert np.abs(op / W - x).max() <= 1e-12 * np.abs(x).max()
    assert op.edge_samples(3) == edge_samples(3, 8) == 50
    assert np.allclose(op.bands(3000)[0], (25.0, 50.0)) and np.allclose(op.bands(3000)[-1], (0.0, 100 / 2 ** 6))
    assert np.allclose(op.center_frequencies(3000)[:5], np.sqrt(op.bands(3000)[:5, 0] * op.bands(3000)[:5, 1]))
    assert np.allclose(op.scales(3000), [0.01, 0.02, 0.04, 0.08, 0.16, 0.32])


@pytest.mark.parametrize("wavelet", ["haar", "db4", "sym8"])
def test_shift_invariance(wavelet):
    x = np.random.default_rng(3).standard_normal((1, 512))
    for k in (1, 7, 100):
        assert np.array_equal(modwt(np.roll(x, k, axis=-1), wavelet, levels=4), np.roll(modwt(x, wavelet, levels=4), k, axis=-1))


@pytest.mark.parametrize("wavelet", WAVELETS)
def test_energy_preservation(wavelet):
    x = np.random.default_rng(4).standard_normal((2, 2000))
    W = modwt(x, wavelet)
    assert abs((W ** 2).sum() / (x ** 2).sum() - 1) < 1e-10


@pytest.mark.parity
@pytest.mark.parametrize("wavelet", WAVELETS)
def test_filter_tables(wavelet):
    g = SCALING_FILTERS[wavelet]
    h = wavelet_filter(g)
    assert abs(g.sum() - np.sqrt(2)) < 1e-12 and abs((g * g).sum() - 1) < 1e-12 and abs((g * h).sum()) < 1e-12
    pywt = pytest.importorskip("pywt")
    w = pywt.Wavelet(wavelet)
    assert np.allclose(g, w.dec_lo, atol=1e-15) and np.allclose(h, w.dec_hi, atol=1e-15)


@pytest.mark.parity
@pytest.mark.parametrize("wavelet", ["haar", "db4", "sym6"])
def test_pywavelets_swt_parity(wavelet):
    """pywt.swt(norm=True) is the MODWT with filters centred: level j is advanced by (L/2)(2^j - 1)."""
    pywt = pytest.importorskip("pywt")
    x = np.random.default_rng(5).standard_normal(512)
    levels = 4
    W = modwt(x, wavelet, levels=levels)
    half = len(SCALING_FILTERS[wavelet]) // 2
    for j, (approx, detail) in zip(range(levels, 0, -1), pywt.swt(x, wavelet, level=levels, norm=True)):
        shift = -half * (2 ** j - 1)
        assert np.allclose(np.roll(W[j - 1], shift), detail, atol=1e-10)
        smooth = W[levels] if j == levels else modwt(x, wavelet, levels=j)[j]
        assert np.allclose(np.roll(smooth, shift), approx, atol=1e-10)


def test_matches_circular_convolution_reference():
    """Level j is the circular convolution of the previous smooth with the 2^(j-1)-upsampled filter."""
    x = np.random.default_rng(6).standard_normal(300)
    g, h = modwt_filters("db4")
    W = modwt(x, "db4", levels=3)
    smooth = x
    for j in range(3):
        up = np.zeros(len(g) * 2 ** j - (2 ** j - 1))
        up_h, up_g = up.copy(), up.copy()
        up_h[::2 ** j], up_g[::2 ** j] = h, g
        detail = np.real(np.fft.ifft(np.fft.fft(smooth) * np.fft.fft(up_h, len(x))))
        assert np.allclose(detail, W[j], atol=1e-12)
        smooth = np.real(np.fft.ifft(np.fft.fft(smooth) * np.fft.fft(up_g, len(x))))
    assert np.allclose(smooth, W[3], atol=1e-12)


def test_impulse_support_equals_edge_samples():
    n, t0 = 4096, 1000
    x = np.zeros(n)
    x[t0] = 1.0
    W = modwt(x, "db4", levels=5)
    for j in range(1, 6):
        nonzero = np.nonzero(np.abs(W[j - 1]) > 1e-14)[0]
        assert nonzero.min() == t0 and nonzero.max() - t0 + 1 == edge_samples(j, 8)


def test_sinusoid_lands_in_its_band():
    op = MODWTOperator(wavelet="sym8", levels=6, dt_sec=0.001)
    n = 8192
    t = np.arange(n) * op.dt_sec
    bands = op.bands(n)
    for j in (1, 3, 5):
        f = np.sqrt(bands[j - 1, 0] * bands[j - 1, 1])  # centre of level j
        W = op * np.sin(2 * np.pi * f * t)
        energy = (W ** 2)[:, 500:-500].sum(-1)
        assert energy.argmax() == j - 1


# ----------------------------------------------------------------------------- alignment
def _ricker(tau, f0):
    a = (np.pi * f0 * tau) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def test_aligned_levels_are_centred_on_the_signal():
    """The causal MODWT lags the signal by about half its equivalent filter per level (with db4 at 500 Hz +762
    samples at level 8); `align=True` advances every row by its filter's energy centroid,
    so the envelope of a Ricker wavelet peaks within two samples of the event at every level with sym4."""
    fs, n = 500.0, 15000
    tau = np.arange(n) / fs - 10.0
    aligned = MODWTOperator(wavelet="sym4", levels=8, dt_sec=1 / fs, analytic=True, align=True)
    causal = MODWTOperator(wavelet="sym4", levels=8, dt_sec=1 / fs, analytic=True)
    for f0 in (20.0, 5.0):
        x = _ricker(tau, f0).astype(np.float32)
        offsets = np.abs(aligned.forward(x)).argmax(axis=-1) - 5000
        assert np.all(np.abs(offsets[:8]) <= 2), offsets
        lag = np.abs(causal.forward(x)).argmax(axis=-1) - 5000
        assert lag[7] > 800 and np.all(np.diff(lag[:8]) > 0)  # the causal lag grows with the level
    shifts = aligned.shifts(8)
    assert len(shifts) == 9 and list(shifts[:3]) == [4, 11, 25] and shifts[7] == 893
    assert 0 < shifts[8] < shifts[7]  # the smooth's scaling filter has its own, smaller, centroid (733)
    lengths = [edge_samples(j, 8) for j in range(1, 9)] + [edge_samples(8, 8)]
    assert causal.time_edge == edge_samples(8, 8) == 1786
    assert aligned.time_edge == max(max(l - 1 - s, s) for l, s in zip(lengths, shifts)) == 1052  # the smooth's start


@pytest.mark.parametrize("wavelet", ["haar", "db4", "sym8"])
def test_aligned_inverse_is_exact(wavelet):
    op = MODWTOperator(wavelet=wavelet, levels=5, dt_sec=0.01, align=True)
    x = np.random.default_rng(1).standard_normal((3, 1234))
    w = op.forward(x)
    assert w.shape == (3, 6, 1234)
    np.testing.assert_allclose(op.inverse(w), x, atol=1e-10)
    causal = MODWTOperator(wavelet=wavelet, levels=5, dt_sec=0.01).forward(x)
    for row, shift in enumerate(op.shifts(5)):  # the aligned rows are the causal ones rolled forward
        np.testing.assert_allclose(w[:, row], np.roll(causal[:, row], -int(shift), axis=-1), atol=1e-12)
