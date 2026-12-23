"""Parity of the numpy/scipy STFT backend ('fft') with ssqueezepy, and its invertibility."""

import numpy as np
import pytest

from cats.core.timefrequency import STFTOperator


def make_operators(dt_sec, window_specs, overlap, nfft, dtype="float32"):
    fft_op = STFTOperator(window_specs=window_specs, overlap=overlap, dt_sec=dt_sec, nfft=nfft,
                          backend="fft", dtype=dtype)
    ssq_op = STFTOperator(window_specs=window_specs, overlap=overlap, dt_sec=dt_sec, nfft=nfft,
                          backend="ssqueezepy")
    return fft_op, ssq_op


CASES = [
    # (window_specs, overlap, nfft): nfft -1 = next power of two, 0 = window length (made even)
    (("hann", 0.5), 0.75, -1),
    (("hann", 0.3), 0.6, 0),
    (("hamming", 0.7), 0.9, 1024),
]


@pytest.mark.parity
@pytest.mark.parametrize("window_specs, overlap, nfft", CASES)
def test_forward_matches_ssqueezepy_bitwise(sample, dt_sec, window_specs, overlap, nfft):
    pytest.importorskip("ssqueezepy")
    fft_op, ssq_op = make_operators(dt_sec, window_specs, overlap, nfft)
    assert fft_op.nperseg == ssq_op.nperseg and fft_op.nfft == ssq_op.nfft and fft_op.hop == ssq_op.hop
    x = sample["data"][:, :2, :]
    a, b = fft_op.forward(x), ssq_op.forward(x)
    assert a.shape == b.shape and a.dtype == b.dtype == np.complex64
    assert np.array_equal(a, b)
    # float64 input: both backends compute in float32 by default
    y = np.random.default_rng(0).standard_normal((3, 20001))
    a, b = fft_op.forward(y), ssq_op.forward(y)
    assert a.dtype == b.dtype == np.complex64
    assert np.array_equal(a, b)


@pytest.mark.parity
@pytest.mark.parametrize("window_specs, overlap, nfft", CASES)
def test_inverse_matches_ssqueezepy(sample, dt_sec, window_specs, overlap, nfft):
    pytest.importorskip("ssqueezepy")
    fft_op, ssq_op = make_operators(dt_sec, window_specs, overlap, nfft)
    x = sample["data"][:, :2, :]
    coefficients = ssq_op.forward(x)
    a, b = fft_op.inverse(coefficients), ssq_op.inverse(coefficients)
    assert a.shape == b.shape and a.dtype == b.dtype
    assert np.allclose(a, b, rtol=1e-6, atol=1e-6 * np.abs(b).max())


@pytest.mark.parametrize("dtype, rtol", [("float32", 1e-5), ("float64", 1e-12)])
def test_round_trip(dt_sec, dtype, rtol):
    op = STFTOperator(window_specs=("hann", 0.5), overlap=0.75, dt_sec=dt_sec, nfft=-1, backend="fft", dtype=dtype)
    x = np.random.default_rng(1).standard_normal((2, 3, 12345)).astype(dtype)
    rec = op.inverse(op.forward(x))[..., :x.shape[-1]]
    assert rec.dtype == np.float64  # the inverse has always returned float64 (previous wrapper's buffer)
    assert np.abs(rec - x).max() <= rtol * np.abs(x).max()


def test_frame_count_matches_time_axis(dt_sec):
    op = STFTOperator(window_specs=("hann", 0.5), overlap=0.75, dt_sec=dt_sec, nfft=-1, backend="fft")
    for n in (1000, 12345, 70000):
        x = np.zeros((1, n), dtype=np.float32)
        assert op.forward(x).shape[-1] == len(op.forward_time_axis(n))


def test_default_backend_is_fft():
    op = STFTOperator(window_specs=("hann", 0.5), dt_sec=0.01)
    assert op.backend == "fft"


@pytest.mark.parametrize("padtype", ["reflect", "symmetric", "replicate", "wrap", "zero"])
def test_padtype_reaches_the_fft_backend(padtype):
    """The `fft` backend follows `padtype`. Every mode pads the edges as
    documented (`operators.PAD_MODES`), the frames away from the edges are the same for every mode, and the
    edge frames of every other mode differ from reflect."""
    from cats.tf.operators import PAD_MODES
    from cats.tf.stft import stft_fft
    x = np.random.default_rng(0).standard_normal((2, 3000)).astype(np.float32)
    operator = STFTOperator(window_specs=("hann", 0.5), overlap=0.75, dt_sec=0.01, nfft=-1, padtype=padtype)
    reference = STFTOperator(window_specs=("hann", 0.5), overlap=0.75, dt_sec=0.01, nfft=-1)
    assert operator.backend == "fft" and operator.forw_kw["padtype"] == PAD_MODES[padtype]
    c, ref = operator.forward(x), reference.forward(x)
    np.testing.assert_array_equal(c, stft_fft(x, **operator.forw_kw))
    np.testing.assert_array_equal(c[..., 10:-10], ref[..., 10:-10])  # the interior does not depend on the padding
    assert (padtype == "reflect") == np.array_equal(c[..., :2], ref[..., :2])
