"""Fused, blocked coefficient masking (`cats.stages.masking`) against the legacy numpy expression."""

import numpy as np
import pytest

from cats.stages.masking import mask_coefficients, masked_inverse
from cats.core.timefrequency import CWTOperator, STFTOperator


def legacy_weights(CID, mask, background_weight):
    weights = CID > 0
    if mask is not None:
        weights = weights * mask
    if background_weight is not None and background_weight > 0.0:
        weights = np.where(weights > 0.0, 1.0, background_weight)
    return weights


def make_case(seed, trace_shape, cid_shape, nf=17, nt=23, dtype=np.complex64):
    rng = np.random.default_rng(seed)
    C = (rng.standard_normal(trace_shape + (nf, nt)) + 1j * rng.standard_normal(trace_shape + (nf, nt))).astype(dtype)
    CID = (rng.random(cid_shape + (nf, nt)) > 0.6).astype(np.int32) * rng.integers(1, 5, cid_shape + (nf, nt)).astype(np.int32)
    mask = rng.random(trace_shape + (nf, nt)) > 0.3
    return C, CID, mask


@pytest.mark.parametrize("trace_shape, cid_shape", [((3, 4), (3, 4)), ((3, 4), (3, 1)), ((3, 4), (1, 4)), ((5,), (5,)), ((), ())])
@pytest.mark.parametrize("background_weight", [None, 0.0, 0.25])
@pytest.mark.parametrize("with_mask", [True, False])
def test_mask_coefficients_matches_legacy(trace_shape, cid_shape, background_weight, with_mask):
    C, CID, mask = make_case(0, trace_shape, cid_shape)
    mask = mask if with_mask else None
    out = mask_coefficients(np.empty_like(C), C, CID, mask, background_weight)
    expected = C * legacy_weights(CID, mask, background_weight)
    if background_weight:
        assert np.allclose(out, expected, rtol=1e-6, atol=0.0)  # complex64 product vs the legacy complex128
    else:
        assert np.array_equal(out, expected)


def test_mask_coefficients_int64_and_complex128():
    C, CID, mask = make_case(1, (2, 3), (2, 1), dtype=np.complex128)
    out = mask_coefficients(np.empty_like(C), C, CID.astype(np.int64), mask, 0.5)
    assert np.allclose(out, C * legacy_weights(CID, mask, 0.5), rtol=1e-12, atol=0.0)


def assert_blocked_equals(got, expected, block_traces):
    """One block holds the same FFT batch as the legacy call, so the result is bit-identical; smaller
    blocks change pocketfft's row vectorisation and differ at the last bit only."""
    assert got.shape == expected.shape and got.dtype == expected.dtype
    if block_traces is None:
        assert np.array_equal(got, expected)
    else:
        scale = np.abs(expected).max()
        assert np.allclose(got, expected, rtol=0.0, atol=1e-6 * scale)


@pytest.mark.parametrize("block_traces", [1, 2, None])
def test_masked_inverse_stft_blocks(block_traces):
    rng = np.random.default_rng(2)
    x = rng.standard_normal((2, 3, 3000)).astype(np.float32)
    stft = STFTOperator(window_specs=("hann", 0.5), overlap=0.75, dt_sec=0.01)
    C = stft * x
    CID = (rng.random((2, 1) + C.shape[-2:]) > 0.5).astype(np.int32)
    mask = rng.random(C.shape) > 0.2
    expected = stft / (C * legacy_weights(CID, mask, None))
    got = masked_inverse(stft, C, CID, mask, None, block_traces=block_traces)
    assert_blocked_equals(got, expected, block_traces)


@pytest.mark.parametrize("block_traces", [2, None])
def test_masked_inverse_cwt(block_traces):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((3, 1024)).astype(np.float32)
    cwt = CWTOperator(dt_sec=0.01, wavelet=("morlet", {"mu": 5}), scales="log", nv=8, backend="fft")
    W = cwt * x
    CID = (rng.random((3,) + W.shape[-2:]) > 0.5).astype(np.int32)
    expected = cwt / (W * legacy_weights(CID, None, None))
    got = masked_inverse(cwt, W, CID, None, None, block_traces=block_traces)
    assert_blocked_equals(got, expected, block_traces)
