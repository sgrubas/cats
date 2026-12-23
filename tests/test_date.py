"""B-E-DATE kernels: the radix sort and the block kernels against the previous implementation."""

import numba as nb
import numpy as np
import pandas as pd
import pytest

import cats
from cats.core.date import (DATE2, _BEDATE, _BEDATE_trimming, _Lambda, _Xi, _block_noise_level, _date2_sorted,
                            _radix_sort_nonnegative_f4, _radix_sort_nonnegative_f8, bandpass_frequency_groups)
from cats.core.utils import get_interval_division
from cats.stages.date import NOISE_FREE


# ----------------------------------------------------------------------------- previous implementation
@nb.njit(parallel=True)
def legacy_bedate_trimming(PSD, time_frames, freq_groups, xi, lamb, Nmin, max_estimate, original_mode):
    K = PSD.shape[0]
    m, n = len(freq_groups), len(time_frames)
    Sgm = np.zeros((K, m, n), dtype=PSD.dtype)
    SNR = np.zeros_like(PSD)
    Mask = np.full_like(PSD, False, dtype=np.bool_)
    for i in nb.prange(m):
        i1, i2 = freq_groups[i]
        xi_i = xi[i]
        lamb_i = lamb[i]
        for k in nb.prange(K):
            psdl = PSD[k]
            for j in nb.prange(n):
                j1, j2 = time_frames[j]
                psd = psdl[i1: i2 + 1, j1: j2 + 1]
                Sgm[k, i, j] = sgm = DATE2(psd.ravel(), xi_i, lamb_i, Nmin, max_estimate, original_mode)
                Mask[k, i1: i2 + 1, j1: j2 + 1] = (psd > sgm * xi_i)
                SNR[k, i1: i2 + 1, j1: j2 + 1] = psd / (sgm if sgm > NOISE_FREE else 1e-8)
    return SNR, Mask, Sgm


def radix(values):
    out = values.copy()
    if out.dtype == np.float32:
        _radix_sort_nonnegative_f4(out, np.empty(out.size, np.uint32))
    else:
        _radix_sort_nonnegative_f8(out, np.empty(out.size, np.uint64))
    return out


# ----------------------------------------------------------------------------- tests
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [1, 2, 3, 17, 1276, 2552, 100000])
def test_radix_sort_equals_np_sort(dtype, n):
    rng = np.random.default_rng(n)
    values = np.concatenate([rng.random(n), np.zeros(3), np.repeat(rng.random(2), 4), [1e-30, 1e30, np.finfo(dtype).tiny]])
    values = rng.permutation(values).astype(dtype)
    assert np.array_equal(radix(values), np.sort(values))


def test_radix_sort_on_spectrogram_blocks():
    sample = cats.import_sample_data()
    model = cats.load_pretuned_CATS("detector", dt_sec=float(sample["dt"]))
    S = np.abs(model.STFT * sample["data"][0, :2])
    for block in (S[0, 10:12, 100:600].ravel(), S[1, 300, :].copy(), S[0].ravel()):
        assert np.array_equal(radix(block), np.sort(block))


def bedate_args(S, model):
    time_frames = get_interval_division(N=S.shape[-1], L=model.stationary_frame_len)
    groups = model.frequency_groups_indexes
    gs = bandpass_frequency_groups(groups, model.freq_bandpass_slice)
    dims = np.full(len(groups), 2)
    dims[0], dims[-1] = 1, 1
    Nmin = int((time_frames[0, 1] + 1) * model.date_Nmin_percentile)
    return (S, time_frames, groups[gs], _Xi(dims, model.minSNR)[gs], _Lambda(dims)[gs], Nmin,
            model.minSNR >= model.date_bigSNR, model.date_original_mode)


@pytest.mark.parametrize("noise", [0.0, 0.02])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_trimming_bit_identical_to_previous_kernel(dtype, noise):
    sample = cats.import_sample_data()
    model = cats.load_pretuned_CATS("detector", dt_sec=float(sample["dt"]))
    x = sample["data"][0, :3]  # without noise most of its blocks have a zero noise level
    x = x + np.random.default_rng(0).normal(0.0, noise, x.shape).astype(np.float32)
    S = np.abs(model.STFT * x).astype(dtype)
    args = bedate_args(S, model)
    snr, mask, sgm = _BEDATE_trimming(*args)
    snr_ref, mask_ref, sgm_ref = legacy_bedate_trimming(*args)
    assert np.array_equal(sgm, sgm_ref) and np.array_equal(mask, mask_ref) and np.array_equal(snr, snr_ref)
    assert np.array_equal(_BEDATE(*args), sgm_ref)


@pytest.mark.parametrize("seed", range(3))
def test_block_kernel_on_random_blocks(seed):
    rng = np.random.default_rng(seed)
    psd = (rng.random((6, 400)) * rng.random((6, 1))).astype(np.float32)
    psd[2, 50:80] *= 40.0  # a strong arrival
    xi, lamb, Nmin = 3.5, 1.2533, 60
    for max_estimate, original_mode in ((True, False), (False, False), (False, True)):
        got = _block_noise_level(psd, 1, 4, 20, 380, xi, lamb, Nmin, max_estimate, original_mode)
        block = psd[1:5, 20:381].ravel()
        assert got == DATE2(block.copy(), xi, lamb, Nmin, max_estimate, original_mode)
        assert got == _date2_sorted(np.sort(block), xi, lamb, Nmin, max_estimate, original_mode)


def test_open_ended_band_keeps_the_last_row():
    """`stop or -1` zeroed the last row of every open-ended band, the CWT's largest scale
    with `define_scales_by_bandpass`."""
    from cats.stages.date import BEDATE_trimming, divide_into_groups
    rng = np.random.default_rng(0)
    psd = (rng.random((1, 12, 3000)) + 1.0).astype(np.float32)
    groups = divide_into_groups(12, 1, fft_base=False)
    frames = get_interval_division(3000, 250)
    _, mask, _, _ = BEDATE_trimming(psd, groups, slice(None), frames, 1.0, 2, Q=0.95, Nmin_percentile=0.25,
                                    fft_base=False)
    assert mask[..., 0, :].any() and mask[..., -1, :].any()


def test_catalog_does_not_depend_on_the_unit_of_the_data():
    """The noise level had 1e-8 added in the SNR: 13 % lost at a noise of 1e-8, 60 % at 1e-9 (velocities in m/s)."""
    sample = cats.import_sample_data()
    model = cats.load_pretuned_CATS("detector", dt_sec=float(sample["dt"]))
    x = sample["data"][0, :2]
    x = (x + np.random.default_rng(0).normal(0.0, 0.02, x.shape)).astype(np.float32)
    reference = model.detect(x, verbose=False, full_info=True)
    scaled = model.detect(x * np.float32(2.0 ** -30), verbose=False, full_info=True)  # a power of two: exact in float32
    assert len(reference.cluster_catalogs) > 0
    assert np.array_equal(scaled.spectrogram_SNR, reference.spectrogram_SNR)
    pd.testing.assert_frame_equal(scaled.cluster_catalogs, reference.cluster_catalogs, check_exact=True)
