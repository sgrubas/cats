"""B-E-DATE noise estimation and trimming of spectrograms: the DATE kernels, the block layout in time and frequency, and the frequency groups."""

import numpy as np
import numba as nb
from numba import types
from numba.extending import overload
from cats.common.arrays import ReshapeArraysDecorator, get_interval_division, get_logarithmic_interval_division
from scipy import special, optimize


# ---------------------- B-E-DATE ---------------------- #


@nb.njit("i8(i8, f8)", cache=True)
def _Nmin(N, Q):
    maxQ = 1 - N / 4 / (N / 2 - 1) ** 2
    Q = min(Q, maxQ)
    Nmin = int(0.5 * (N - np.sqrt(N / (1 - Q))))
    Nmin = min(max(2, Nmin), N)
    return Nmin


# ---- sorting of the blocks ----
# The DATE criterion is evaluated along the sorted block and stops at rank 0.98 to 1.00 of the block
# (300 random blocks of the synthetic stream), so the whole block has to be sorted and
# the sort is the cost: 80 % of `_BEDATE_trimming` with numba's `np.sort`. Both candidate sorts are
# data dependent on spectrogram magnitudes (measured on real blocks, mean of 10 blocks):
# numba's quicksort 12.5 us for 966 elements (sample data), 17 us for 1276 and 103 us for 2552
# (synthetic stream, partially ordered values); an LSD radix sort on the bit pattern, which gives
# the identical order for non-negative floats (the IEEE bit pattern is monotonic there), 30 us,
# 15 us and 57 to 82 us. A merge sort was slower than both at every size. Hence the threshold below:
# radix from 2048 elements, where it won 1.3x to 1.9x in every run, quicksort under it.
RADIX_MIN_BLOCK = 2048

# A noise level at or below this is no noise (exact zeros, or the denormal tails of a synthetic signal): such a
# block has no SNR, its magnitudes are divided by 1e-8. Recorded noise is many orders of magnitude above it in any
# unit, and a magnitude over a noise level above it stays inside float32.
NOISE_FREE = 1e-30


@nb.njit("void(f4[:], u4[:])", cache=True)
def _radix_sort_nonnegative_f4(values, scratch):
    """Sorts non-negative float32 `values` in place by their bit pattern, 4 passes of 8 bits.

    `scratch` is a uint32 buffer of the same length. Precondition: no negative value and no NaN
    (spectrogram magnitudes); with them the order would not be the numerical one.
    """
    keys = values.view(np.uint32)
    n = keys.size
    src, dst = keys, scratch
    for shift in (0, 8, 16, 24):
        counts = np.zeros(257, np.int64)
        for i in range(n):
            counts[((src[i] >> shift) & 255) + 1] += 1
        for b in range(1, 257):
            counts[b] += counts[b - 1]
        for i in range(n):
            d = (src[i] >> shift) & 255
            dst[counts[d]] = src[i]
            counts[d] += 1
        src, dst = dst, src  # after the fourth pass the sorted keys are back in `values`


@nb.njit("void(f8[:], u8[:])", cache=True)
def _radix_sort_nonnegative_f8(values, scratch):
    """Sorts non-negative float64 `values` in place by their bit pattern, 8 passes of 8 bits (see the f4 kernel)."""
    keys = values.view(np.uint64)
    n = keys.size
    src, dst = keys, scratch
    for shift in (0, 8, 16, 24, 32, 40, 48, 56):
        counts = np.zeros(257, np.int64)
        for i in range(n):
            counts[((src[i] >> shift) & 255) + 1] += 1
        for b in range(1, 257):
            counts[b] += counts[b - 1]
        for i in range(n):
            d = (src[i] >> shift) & 255
            dst[counts[d]] = src[i]
            counts[d] += 1
        src, dst = dst, src


def _radix_sort_nonnegative(values):
    """Sorts non-negative float32 or float64 `values` in place (numba overload below; see the kernels)."""
    values.sort()


@overload(_radix_sort_nonnegative)
def _radix_sort_nonnegative_overload(values):
    if values.dtype == types.float32:
        return lambda values: _radix_sort_nonnegative_f4(values, np.empty(values.size, np.uint32))
    if values.dtype == types.float64:
        return lambda values: _radix_sort_nonnegative_f8(values, np.empty(values.size, np.uint64))


@nb.njit(["f8(f8[:], f8, f8, i8, b1, b1)",
          "f4(f4[:], f8, f8, i8, b1, b1)"], cache=True)
def _date2_sorted(Y_sort, xi, lamb, Nmin, max_estimate, original_mode):
    """`DATE2` on an already sorted block: the scan with the float64 running mean, unchanged."""
    N = len(Y_sort)
    M = 0.0
    std_found = std = -1.0
    for ni in range(0, N - 1):  # iterate over elements
        M += Y_sort[ni]

        above_Nmin = (ni + 1 >= Nmin)
        if above_Nmin or (not max_estimate and not original_mode):
            std = M / (ni + 1) / lamb  # current estimate
            thr = std * xi  # threshold height (std * xi(minSNR))

            if (Y_sort[ni] <= thr < Y_sort[ni + 1]):  # criterion
                std_found = std
                if above_Nmin:
                    break

        if ni == Nmin:  # default estimate (see below)
            std_Nmin = std

    if std_found < 0.0:
        condition = max_estimate and (not original_mode)
        std_found = std if condition else std_Nmin  # largest estimate

    return std_found


@nb.njit(["f8(f8[:], f8, f8, i8, b1, b1)",
          "f4(f4[:], f8, f8, i8, b1, b1)"], cache=True)
def DATE2(Y, xi, lamb, Nmin, max_estimate, original_mode):
    """DATE estimate of the noise level of block `Y` (any sign: sorted with `np.sort`); see `_date2_sorted`."""
    N = len(Y)

    Y_sort = np.sort(Y)
    M = 0.0
    std_found = std = -1.0
    for ni in range(0, N - 1):  # iterate over elements
        M += Y_sort[ni]

        above_Nmin = (ni + 1 >= Nmin)
        if above_Nmin or (not max_estimate and not original_mode):
            std = M / (ni + 1) / lamb  # current estimate
            thr = std * xi  # threshold height (std * xi(minSNR))

            if (Y_sort[ni] <= thr < Y_sort[ni + 1]):  # criterion
                std_found = std
                if above_Nmin:
                    break

        if ni == Nmin:  # default estimate (see below)
            std_Nmin = std

    if std_found < 0.0:
        # max_estimate = max_estimate or (thr >= Y_sort[ni + 1])
        condition = max_estimate and (not original_mode)
        std_found = std if condition else std_Nmin  # largest estimate

    return std_found


@nb.njit(["f8(f8[:, :], i8, i8, i8, i8, f8, f8, i8, b1, b1)",
          "f4(f4[:, :], i8, i8, i8, i8, f8, f8, i8, b1, b1)"], cache=True)
def _block_noise_level(psdl, i1, i2, j1, j2, xi, lamb, Nmin, max_estimate, original_mode):
    """DATE noise level of the block `psdl[i1:i2+1, j1:j2+1]` of a non-negative spectrogram:
    one contiguous copy, the sort in place (radix from `RADIX_MIN_BLOCK` elements, quicksort under
    it, see the note above), the scan."""
    n = (i2 - i1 + 1) * (j2 - j1 + 1)
    block = np.empty(n, dtype=psdl.dtype)
    p = 0
    for r in range(i1, i2 + 1):
        for c in range(j1, j2 + 1):
            block[p] = psdl[r, c]
            p += 1
    if n >= RADIX_MIN_BLOCK:
        _radix_sort_nonnegative(block)
    else:
        block.sort()
    return _date2_sorted(block, xi, lamb, Nmin, max_estimate, original_mode)


@nb.njit(["f8[:, :, :](f8[:, :, :], i8[:, :], i8[:, :], f8[:], f8[:], i8, b1, b1)",
          "f4[:, :, :](f4[:, :, :], i8[:, :], i8[:, :], f8[:], f8[:], i8, b1, b1)"], parallel=True, cache=True)
def _BEDATE(PSD, time_frames, freq_groups, xi, lamb, Nmin, max_estimate, original_mode):
    """Noise level per (spectrogram, frequency group, time frame); `PSD` must be non-negative (magnitudes)."""
    K = PSD.shape[0]
    m, n = len(freq_groups), len(time_frames)
    Sgm = np.zeros((K, m, n), dtype=PSD.dtype)
    for i in nb.prange(m):  # iter over frequencies
        i1, i2 = freq_groups[i]
        xi_i = xi[i]
        lamb_i = lamb[i]
        for k in nb.prange(K):  # iter over spectrograms
            psdl = PSD[k]
            for j in nb.prange(n):  # iter over time frames
                j1, j2 = time_frames[j]
                Sgm[k, i, j] = _block_noise_level(psdl, i1, i2, j1, j2, xi_i, lamb_i, Nmin, max_estimate, original_mode)
    return Sgm


@ReshapeArraysDecorator(dim=3, input_num=1, methodfunc=False, output_num=1, first_shape=True)
def _BEDATE_API(PSD, /, time_frames, freq_groups, xi_lamb, Nmin, max_estimate, original_mode):
    return _BEDATE(PSD, time_frames, freq_groups, xi_lamb, Nmin, max_estimate, original_mode)


@nb.njit(["Tuple((f8[:, :, :], b1[:, :, :], f8[:, :, :]))(f8[:, :, :], i8[:, :], i8[:, :], f8[:], f8[:], i8, b1, b1)",
          "Tuple((f4[:, :, :], b1[:, :, :], f4[:, :, :]))(f4[:, :, :], i8[:, :], i8[:, :], f8[:], f8[:], i8, b1, b1)"],
         parallel=True, cache=True)
def _BEDATE_trimming(PSD, time_frames, freq_groups, xi, lamb, Nmin, max_estimate, original_mode):
    """Noise level, SNR and trim mask per block; `PSD` must be non-negative (spectrogram magnitudes).

    Per block: one contiguous copy, the radix sort, the DATE scan, then the mask and the SNR written
    in one pass from the original block. The SNR is the magnitude over the noise level, so it does not
    depend on the unit of the data; a block without noise (`NOISE_FREE`) is divided by 1e-8. Measured on
    a synthetic stream: 8 threads give 5x over 1 thread; the two output allocations cost 35 ms.
    """
    K = PSD.shape[0]
    m, n = len(freq_groups), len(time_frames)
    Sgm = np.zeros((K, m, n), dtype=PSD.dtype)
    SNR = np.zeros_like(PSD)
    Mask = np.full_like(PSD, False, dtype=np.bool_)
    for i in nb.prange(m):  # iter over frequencies
        i1, i2 = freq_groups[i]
        xi_i = xi[i]
        lamb_i = lamb[i]
        for k in nb.prange(K):  # iter over spectrograms
            psdl = PSD[k]
            for j in nb.prange(n):  # iter over time frames
                j1, j2 = time_frames[j]
                sgm = _block_noise_level(psdl, i1, i2, j1, j2, xi_i, lamb_i, Nmin, max_estimate, original_mode)
                Sgm[k, i, j] = sgm
                threshold = sgm * xi_i
                scale = sgm if sgm > NOISE_FREE else 1e-8
                for r in range(i1, i2 + 1):
                    for c in range(j1, j2 + 1):
                        v = psdl[r, c]
                        Mask[k, r, c] = v > threshold
                        SNR[k, r, c] = v / scale
    return SNR, Mask, Sgm


@ReshapeArraysDecorator(dim=3, input_num=1, methodfunc=False, output_num=3, first_shape=True)
def BEDATE_trimming(PSD, /, frequency_groups_indexes, bandpass_slice,
                    time_frames, minSNR, time_edge, Q=None, Nmin_percentile=None, bigSNR=4.0,
                    original_mode=False, fft_base=True, dim=2):

    groups_slice = bandpass_frequency_groups(frequency_groups_indexes, bandpass_slice)
    m, n = len(frequency_groups_indexes), len(time_frames)

    # constants for B-E-DATE
    freq_dimensions = np.full(m, dim)
    if fft_base:
        f_min, f_max = frequency_groups_indexes[0, 1], frequency_groups_indexes[-1, 0]
        if f_min == 0:  # zero frequency is 1-dim (real number)
            freq_dimensions[0] = 1
        if f_max == PSD.shape[-2] - 1:  # Nyquist's frequency is 1-dim (real number)
            freq_dimensions[-1] = 1
    Lambda = _Lambda(freq_dimensions)
    Xi = _Xi(freq_dimensions, minSNR)
    frame_len = time_frames[0, 1] + 1
    Nmin = int(frame_len * Nmin_percentile) if Nmin_percentile else _Nmin(frame_len, Q)

    # The B-E-DATE trimming
    bedate_ind = (..., groups_slice, slice(None))
    noise_std = np.zeros(PSD.shape[:-2] + (m, n), dtype=PSD.dtype)
    max_estimate = (minSNR >= bigSNR)
    spectrogram_SNR, Mask, noise_std[bedate_ind] = _BEDATE_trimming(PSD, time_frames,
                                                                    frequency_groups_indexes[groups_slice],
                                                                    Xi[groups_slice],
                                                                    Lambda[groups_slice],
                                                                    Nmin, max_estimate, original_mode)

    # Removing everything out of the bandpass range, an open end keeping that end of the grid
    b1 = bandpass_slice.start if bandpass_slice.start is not None else 0
    b2 = bandpass_slice.stop if bandpass_slice.stop is not None else PSD.shape[-2]
    Mask[..., :b1, :] = False
    Mask[..., b2:, :] = False

    # Removing edge effects
    Mask[..., :time_edge] = False
    Mask[..., -time_edge - 1:] = False

    return spectrogram_SNR, Mask, noise_std, Xi


########################################################################################


def _minSNR(rho, N, d):
    return rho or np.sqrt(2 * np.log(N * d))  # `N * d` for `d = 2`


def _Lambda(d):
    """Mean of a chi distribution with `d` degrees of freedom over its scale: the DATE ratio of the block mean
    of the magnitudes to the noise standard deviation (`d` = 2 for complex coefficients, 1 for a real bin)."""
    return np.sqrt(2) * special.gamma((d + 1) / 2) / special.gamma(d / 2)


def _xi_residual(xi, d, rho):
    """
        Residual of the equation for the threshold height `xi`:
        0_F_1(d / 2; rho^2 * xi^2 / 4) = exp(rho^2 / 2)

        in logarithms, with 0_F_1(d / 2; z^2 / 4) = Gamma(d / 2) * (z / 2)^(1 - d / 2) * I_(d / 2 - 1)(z), z = rho * xi:
        the exponentially scaled Bessel function `ive` keeps every term finite at any `rho`.
    """
    z = rho * xi
    log_hyp0f1 = special.gammaln(d / 2) + (1 - d / 2) * np.log(z / 2) + np.log(special.ive(d / 2 - 1, z)) + z
    return log_hyp0f1 - rho**2 / 2


def _xi(d, rho):
    """
        Threshold height `xi` over the noise standard deviation for `d` degrees of freedom and the minimum SNR `rho`:
        the root of `_xi_residual`. It tends to `sqrt(d)` for small `rho` and to `rho / 2` for large `rho`, and lies
        between `rho / 2` and the sum of the two (doubled `sqrt(d)`: a margin for rounding). For `d=1` it is
        `arccosh(exp(rho^2 / 2)) / rho`.
    """
    return optimize.brentq(_xi_residual, rho / 2, rho / 2 + 2 * np.sqrt(d), args=(d, rho), xtol=1e-12)


def _Xi(d, rho, d_unique=None):
    """`_xi` of every element of `d`: one scalar minimisation per distinct value, then a gather.

    `d_unique` is accepted for backward compatibility and not needed: the distinct values are
    taken from `d` itself.
    """
    if np.isscalar(d):
        return _xi(d, rho)
    d = np.asarray(d)
    unique, inverse = np.unique(d, return_inverse=True)
    xi_of_unique = np.array([_xi(di, rho) for di in unique], dtype=float)
    return xi_of_unique[np.ravel(inverse)].reshape(d.shape)


# UTILS #


def divide_into_groups(num_freqs, group_step, is_octaves_step=False, fft_base=True):

    if is_octaves_step:
        grouped_index = get_logarithmic_interval_division(num_freqs, group_step, log_base=2)
    else:
        grouped_index = get_interval_division(num_freqs, group_step)

    if fft_base:
        # Zero frequency is separated due to dimensionality (it is real, others are complex)
        if (not is_octaves_step) and (grouped_index[0, 1] != 0):
            grouped_index[0, 0] = 1
            grouped_index = np.r_[[[0, 0]], grouped_index]

        # Nyquist's frequency is separated due to dimensionality (it is real, others are complex)
        if grouped_index[-1, 0] != num_freqs - 1:
            grouped_index[-1, 1] = num_freqs - 2
            grouped_index = np.r_[grouped_index, [[num_freqs - 1, num_freqs - 1]]]

    return grouped_index


def bandpass_frequency_groups(frequency_groups_index, bandpass_index_slice):
    if isinstance(bandpass_index_slice, slice):
        f1 = bandpass_index_slice.start or frequency_groups_index.min()
        f2 = bandpass_index_slice.stop
        f2 = f2 - 1 if f2 else frequency_groups_index.max()
    else:
        f1, f2 = bandpass_index_slice
    # groups are contiguous and ascending: the first whose end reaches f1, up to the last whose start is below f2
    first = int(np.searchsorted(frequency_groups_index[:, 1], f1, side='left'))
    last = int(np.searchsorted(frequency_groups_index[:, 0], f2, side='right'))
    return slice(first, last)
