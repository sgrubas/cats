"""Maximal overlap discrete wavelet transform (MODWT): undecimated, shift-invariant, exactly invertible.

Level `j` coefficients are circular filterings of the previous smooth with the wavelet and scaling
filters upsampled by `2 ** (j - 1)` (the "a trous" scheme), so every level keeps one coefficient
per sample and the transform commutes with circular shifts. The MODWT filters are the orthogonal
DWT filters divided by sqrt 2, which makes `sum_j ||W_j||^2 + ||V_J||^2 = ||x||^2`: coefficient
variances are comparable across levels. The inverse pyramid reconstructs `x` exactly for any
length `N`. Circular filtering means the first `L_j = (2 ** j - 1)(L - 1) + 1` coefficients of level
`j` depend on samples wrapped from the end of the record (`edge_samples`).

Forward (Percival and Walden eq. 169a-b):
    W_j[t] = sum_l h~[l] V_(j-1)[(t - 2^(j-1) l) mod N],  V_j[t] = sum_l g~[l] V_(j-1)[(t - 2^(j-1) l) mod N]
Inverse (eq. 170):
    V_(j-1)[t] = sum_l h~[l] W_j[(t + 2^(j-1) l) mod N] + sum_l g~[l] V_j[(t + 2^(j-1) l) mod N]

References:
    Percival, D. B., Walden, A. T. (2000). Wavelet Methods for Time Series Analysis. Cambridge
        University Press, ch. 5 (MODWT, pyramid algorithm, boundary coefficients).
    Nason, G. P., Silverman, B. W. (1995). The stationary wavelet transform and some statistical
        applications. Lecture Notes in Statistics 103, 281-299.
    Holschneider, M., Kronland-Martinet, R., Morlet, J., Tchamitchian, P. (1989). A real-time
        algorithm for signal analysis with the help of the wavelet transform. In: Wavelets:
        Time-Frequency Methods and Phase Space, Springer, 286-297.  (a trous algorithm)
    Shensa, M. J. (1992). The discrete wavelet transform: wedding the a trous and Mallat
        algorithms. IEEE Trans. Signal Process. 40, 2464-2482.
    Mallat, S. G. (1989). A theory for multiresolution signal decomposition: the wavelet
        representation. IEEE Trans. Pattern Anal. Mach. Intell. 11, 674-693.
    Coifman, R. R., Donoho, D. L. (1995). Translation-invariant de-noising. In: Wavelets and
        Statistics, Lecture Notes in Statistics 103, Springer, 125-150.
    Daubechies, I. (1988). Orthonormal bases of compactly supported wavelets. Comm. Pure Appl.
        Math. 41, 909-996; Daubechies, I. (1992). Ten Lectures on Wavelets. SIAM.  (filters)
"""

import numba as nb
import numpy as np
from pydantic import BaseModel, Field
from scipy.signal import hilbert
from typing import Any, ClassVar, Literal, Union

from cats.common.arrays import ReshapeArraysDecorator, format_interval_by_limits
from cats.common.parameters import ParameterStateMixin
from cats.tf.operators import Grid
from cats.tf.wavelet_filters import SCALING_FILTERS, wavelet_filter


def modwt_filters(wavelet, dtype=np.float64):
    """MODWT scaling and wavelet filters `(g~, h~)` of an orthogonal wavelet name."""
    if wavelet not in SCALING_FILTERS:
        raise ValueError(f"unknown wavelet {wavelet!r}; available: {sorted(SCALING_FILTERS)}")
    g = SCALING_FILTERS[wavelet]
    return (g / np.sqrt(2)).astype(dtype), (wavelet_filter(g) / np.sqrt(2)).astype(dtype)


def edge_samples(level, filter_length):
    """Number of boundary-affected coefficients at each end of `level` (Percival and Walden eq. 198)."""
    return (2 ** level - 1) * (filter_length - 1) + 1


def max_levels(n_samples, filter_length):
    """Largest `J` with `L_J <= N`: every level keeps some coefficients free of wrap-around."""
    levels = 0
    while edge_samples(levels + 1, filter_length) <= n_samples:
        levels += 1
    return max(levels, 1)


@nb.njit(["f8[:, :, :](f8[:, :], f8[:], f8[:], i8)", "f4[:, :, :](f4[:, :], f4[:], f4[:], i8)"],
         parallel=True, cache=True)
def _modwt(x, g, h, levels):
    """Pyramid forward transform; returns `(M, levels + 1, N)`: details W_1..W_J, then smooth V_J."""
    n_traces, n = x.shape
    n_taps = g.shape[0]
    out = np.empty((n_traces, levels + 1, n), dtype=x.dtype)
    for m in nb.prange(n_traces):
        smooth = x[m].copy()
        for j in range(levels):
            step = 1 << j
            new_smooth = np.empty(n, dtype=x.dtype)
            for t in range(n):
                detail = 0.0
                coarse = 0.0
                for l in range(n_taps):
                    idx = (t - step * l) % n
                    detail += h[l] * smooth[idx]
                    coarse += g[l] * smooth[idx]
                out[m, j, t] = detail
                new_smooth[t] = coarse
            smooth = new_smooth
        out[m, levels] = smooth
    return out


@nb.njit(["f8[:, :](f8[:, :, :], f8[:], f8[:])", "f4[:, :](f4[:, :, :], f4[:], f4[:])"], parallel=True, cache=True)
def _imodwt(coefficients, g, h):
    """Inverse pyramid; `coefficients (M, J + 1, N)` -> `(M, N)`."""
    n_traces, n_levels_plus_one, n = coefficients.shape
    levels = n_levels_plus_one - 1
    n_taps = g.shape[0]
    out = np.empty((n_traces, n), dtype=coefficients.dtype)
    for m in nb.prange(n_traces):
        smooth = coefficients[m, levels].copy()
        for j in range(levels - 1, -1, -1):
            step = 1 << j
            new_smooth = np.empty(n, dtype=coefficients.dtype)
            for t in range(n):
                acc = 0.0
                for l in range(n_taps):
                    idx = (t + step * l) % n
                    acc += h[l] * coefficients[m, j, idx] + g[l] * smooth[idx]
                new_smooth[t] = acc
            smooth = new_smooth
        out[m] = smooth
    return out


def modwt(x, wavelet="db4", levels=None):
    """MODWT of `x (..., N)`; returns `(..., levels + 1, N)` with details W_1..W_J then the smooth V_J."""
    x = np.asarray(x)
    dtype = np.float32 if x.dtype == np.float32 else np.float64
    x = x.astype(dtype, copy=False)
    g, h = modwt_filters(wavelet, dtype)
    if levels is None:
        levels = max_levels(x.shape[-1], len(g))
    flat = np.require(x.reshape(-1, x.shape[-1]), requirements=["C", "W"])  # a read-only record is copied
    out = _modwt(flat, g, h, int(levels))
    return out.reshape(x.shape[:-1] + out.shape[1:])


def imodwt(coefficients, wavelet="db4"):
    """Inverse of `modwt`; `coefficients (..., J + 1, N)` -> `(..., N)`, exact for any N."""
    coefficients = np.asarray(coefficients)
    dtype = np.float32 if coefficients.dtype == np.float32 else np.float64
    g, h = modwt_filters(wavelet, dtype)
    flat = np.require(coefficients.astype(dtype, copy=False).reshape((-1,) + coefficients.shape[-2:]),
                      requirements=["C", "W"])
    return _imodwt(flat, g, h).reshape(coefficients.shape[:-2] + coefficients.shape[-1:])


class MODWTOperator(ParameterStateMixin, BaseModel, extra="allow", validate_assignment=True):
    """MODWT operator (a `TimeFrequencyOperator`): `forward` gives `(..., levels + 1, N)`, the details `W_1..W_J`
    (the finest first) then the smooth `V_J`; `inverse` reconstructs `(..., N)`.

    As a transform of the CATS pipeline the rows are an octave grid of one level per octave (`rows_per_octave`
    1): the frequencies are the levels' centres, descending; `resolve_grid` keeps the levels whose octave band
    overlaps the band asked for; every level is computed anyway (the pyramid), so `restricted` is the operator
    itself; B-E-DATE ignores the boundary coefficients of the coarsest level at both ends (`time_edge`, the
    conservative choice for every row). The pipeline uses the operator with `analytic=True`: `forward` returns
    `W + i H(W)` per level (`H` the Hilbert transform along time, circular like the filtering), whose magnitude
    is the level's envelope, and `inverse` takes the real part. The real coefficients oscillate, so their
    magnitude has a zero twice per period and the trimmed mask breaks into lobes the clustering cannot join
    (measured on synthetic 12 Hz bursts: -2 dB against the noisy input; +19.5 dB on the envelope).
    It also uses `align=True`: the filters are causal, so level j's coefficient at t is built from the samples
    t back to t - L_j + 1 and the level lags the signal by about half its equivalent filter (with db4 at 500 Hz
    +50 samples at level 4, +762 to +883 at level 8, the lag depending on the signal's frequency).
    `forward` then advances every row by `shifts` (Percival and Walden's `T^{-|nu_j|} W_j`, a
    circular shift like the filtering, exactly undone by `inverse`), and the boundary zone `time_edge` halves.
    The least-asymmetric filters ('sym4'..) have a near-linear phase, so their aligned rows are centred within
    two samples; the extremal-phase 'db' filters keep a frequency-dependent residual.

    Arguments:
        wavelet: 'haar', 'db2'..'db10' or 'sym4'..'sym10'.
        levels: number of detail levels J; None picks the largest J whose boundary length
            `L_J = (2^J - 1)(L - 1) + 1` fits the record (then the grid follows the record).
        dt_sec: sampling interval, used by `bands`, `center_frequencies` and `scales`.
        dtype: computation precision ('float64' default; float32 input stays float32 when 'auto').
        analytic: `forward` returns the analytic coefficients (complex, the magnitude is the envelope) and
            `inverse` takes the real part; False gives the MODWT proper (real coefficients, energy preserving).
        align: every row advanced by the energy centroid of its equivalent filter (`shifts`), so the
            coefficients are centred on the signal; False gives the causal MODWT proper.
    """
    name: ClassVar[str] = "MODWT"
    fft_base: ClassVar[bool] = False        # levels: no DC row
    octave_grid: ClassVar[bool] = True      # one level per octave
    rows_per_octave: ClassVar[int] = 1
    circular: ClassVar[bool] = True      # circular filtering: the record's ends meet

    wavelet: str = "db4"
    levels: Union[int, None] = Field(None, ge=1)
    dt_sec: float = 1.0
    dtype: Literal["auto", "float32", "float64"] = "auto"
    analytic: bool = False
    align: bool = False

    @property
    def trimming_dim(self):
        """2 for the analytic coefficients (complex, as the STFT's and the CWT's), 1 for the real ones."""
        return 2 if self.analytic else 1

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._remember_init(kwargs)
        self._set_params()

    def _set_params(self):
        self.g, self.h = modwt_filters(self.wavelet)  # float64 reference filters
        self.filter_length = len(self.g)
        self._resolved_levels = None  # the largest level of the last `resolve_grid` when `levels` is None
        self._shifts = {}  # level count -> the rows' advances (`shifts`)

    def shifts(self, levels=None):
        """Advance of every row when `align` (samples, `levels + 1` values, the smooth last): the energy
        centroid `round(sum(t h_j[t]^2) / sum(h_j[t]^2))` of the row's equivalent filter, the causal MODWT of a
        unit impulse. For the least-asymmetric filters this is Percival and Walden's phase shift `|nu_j|`
        within a sample; the centroid serves every filter. Cached per level count."""
        levels = int(levels if levels is not None else self._coarsest_level())
        if levels not in self._shifts:
            n = edge_samples(levels, self.filter_length) + 1
            impulse = np.zeros((1, n))
            impulse[0, 0] = 1.0
            g, h = modwt_filters(self.wavelet, np.float64)
            rows = _modwt(impulse, g, h, levels)[0]
            t = np.arange(n)
            self._shifts[levels] = np.array([int(round((t * row ** 2).sum() / (row ** 2).sum())) for row in rows])
        return self._shifts[levels]

    # ---- the TimeFrequencyOperator interface ----
    @property
    def fixed_grid(self):
        """The rows are fixed when the level count is; with `levels=None` they follow the record."""
        return self.levels is not None

    @property
    def tf_dt_sec(self):
        """Time step of the frames: the sampling interval (the MODWT is undecimated)."""
        return self.dt_sec

    def _coarsest_level(self):
        if self.levels is not None:
            return int(self.levels)
        return int(self._resolved_levels or 1)

    @property
    def time_edge(self):
        """Frames at each end of the record that B-E-DATE ignores: the boundary coefficients that wrap around
        the record's end, `edge_samples` of the coarsest level for the causal transform (all at the start; the
        same count is ignored at the end, the conservative choice); with `align`, row j's wrapped coefficients
        are the first `L_j - 1 - s_j` and the last `s_j`, so the edge is the largest of those, about half."""
        coarsest, length = self._coarsest_level(), self.filter_length
        if not self.align:
            return int(edge_samples(coarsest, length))
        shifts = self.shifts(coarsest)
        lengths = [edge_samples(j, length) for j in range(1, coarsest + 1)] + [edge_samples(coarsest, length)]
        return int(max(max(l_j - 1 - s_j, s_j) for l_j, s_j in zip(lengths, shifts)))

    def context_samples(self, scales=None):
        """The transient: the wrapped coefficients at each end, `time_edge`."""
        return int(self.time_edge)

    @property
    def itemsize(self):
        """Bytes per coefficient: float32 under 'auto' (the pipeline's signals), else the dtype's size."""
        return np.dtype(np.float32 if self.dtype == "auto" else self.dtype).itemsize

    @property
    def inverse_itemsize(self):
        return self.itemsize  # the inverse returns the coefficients' precision

    @property
    def min_chunk_samples(self):
        """Shortest chunk of a record: twice the boundary length of the coarsest level."""
        return 2 * self.time_edge

    def frequencies(self, n_samples=None):
        return self.center_frequencies(n_samples)

    def scale_grid(self, n_samples=None):
        return self.scales(n_samples)

    def n_frequencies(self, n_samples=None):
        return self.levels_for(n_samples) + 1

    def forward_time_axis(self, n_samples):
        return np.arange(n_samples) * self.dt_sec

    def inverse_time_samples(self, n_frames):
        return n_frames

    def resolve_grid(self, n_samples=None, band_Hz=None, band_scales=None):
        """The levels of a record and the rows the band keeps: with `band_Hz`, every level whose octave band
        overlaps it (the band clipped to the grid); otherwise the levels whose scale lies within `band_scales`
        (a None end keeps that end). The kept rows are contiguous (levels are ordered by frequency)."""
        levels = self.levels_for(n_samples)
        self._resolved_levels = levels
        bands = self.bands(n_samples, levels)
        scales = self.scales(n_samples, levels)
        if band_Hz is not None:
            band = format_interval_by_limits(band_Hz, (float(bands[:, 0].min()), float(bands[:, 1].max())))
            low, high = min(band), max(band)
            rows = np.flatnonzero((bands[:, 1] > low) & (bands[:, 0] < high))
        else:
            band_scales = format_interval_by_limits(band_scales, (0, None))
            low_scale, high_scale = band_scales[0] or 0, band_scales[-1] or scales[-1]
            rows = np.flatnonzero((scales >= low_scale) & (scales <= high_scale))
        if rows.size == 0:
            raise ValueError(f"the band {band_Hz if band_Hz is not None else band_scales} keeps no level of the MODWT")
        kept = slice(int(rows.min()), int(rows.max()) + 1, None)
        return Grid(scales=scales, frequencies=self.center_frequencies(n_samples, levels), kept=kept,
                    band_Hz=(float(bands[kept, 0].min()), float(bands[kept, 1].max())),
                    band_scales=(float(scales[kept.start]), float(scales[kept.stop - 1])), n_samples=n_samples)

    def restricted(self, grid):
        """Every level is computed to reach the coarse ones: the operator itself."""
        return self

    def check_invertible(self):
        return None  # the inverse pyramid is exact for any length

    def forward_work_bytes(self, n_traces, n_rows, n_time):
        """Bytes `forward` allocates beyond the coefficients: the running smooth and its successor per trace
        (`_modwt`); with `analytic`, the real coefficients too and the Hilbert transform's FFT pair (complex,
        one row of every trace at a time)."""
        pyramid = 2.0 * self.itemsize * n_time * n_traces
        if not self.analytic:
            return pyramid
        return pyramid + self.itemsize * n_rows * n_time * n_traces + 4.0 * self.itemsize * n_time * n_traces

    def inverse_work_bytes(self, n_rows, n_time, n_samples):
        """Bytes `inverse` allocates per trace beyond its input: the running smooth, its successor, the output
        (`_imodwt`); with `analytic`, the real part of the coefficients too."""
        pyramid = 3.0 * self.itemsize * n_samples
        return pyramid + (self.itemsize * n_rows * n_time if self.analytic else 0.0)

    def _cast(self, x):
        x = np.asarray(x)
        if self.dtype == "auto":
            return x.astype(np.float32 if x.dtype == np.float32 else np.float64, copy=False)
        return x.astype(np.dtype(self.dtype), copy=False)

    def levels_for(self, n_samples):
        return self.levels if self.levels is not None else max_levels(n_samples, self.filter_length)

    @ReshapeArraysDecorator(dim=2, input_num=1, methodfunc=True, output_num=1, first_shape=True)
    def forward(self, x):
        x = self._cast(x)
        g, h = modwt_filters(self.wavelet, x.dtype)
        levels = int(self.levels_for(x.shape[-1]))
        w = _modwt(np.require(x, requirements=["C", "W"]), g, h, levels)  # a read-only record is copied
        if self.align:
            for row, shift in enumerate(self.shifts(levels)):  # the rows advanced onto the signal
                w[:, row] = np.roll(w[:, row], -int(shift), axis=-1)
        if not self.analytic:
            return w
        out = np.empty(w.shape, dtype=np.result_type(w.dtype, np.complex64))
        for row in range(w.shape[1]):  # one row of every trace at a time: the FFT pair of one row in memory
            out[:, row] = hilbert(w[:, row], axis=-1)
        return out

    @ReshapeArraysDecorator(dim=3, input_num=1, methodfunc=True, output_num=1, first_shape=True)
    def inverse(self, coefficients):
        if np.iscomplexobj(coefficients):
            coefficients = coefficients.real  # the analytic coefficients: the MODWT proper is the real part
        coefficients = self._cast(coefficients)
        if self.align:  # the rows delayed back to the causal transform the pyramid inverts
            shifts = self.shifts(coefficients.shape[1] - 1)
            coefficients = np.stack([np.roll(coefficients[:, row], int(shift), axis=-1)
                                     for row, shift in enumerate(shifts)], axis=1)
        g, h = modwt_filters(self.wavelet, coefficients.dtype)
        return _imodwt(np.require(coefficients, requirements=["C", "W"]), g, h)

    def __mul__(self, x):
        return self.forward(x)

    def __truediv__(self, coefficients):
        return self.inverse(coefficients)

    def edge_samples(self, level):
        """Boundary-affected coefficients at each end of detail level `level` (1-based)."""
        return edge_samples(level, self.filter_length)

    def bands(self, n_samples=None, levels=None):
        """Frequency bands `(low, high)` in Hz: level j spans `[fs / 2^(j+1), fs / 2^j]`; the smooth
        `[0, fs / 2^(J+1)]` comes last."""
        levels = levels if levels is not None else self.levels_for(n_samples)
        fs = 1 / self.dt_sec
        edges = [(fs / 2 ** (j + 1), fs / 2 ** j) for j in range(1, levels + 1)]
        return np.array(edges + [(0.0, fs / 2 ** (levels + 1))])

    def center_frequencies(self, n_samples=None, levels=None):
        """Geometric band centres in Hz (the smooth's centre is its upper edge halved)."""
        bands = self.bands(n_samples, levels)
        centres = np.sqrt(bands[:-1, 0] * bands[:-1, 1])
        return np.append(centres, bands[-1, 1] / 2)

    def scales(self, n_samples=None, levels=None):
        """Physical scales `2^(j-1) dt` of the detail levels and `2^J dt` of the smooth."""
        levels = levels if levels is not None else self.levels_for(n_samples)
        return np.append(2.0 ** np.arange(levels) * self.dt_sec, 2.0 ** levels * self.dt_sec)
