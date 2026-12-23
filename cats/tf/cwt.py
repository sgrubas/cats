"""Continuous wavelet transform on numpy, scipy.fft and numba.

Forward: reflect-pad the signal to the next power of two above `2 ** (1 + round(log2 N))`, FFT,
multiply by the wavelet's Fourier transform `psi(scale * xi)` for every scale (Nyquist bin halved),
inverse FFT, crop. Scale grids, frequency mapping and the wavelet functions follow ssqueezepy
0.6.6 step by step so that coefficients agree to float32 rounding (tests/test_cwt_backend.py).

Two inverses:
    `icwt_dual` (default): Mallat's dual-frame reconstruction for a discrete set of scales,
        `X(w) = sum_k conj(psi(s_k w)) W_k(w) / sum_k |psi(s_k w)|^2`, `x = 2 Re ifft(X)` for an
        analytic wavelet and a real signal. Exact wherever the frame bound `sum_k |psi|^2` is
        positive (a floor excludes uncovered frequencies) and the least-squares reconstruction
        when coefficients have been modified. The coefficient rows are extended into the
        forward's padding by conjugate reflection, which is what the CWT of the reflect-padded
        signal looks like for a wavelet with a real spectrum (Hermitian in time).
    `icwt` (ssqueezepy parity): the one-integral reconstruction `x = (2 / C_psi) * dlog(scale) *
        sum_scales Re(W) / norm(scale)`, `C_psi = int conj(psi(w)) / w dw`. Pointwise in time, so
        boundary-safe, but it assumes `sum_k psi(s_k w)` is constant, which fails near Nyquist
        for ssqueezepy's scale bounds (0.86 of the constant at Nyquist: a 240 Hz tone at
        fs = 500 Hz comes back at 0.89 amplitude).

References:
    Mallat, S. (2009). A Wavelet Tour of Signal Processing, 3rd ed. Academic Press, sec. 4.3
        (CWT, Theorem 4.4) and sec. 5.1 (frames, dual wavelet reconstruction, Theorem 5.11).
    Daubechies, I. (1992). Ten Lectures on Wavelets. SIAM, ch. 2 (single-integral inverse) and
        ch. 3 (frames).
    Goupillaud, P., Grossmann, A., Morlet, J. (1984). Cycle-octave and related transforms in
        seismic signal analysis. Geoexploration 23, 85-102.  (Morlet wavelet)
    Torrence, C., Compo, G. P. (1998). A practical guide to wavelet analysis. Bull. Amer. Meteor.
        Soc. 79, 61-78.  (reconstruction as a sum over scales, admissibility)
    Olhede, S. C., Walden, A. T. (2002). Generalized Morse wavelets. IEEE Trans. Signal Process.
        50, 2661-2670; Lilly, J. M., Olhede, S. C. (2012). Generalized Morse wavelets as a
        superfamily of analytic wavelets. IEEE Trans. Signal Process. 60, 6036-6041.
    Ricker, N. (1953). The form and laws of propagation of seismic wavelets. Geophysics 18, 10-40.
    Thakur, G., Brevdo, E., Fuckar, N. S., Wu, H.-T. (2013). The Synchrosqueezing algorithm for
        time-varying spectral analysis. Signal Processing 93, 1079-1094.  (log-scale conventions)
    Muradeli, J. (2020). ssqueezepy, https://github.com/OverLordGoldDragon/ssqueezepy.  (software)
"""

import warnings
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np
from scipy import integrate
from scipy.fft import fft, ifft

PI = np.pi

# ----------------------------------------------------------------------------- wavelet functions
@nb.njit(["f4[:](f4[:], f4, f4, f4)", "f8[:](f8[:], f8, f8, f8)"], parallel=True, cache=True)
def _morlet(w, mu, ks, c1):
    out = np.empty_like(w)
    for i in nb.prange(w.shape[0]):
        out[i] = c1 * (np.exp(-0.5 * (w[i] - mu) ** 2) - ks * np.exp(-0.5 * w[i] ** 2))
    return out


@nb.njit(["f4[:](f4[:], f4, f4, f4, f4)", "f8[:](f8[:], f8, f8, f8, f8)"], parallel=True, cache=True)
def _gmw_l1(w, gamma, beta, wc, wcl):
    out = np.empty_like(w)
    for i in nb.prange(w.shape[0]):
        if w[i] > 0:
            out[i] = 2 * np.exp(-beta * wcl + wc ** gamma + beta * np.log(w[i]) - w[i] ** gamma)
        else:
            out[i] = 0
    return out


@nb.njit(["f4[:](f4[:], f4, f4, f4)", "f8[:](f8[:], f8, f8, f8)"], parallel=True, cache=True)
def _cmhat(w, mu, s, c1):
    out = np.empty_like(w)
    for i in nb.prange(w.shape[0]):
        d = w[i] - mu
        out[i] = c1 * (s ** 2.5 * d * d * np.exp(-s * s * d * d / 2)) if d >= 0 else 0
    return out


class Wavelet:
    """Analytic wavelet defined by its Fourier transform on angular frequency `w >= 0`.

    `spec` is a name or `(name, params)`: `'morlet'` (`mu`, default 13.4), `'gmw'` (`gamma` 3,
    `beta` 60, L1 "bandpass" normalisation), `'ricker'` (Mexican hat, `sigma` 1) or `'cmhat'`
    (ssqueezepy's shifted complex Mexican hat, `mu` 1, `s` 1). Parameters and evaluations use
    `dtype` (float32 by default, as ssqueezepy).
    """

    def __init__(self, spec, dtype=np.float32, l1_norm=True):
        if isinstance(spec, tuple):
            name, params = spec[0], dict(spec[1])
        else:
            name, params = spec, {}
        name = name.lower()
        self.name, self.params, self.dtype = name, params, np.dtype(dtype)
        cast = self.dtype.type
        if name == "morlet":
            mu = params.get("mu", 13.4)
            cs = (1 + np.exp(-mu ** 2) - 2 * np.exp(-3 / 4 * mu ** 2)) ** (-0.5)
            self._args = (cast(mu), cast(np.exp(-0.5 * mu ** 2)), cast(np.sqrt(2) * cs * PI ** 0.25))
            self._kernel = _morlet
        elif name == "gmw":
            if not l1_norm:
                raise NotImplementedError("the L2 ('energy') normalised Morse wavelet is not ported; use l1_norm=True")
            gamma, beta = params.get("gamma", 3.0), params.get("beta", 60.0)
            wc = (beta / gamma) ** (1 / gamma)
            self._args = (cast(gamma), cast(beta), cast(wc), cast(np.log(wc)))
            self._kernel = _gmw_l1
        elif name in ("ricker", "cmhat"):
            mu = params.get("mu", 0.0 if name == "ricker" else 1.0)
            s = params.get("sigma", params.get("s", 1.0))
            self._args = (cast(mu), cast(s), cast(2 * np.sqrt(2 / 3) * PI ** (-1 / 4)))
            self._kernel = _cmhat
        else:
            raise ValueError(f"unknown wavelet {name!r}; use 'morlet', 'gmw', 'ricker' or 'cmhat'")
        self._peak_w = None

    @property
    def peak_w(self):
        """Angular frequency of the wavelet's spectral peak, found once: the coarse search of `find_maximum`
        polished in float64 to 1e-10 (`scipy.optimize.minimize_scalar`, bounded around the coarse maximum)."""
        if self._peak_w is None:
            from scipy.optimize import minimize_scalar
            coarse, _ = find_maximum(self.fn)
            args = [np.float64(a) for a in self._args]

            def negative(w):
                return -float(np.abs(self._kernel(np.asarray([w], np.float64), *args))[0])

            polished = minimize_scalar(negative, bounds=(max(coarse - 0.01, 1e-9), coarse + 0.01), method="bounded",
                                       options={"xatol": 1e-10})
            self._peak_w = float(polished.x)
        return self._peak_w

    def fn(self, w):
        """`psi(w)` for any array of angular frequencies, evaluated in the wavelet's dtype."""
        w = np.ascontiguousarray(np.asarray(w, dtype=self.dtype).ravel())
        return self._kernel(w, *self._args)

    def __call__(self, scale, N, nohalf=True):
        """`psi(scale * xi_N)` for scalar or 1-D `scale`; Nyquist bin halved when `nohalf=False`."""
        scales = np.atleast_1d(np.asarray(scale, dtype=self.dtype)).reshape(-1, 1)
        grid = scales * xi_grid(N, self.dtype)
        psih = self.fn(grid).reshape(grid.shape)
        if not nohalf and N % 2 == 0:
            psih[:, N // 2] /= 2
        return psih if np.ndim(scale) else psih[0]


def xi_grid(N, dtype=np.float32):
    """Angular frequency grid `2 pi k / N` in FFT order (ssqueezepy `_xifn`)."""
    xi = np.zeros(N, dtype=dtype)
    h = 2 * PI / N
    k = np.arange(N // 2 + 1)
    xi[:N // 2 + 1] = k * h
    xi[N // 2 + 1:] = (np.arange(N // 2 + 1, N) - N) * h
    return xi


def analytic_ifftshift(x):
    """ssqueezepy `aifftshift`: ascending frequency order that keeps the Nyquist bin last for even N."""
    N = len(x)
    if N % 2:
        return np.fft.ifftshift(x)
    out = np.zeros_like(x)
    out[N // 2 - 1:] = x[:N // 2 + 1]
    out[:N // 2 - 1] = x[N // 2 + 1:]
    return out


def p2up(n):
    """Padded length `2 ** (1 + round(log2 n))` and the left/right pad sizes (ssqueezepy `p2up`)."""
    up = int(2 ** (1 + np.round(np.log2(n))))
    n2 = int((up - n) // 2)
    n1 = int(up - n - n2)
    return up, n1, n2


# ----------------------------------------------------------------------------- scale grid
def find_maximum(fn, step_size=1e-3, steps_per_search=10000, step_start=0, step_limit=1000, min_value=-1):
    largest_max, input_value = min_value, None
    increment = int(steps_per_search * step_size)
    search_idx = 0
    while True:
        start = step_start + increment * search_idx
        values = np.linspace(start, start + increment, steps_per_search, endpoint=False)
        outputs = np.abs(fn(values))
        output_max = outputs.max()
        if output_max > largest_max:
            largest_max = output_max
            input_value = values[np.argmax(outputs)]
        elif output_max < largest_max:
            break
        search_idx += 1
        if values.max() > step_limit:
            raise ValueError("could not find the wavelet maximum")
    return input_value, largest_max


def find_first_occurrence(fn, value, step_size=1e-3, steps_per_search=10000, step_start=0, step_limit=1000):
    increment = int(steps_per_search * step_size)
    search_idx, limit_exceeded = 0, False
    while True:
        start = step_start + increment * search_idx
        values = np.linspace(start, start + increment, steps_per_search, endpoint=False)
        if values.max() > step_limit:
            limit_exceeded = True
            values = np.clip(values, None, step_limit)
        outputs = np.abs(fn(values))
        max_diff = np.abs(np.diff(outputs)).max()
        if np.any(np.abs(outputs - value) <= max_diff):
            idx = np.argmin(np.abs(outputs - value))
            break
        search_idx += 1
        if limit_exceeded:
            raise ValueError(f"could not find a frequency where the wavelet equals {value}")
    return values[idx], outputs[idx]


def find_min_scale(wavelet, cutoff=-0.5):
    w_peak, peak = find_maximum(wavelet.fn)
    start, limit = (w_peak, 10 * w_peak) if cutoff > 0 else (0, w_peak)
    w_cutoff, _ = find_first_occurrence(wavelet.fn, value=abs(cutoff) * peak, step_start=start, step_limit=limit)
    return w_cutoff / PI


def find_max_scale_alt(wavelet, N, min_cutoff=0.6):
    w_peak, peak = find_maximum(wavelet.fn)
    w_cutoff, _ = find_first_occurrence(wavelet.fn, value=min_cutoff * peak, step_start=0, step_limit=w_peak)
    w_ltp = np.arange(w_cutoff, w_peak, step=1 / N)
    div_size = (w_peak - w_ltp[:-1]) * 2
    n_divs = w_ltp[:-1] / div_size
    idx = np.where(np.diff(n_divs % 1) < -0.8)[0][0]
    div_scale = div_size[idx + 1]
    return div_scale / (PI / (N / 2))


def center_frequency_peak(wavelet, scale, N):
    """Angular frequency of the wavelet's spectral peak at `scale` on the N-point grid (`kind='peak'`)."""
    w = analytic_ifftshift(xi_grid(N, np.float64))
    psih = wavelet.fn(np.asarray(scale, dtype=wavelet.dtype) * w)
    return float(w[np.argmax(np.abs(psih) ** 2)])


def find_max_scale(wavelet, N, bin_loc=2, bin_amp=1):
    wc_ct, _ = find_maximum(wavelet.fn)
    scale_ct = (4 / PI) * wc_ct
    psih = wavelet(scale_ct, N)[:N // 2 + 1]
    xi = np.asarray(scale_ct, dtype=wavelet.dtype) * xi_grid(N, wavelet.dtype)
    midx = np.argmax(psih)
    w_bin = xi[np.where(psih[:midx] < psih.max() * bin_amp)[0][-1]]
    return scale_ct * (w_bin / xi[bin_loc])


def scale_bounds(wavelet, N, preset=None, use_padded_N=True):
    """(min_scale, max_scale) of ssqueezepy `cwt_scalebounds` for `preset` None or 'maximal'."""
    M = p2up(N)[0] if use_padded_N else N
    min_scale = find_min_scale(wavelet, cutoff=-0.5)
    if preset == "maximal":
        max_scale = find_max_scale(wavelet, M, bin_loc=2, bin_amp=1)
    else:
        max_scale = find_max_scale_alt(wavelet, M, min_cutoff=0.6)
    return min_scale, max_scale


def find_downsampling_scale(wavelet, scales, span=5, tol=3, nonzero_th=0.02, nonzero_tol=4.0, N=2048):
    """First scale index at which `span` consecutive wavelets are too dense in frequency
    (ssqueezepy `find_downsampling_scale`, method 'sum'); None when no such index exists."""
    psih = wavelet(np.asarray(scales, dtype=np.float64).ravel(), N)[:, :N // 2]
    n_groups = len(psih) - span - 1
    if n_groups <= 0:
        return None
    i = n_groups - 1
    for i in range(n_groups):
        group = psih[i:i + span]
        nonzeros = group > nonzero_th * group.max(axis=1)[:, None]
        if nonzeros.sum() / span > nonzero_tol:
            continue
        peaks = np.where(group == group.max(axis=1)[:, None])
        joint_peak = np.argmax(np.prod(group, 0))
        if np.abs(peaks[1] - joint_peak).sum() < tol:
            break
    return i if i < n_groups - 1 else None


def make_scales(N, wavelet, nv=32, scaletype="log", downsample=4):
    """`'log'`: `2 ** (k / nv)` between the scale bounds; `'linear'`: same range, linear steps;
    `'log-piecewise'`: 'maximal' bounds, log grid downsampled by `downsample` above the index
    where the wavelets become too dense (ssqueezepy `make_scales`)."""
    min_scale, max_scale = scale_bounds(wavelet, N, preset="maximal" if scaletype == "log-piecewise" else None)
    na = int(np.ceil(nv * np.log2(max_scale / min_scale)))
    mn_pow = int(np.floor(nv * np.log2(min_scale)))
    mx_pow = mn_pow + na
    if scaletype == "log":
        return 2 ** (np.arange(mn_pow, mx_pow) / nv)
    if scaletype == "log-piecewise":
        scales = 2 ** (np.arange(mn_pow, mx_pow) / nv)
        idx = find_downsampling_scale(wavelet, scales)
        if idx is not None:
            scales = np.hstack([scales[:idx], scales[idx + downsample - 1::downsample]])
        return scales
    if scaletype == "linear":
        lo, hi = 2 ** (mn_pow / nv), 2 ** (mx_pow / nv)
        return np.linspace(lo, hi, int(np.ceil(hi / lo)))
    raise NotImplementedError(f"scales {scaletype!r} are not ported; use 'log', 'log-piecewise', 'linear' or an array")


def logscale_transition_idx(scales):
    """Index where a log-piecewise grid changes its voices per octave; None for a plain log grid."""
    scales = np.asarray(scales, dtype=np.float64).ravel()
    if len(scales) < 4:
        return None
    diff2 = np.abs(np.diff(np.log(scales), 2))
    idx = int(np.argmax(diff2)) + 2
    diff2_max = diff2.max()
    diff2[idx - 2] = 0
    if not diff2_max > 100 * np.abs(diff2).mean():
        return None
    if not np.all(np.abs(diff2) < 1e-14):
        return None
    return idx


def infer_scaletype(scales):
    """('log', nv), ('linear', None) or ('log-piecewise', None) for an explicit scale array."""
    scales = np.asarray(scales, dtype=np.float64).ravel()
    log_steps = np.diff(np.log2(scales))
    if len(scales) < 3 or np.mean(np.abs(np.diff(np.log(scales), 2))) < 4e-15:
        nv = int(np.round(1 / log_steps[0])) if len(scales) > 1 else 1
        return "log", nv
    if np.mean(np.abs(np.diff(scales, 2))) < 4e-12:
        return "linear", None
    if logscale_transition_idx(scales) is not None:
        return "log-piecewise", None
    raise ValueError("scales must be log-spaced, linear or log-piecewise")


def process_scales(scales, N, wavelet, nv=32):
    """Scale array plus (scaletype, nv) for a string spec or an explicit array."""
    if isinstance(scales, str):
        spec = scales.split(":")[0]
        if spec not in ("log", "linear", "log-piecewise"):
            raise NotImplementedError(f"scales {scales!r} are not ported; use 'log', 'log-piecewise', 'linear' or an array")
        return make_scales(N, wavelet, nv=nv, scaletype=spec), spec, (nv if spec == "log" else None)
    scales = np.asarray(scales, dtype=np.float64).ravel()
    scaletype, nv_inferred = infer_scaletype(scales)
    return scales, scaletype, nv_inferred


# ----------------------------------------------------------------------------- frequencies
def peak_bins(wavelet, scales, n_padded):
    """FFT bin of the spectral peak of every scale on an `n_padded`-point grid, in closed form: the wavelets of
    the port are unimodal, so the peak of `psi(scale * xi)` sits at `xi = peak_w / scale`, bin
    `peak_w * n_padded / (2 pi scale)`, clipped to `[1, n_padded // 2]` (DC and Nyquist, where the grid's
    smallest and largest scales fall). Equal to the `argmax` over the evaluated grid within the float32 plateau
    of the peak (at most 1e-4 of `n_padded` bins, measured on the four wavelets up to 2^18 samples),
    without the `(n_scales, n_padded)` evaluation, which takes 5.1 GB and 7.6 s for 306 scales and 2^20 samples."""
    scales = np.asarray(scales, dtype=np.float64).ravel()
    bins = np.rint(wavelet.peak_w * n_padded / (2 * PI * scales))
    return np.clip(bins, 1, n_padded // 2).astype(np.int64)


def scale_to_freq(scales, wavelet, N, fs=1.0):
    """Peak frequency in Hz of each scale on the padded grid of `N` samples (ssqueezepy `scale_to_freq`, from
    `peak_bins`)."""
    Npad = p2up(N)[0]
    return peak_bins(wavelet, scales, Npad) / Npad * fs


def freq_to_scale(freqs, wavelet, N, fs=1.0, n_search_scales=None):
    """Log-spaced scales whose peak frequencies span `freqs` (ssqueezepy `freq_to_scale`, kind 'peak')."""
    freqs = np.asarray(freqs, dtype=np.float64) / fs
    if not (np.all(freqs >= 0) and freqs.max() <= 0.5 and freqs.max() == freqs[-1] and freqs.min() == freqs[0]):
        raise ValueError("freqs must be non-negative, increasing from the first to the last entry, at most fs/2")
    M = len(freqs)
    n_search_scales = n_search_scales or 10 * M
    smin, smax = scale_bounds(wavelet, N, preset="maximal", use_padded_N=False)
    search = np.logspace(np.log2(smin), np.log2(smax), n_search_scales, base=2)
    f_from_scales = np.array([min(max(center_frequency_peak(wavelet, s, N), 0), PI) for s in search]) / (2 * PI)
    smax = search[np.argmin(np.abs(f_from_scales - freqs.min()))]
    smin = search[np.argmin(np.abs(f_from_scales - freqs.max()))]
    return np.logspace(np.log2(smax), np.log2(smin), M, base=2)


# ----------------------------------------------------------------------------- admissibility
@nb.njit("i8(f8[:], f8)", cache=True)
def _min_neglect_idx(arr, th):
    i = 0
    for i in range(arr.shape[0]):
        if arr[i] < th:
            return i
    return i


def integrate_analytic(int_fn):
    """Integral of `int_fn` over (0, inf) by the ssqueezepy scheme: log grid near zero plus a linear grid."""
    t_near = np.logspace(-15, -1, 1000)
    int_nz = integrate.trapezoid(int_fn(t_near), t_near)
    for m, mxlim in zip([1, 1, 4, 8], [1, 20, 80, 160]):
        t = np.linspace(mxlim, 0.1, 10000 * m, endpoint=False)[::-1].copy()
        arr = int_fn(t)
        max_idx = int(np.argmax(arr))
        neglect = _min_neglect_idx(np.ascontiguousarray(np.abs(arr[max_idx:]), dtype=np.float64), 1e-15) + max_idx
        if (len(t) - neglect > 1000 * m) and np.sum(np.abs(arr)) > 1e-5:
            break
    else:
        if int_nz < 1e-5:
            raise ValueError("could not find converging bounds of integration for the admissibility constant")
    return integrate.trapezoid(arr[:neglect], t[:neglect]) + int_nz


def admissibility_constant(wavelet):
    """`C_psi = int conj(psi(w)) / w dw` used by the one-integral inverse (ssqueezepy `adm_ssq`)."""
    value = integrate_analytic(lambda w: np.conj(wavelet.fn(w)) / w)
    return value.real if abs(np.imag(value)) < 1e-15 else value


# ----------------------------------------------------------------------------- transforms
@nb.njit(["void(c8[:, :, :], f4[:, :], c8[:, :])", "void(c16[:, :, :], f8[:, :], c16[:, :])"],
         parallel=True, cache=True)
def _multiply_spectra(out, psih, xh):
    """`out[m, s, k] = psih[s, k] * xh[m, k]` into a preallocated buffer."""
    for m in nb.prange(out.shape[0]):
        for s in range(out.shape[1]):
            for k in range(out.shape[2]):
                out[m, s, k] = psih[s, k] * xh[m, k]


@nb.njit(["void(c8[:, :, :], c8[:, :, :], i8)", "void(c16[:, :, :], c16[:, :, :], i8)"], parallel=True, cache=True)
def _crop_into(out, full, left):
    """`out[m, s, t] = full[m, s, left + t]`: drop the padding."""
    for m in nb.prange(out.shape[0]):
        for s in range(out.shape[1]):
            for t in range(out.shape[2]):
                out[m, s, t] = full[m, s, left + t]


def _fft_rows(buffer, n_threads, inverse=False):
    """FFT (or inverse FFT) along the last axis, rows shared between threads (pocketfft releases
    the GIL; scipy's own `workers` did not parallelise batches on the reference machine)."""
    transform = ifft if inverse else fft
    flat = buffer.reshape(-1, buffer.shape[-1])
    result = np.empty_like(flat)
    bounds = np.linspace(0, flat.shape[0], max(min(n_threads, flat.shape[0]), 1) + 1).astype(int)

    def run(a, b):
        result[a:b] = transform(flat[a:b], axis=-1, workers=1)

    with ThreadPoolExecutor(len(bounds) - 1) as pool:
        list(pool.map(lambda ab: run(*ab), zip(bounds[:-1], bounds[1:])))
    return result.reshape(buffer.shape)


SCALES_PER_CHUNK = 64  # scales per FFT chunk of `cwt` and `icwt_dual`: bounds the padded buffers to (traces, 64, up) complex


def cwt(x, wavelet, scales, scales_per_chunk=SCALES_PER_CHUNK, n_threads=None):
    """CWT of `x (M, N)` for `scales (S,)`; returns `(M, S, N)` complex in the wavelet's dtype.

    Per chunk of scales: wavelet spectra (numba), product with the signal spectrum into a
    reused buffer (numba), threaded inverse FFT, crop of the padding (numba).
    """
    x = np.asarray(x, dtype=wavelet.dtype)
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D (traces, samples), got shape {x.shape}")
    n_traces, N = x.shape
    up, n1, n2 = p2up(N)
    n_threads = n_threads or nb.get_num_threads()
    xh = np.ascontiguousarray(fft(np.pad(x, [(0, 0), (n1, n2)], mode="reflect"), axis=-1))
    scales = np.asarray(scales, dtype=np.float64).ravel()
    complex_dtype = np.result_type(wavelet.dtype, np.complex64)
    chunk_size = max(min(int(scales_per_chunk), len(scales)), 1)
    out = np.empty((n_traces, len(scales), N), dtype=complex_dtype)
    buffer = np.empty((n_traces, chunk_size, up), dtype=complex_dtype)
    for start in range(0, len(scales), chunk_size):
        chunk = scales[start:start + chunk_size]
        psih = np.ascontiguousarray(wavelet(chunk, up, nohalf=False))  # (chunk, up), Nyquist halved
        product = buffer[:, :len(chunk), :]
        _multiply_spectra(product, psih, xh)
        _crop_into(out[:, start:start + len(chunk), :], _fft_rows(product, n_threads, inverse=True), n1)
    return out


@nb.njit(["f8[:, :](c8[:, :, :], f8[:])", "f8[:, :](c16[:, :, :], f8[:])"], parallel=True, cache=True)
def _sum_real_over_scales(W, inverse_norm):
    """`sum_s Re(W[m, s, :]) * inverse_norm[s]`, accumulated in float64 for every input precision."""
    n_traces, n_scales, n = W.shape
    out = np.zeros((n_traces, n), dtype=np.float64)
    for m in nb.prange(n_traces):
        for s in range(n_scales):
            factor = inverse_norm[s]
            for t in range(n):
                out[m, t] += W[m, s, t].real * factor
    return out


@nb.njit(["void(c8[:, :, :], c8[:, :, :], i8)", "void(c16[:, :, :], c16[:, :, :], i8)"], parallel=True, cache=True)
def _conjugate_reflect_pad(out, W, left):
    """`out[..., left:left+N] = W`, the rest filled by conjugate reflection about the ends
    (periodic with period `2 (N - 1)`, so the pad may exceed `N`)."""
    n_traces, n_scales, n = W.shape
    total = out.shape[-1]
    period = 2 * (n - 1)
    for m in nb.prange(n_traces):
        for s in range(n_scales):
            for t in range(total):
                i = t - left
                if 0 <= i < n:
                    out[m, s, t] = W[m, s, i]
                else:
                    i = abs(i) % period if period > 0 else 0
                    if i >= n:
                        i = period - i
                    out[m, s, t] = np.conj(W[m, s, i])


@nb.njit(["void(c16[:, :], f8[:], c8[:, :, :], f4[:, :])", "void(c16[:, :], f8[:], c16[:, :, :], f8[:, :])"],
         parallel=True, cache=True)
def _accumulate_dual(numerator, coverage, Wh, psih):
    """`numerator[m, k] += sum_s psih[s, k] Wh[m, s, k]` and `coverage[k] += sum_s psih[s, k]^2`,
    both in float64; parallel over blocks of frequency bins so each thread owns its accumulators."""
    n_traces, n_scales, n_bins = Wh.shape
    block = 4096
    for b in nb.prange((n_bins + block - 1) // block):
        k0 = b * block
        k1 = min(k0 + block, n_bins)
        for s in range(n_scales):
            for k in range(k0, k1):
                p = np.float64(psih[s, k])
                coverage[k] += p * p
            for m in range(n_traces):
                for k in range(k0, k1):
                    numerator[m, k] += np.float64(psih[s, k]) * Wh[m, s, k]


def icwt_dual(W, wavelet, scales, floor=1e-2, x_mean=0.0, scales_per_chunk=SCALES_PER_CHUNK, n_threads=None):
    """Dual-frame inverse CWT of `W (M, S, N)` (Mallat, Theorem 5.11); returns `(M, N)` real.

    `x^ = sum_s conj(psi_s^) W_s^ / sum_s |psi_s^|^2` with the wavelet spectra of the forward
    transform, per chunk of scales: conjugate-reflect padding of the coefficients (numba),
    threaded FFT, accumulation of numerator and frame function in float64 (numba). Frequencies
    where the frame function is below `floor` times its maximum are not covered by the scale
    grid and are set to zero; the mean is added back through `x_mean`.
    """
    n_traces, n_scales, N = W.shape
    up, n1, n2 = p2up(N)
    n_threads = n_threads or nb.get_num_threads()
    scales = np.asarray(scales, dtype=np.float64).ravel()
    numerator = np.zeros((n_traces, up), dtype=np.complex128)
    coverage = np.zeros(up, dtype=np.float64)
    chunk_size = max(min(int(scales_per_chunk), n_scales), 1)
    buffer = np.empty((n_traces, chunk_size, up), dtype=W.dtype)
    for start in range(0, n_scales, chunk_size):
        stop = min(start + chunk_size, n_scales)
        psih = np.ascontiguousarray(wavelet(scales[start:stop], up, nohalf=False))
        padded = buffer[:, :stop - start, :]
        _conjugate_reflect_pad(padded, W[:, start:stop, :], n1)
        _accumulate_dual(numerator, coverage, _fft_rows(padded, n_threads), psih)
    keep = coverage > floor * coverage.max()
    spectrum = np.where(keep, numerator / np.where(keep, coverage, 1.0), 0.0)
    x = 2 * np.real(ifft(spectrum, axis=-1))[:, n1:n1 + N] + x_mean
    return x.astype(np.float32 if W.dtype == np.complex64 else np.float64, copy=False)


def icwt(W, wavelet, scales, scaletype, nv=None, l1_norm=True, x_mean=0.0):
    """One-integral inverse CWT of `W (M, S, N)` (ssqueezepy parity); returns `(M, N)` real."""
    scales = np.asarray(scales, dtype=np.float64).ravel()
    if scaletype == "log-piecewise":
        # two log grids with different voices per octave: invert each part with its own step
        idx = logscale_transition_idx(scales)
        if idx is None:
            scaletype, nv = infer_scaletype(scales)
        else:
            parts = []
            for sl in (slice(None, idx), slice(idx, None)):
                part_type, part_nv = infer_scaletype(scales[sl])
                parts.append(icwt(W[..., sl, :], wavelet, scales[sl], part_type, nv=part_nv, l1_norm=l1_norm))
            return parts[0] + parts[1] + np.asarray(x_mean, dtype=parts[0].dtype)
    if scaletype == "log" and nv is None:
        _, nv = infer_scaletype(scales)
    if scaletype == "log":
        norm = np.ones_like(scales) if l1_norm else np.sqrt(scales)
        factor = (2 / admissibility_constant(wavelet)) * np.log(2 ** (1 / nv))
    elif scaletype == "linear":
        norm = scales if l1_norm else scales ** 1.5
        factor = (2 / admissibility_constant(wavelet)) * PI / 4
    else:
        raise NotImplementedError(f"scales {scaletype!r} are not ported")
    real_dtype = np.float32 if W.dtype == np.complex64 else np.float64
    x = _sum_real_over_scales(np.ascontiguousarray(W), (1 / norm).astype(np.float64))
    x *= factor
    x += x_mean
    return x.astype(real_dtype, copy=False)
