"""STFT on numpy strided framing and scipy.fft.

Reproduces the ssqueezepy STFT conventions used by CATS (`modulated=False`): reflect padding by
`n_fft - 1` samples split around the signal, frames of `n_fft` samples every `hop` samples,
multiplication by the window zero-padded to `n_fft`, one-sided FFT over the frame axis; inverse
by overlap-add with the same window and division by the accumulated squared window. The forward
transform is bit-identical to ssqueezepy; the inverse differs only in float accumulation order.
"""

import numba as nb
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal
from scipy.fft import irfft, rfft


def pad_window(window, n_fft, dtype=np.float32):
    """Window centred and zero-padded to `n_fft`, cast to `dtype`, denormals set to zero."""
    window = np.asarray(window)
    if len(window) > n_fft:
        raise ValueError(f"len(window) = {len(window)} exceeds n_fft = {n_fft}")
    left = (n_fft - len(window)) // 2
    padded = np.pad(window, [left, n_fft - len(window) - left]).astype(dtype)
    padded[np.abs(padded) < np.finfo(dtype).tiny] = 0
    return padded


def n_frames(n_samples, hop):
    """Number of STFT frames for `n_samples` samples with hop `hop` (padding of `n_fft - 1`)."""
    return (n_samples - 1) // hop + 1


def pad_signal(x, n_fft, mode="reflect"):
    """Pad the last axis by `n_fft - 1` samples, the larger share on the left, with a `np.pad` mode
    (`STFTOperator.padtype` mapped by `operators.PAD_MODES`)."""
    extra = n_fft - 1
    right = extra // 2
    left = extra - right
    return np.pad(x, [(0, 0)] * (x.ndim - 1) + [(left, right)], mode=mode)


def stft_fft(x, window, n_fft, hop, dtype=np.float32, workers=-1, padtype="reflect"):
    """Forward STFT of `x (..., N)`; returns `(..., n_fft // 2 + 1, n_frames)`.

    `window` must already be padded to `n_fft` (see `pad_window`). `x` is cast to `dtype`; `padtype` is the
    `np.pad` mode of the edges (`pad_signal`).
    """
    x = np.asarray(x).astype(dtype, copy=False)
    frames = sliding_window_view(pad_signal(x, n_fft, padtype), n_fft, axis=-1)
    frames = frames[..., ::hop, :][..., :n_frames(x.shape[-1], hop), :] * window
    return np.swapaxes(rfft(frames, axis=-1, workers=workers), -1, -2)


@nb.njit(["f4[:, :](f4[:, :, :], f4[:], i8, i8)", "f8[:, :](f8[:, :, :], f8[:], i8, i8)"],
         parallel=True, cache=True)
def _overlap_add(frames, weights, hop, n_out):
    """Overlap-add `frames (M, n_frames, n_fft)` weighted by `weights (n_fft,)` into `(M, n_out)`.

    Frames are accumulated in increasing frame order, as ssqueezepy does, so results agree bitwise.
    """
    n_traces, n_frames_, n_fft = frames.shape
    out = np.zeros((n_traces, n_out), dtype=frames.dtype)
    for m in nb.prange(n_traces):
        for t in range(n_frames_):
            start = t * hop
            for r in range(n_fft):
                out[m, start + r] += frames[m, t, r] * weights[r]
    return out


@nb.njit("f8[:](f8[:], i8, i8, i8)", cache=True)
def _window_norm(weights, hop, n_frames_, n_out):
    norm = np.zeros(n_out, dtype=np.float64)
    n_fft = len(weights)
    for t in range(n_frames_):
        start = t * hop
        for r in range(n_fft):
            norm[start + r] += weights[r]
    return norm


def window_norm(window, hop, n_frames_, n_samples, win_exp=1):
    """Accumulated `window ** (win_exp + 1)` over all frame positions, length `n_samples + n_fft - 1`."""
    weights = np.asarray(window, dtype=np.float64) ** (win_exp + 1)
    return _window_norm(weights, int(hop), int(n_frames_), int(n_samples + len(window) - 1))


_NORM_CACHE = {}
_NORM_CACHE_SIZE = 8


def cached_window_norm(window, hop, n_frames_, n_samples, win_exp=1):
    """`window_norm` memoised on (window, hop, n_frames, n_samples, win_exp); a few entries kept."""
    key = (np.asarray(window).tobytes(), int(hop), int(n_frames_), int(n_samples), int(win_exp))
    norm = _NORM_CACHE.get(key)
    if norm is None:
        if len(_NORM_CACHE) >= _NORM_CACHE_SIZE:
            del _NORM_CACHE[next(iter(_NORM_CACHE))]
        norm = _NORM_CACHE[key] = window_norm(window, hop, n_frames_, n_samples, win_exp)
    return norm


def istft_fft(coefficients, window, n_fft, hop, n_samples, win_exp=1, workers=-1, norm=None):
    """Inverse STFT of `coefficients (..., n_fft // 2 + 1, n_frames)`; returns `(..., n_samples)`.

    Overlap-add of the inverse frames weighted by `window ** win_exp`, divided by the accumulated
    `window ** (win_exp + 1)` (`norm`, computed here when not given), cropped by `n_fft // 2` on
    the left and `(n_fft - 1) // 2` on the right. All traces are processed at once.
    """
    # (..., n_frames, n_fft): the frame axis last gives contiguous frames for the kernel
    frames = irfft(np.swapaxes(coefficients, -1, -2), n=n_fft, axis=-1, workers=workers)
    batch_shape, n_frames_ = frames.shape[:-2], frames.shape[-2]
    frames = np.ascontiguousarray(frames.reshape((-1, n_frames_, n_fft)))
    weights = np.ones(n_fft, dtype=frames.dtype) if win_exp == 0 else np.asarray(window, dtype=frames.dtype) ** win_exp

    out = _overlap_add(frames, np.ascontiguousarray(weights), int(hop), int(n_samples + n_fft - 1))
    out = out.reshape(batch_shape + (out.shape[-1],))

    if norm is None:
        norm = cached_window_norm(window, hop, n_frames_, n_samples, win_exp)
    tiny = np.finfo(out.dtype).tiny
    if norm.min() < tiny:
        nonzero = norm > tiny
        out[..., nonzero] /= norm[nonzero]
    else:
        out /= norm
    return out[..., n_fft // 2:out.shape[-1] - (n_fft - 1) // 2]


def check_nola(window, hop):
    """Warn like ssqueezepy when the window fails the non-zero overlap-add condition."""
    import warnings
    if hop > len(window):
        warnings.warn("hop exceeds the window length; STFT not invertible")
    elif not signal.check_NOLA(window, len(window), len(window) - hop):
        warnings.warn("window fails the non-zero overlap-add (NOLA) condition; STFT not invertible")
