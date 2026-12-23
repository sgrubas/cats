"""
    Operators for computing Time-Frequency representations, which are implemented for convenient usage of Forward and
    Inverse transforms from one object. Overrides operators `*` for forward transform, and `/` for inverse.

        STFT operator : Short-Time Fourier Transform
        CWT operator : Continuous Wavelet Transform

    Both implement `TimeFrequencyOperator`, what the CATS pipeline (`cats.pipeline.CATS`) reads from a transform:
    the transforms, the grid facts (a fixed or a length-dependent frequency grid, whether
    bin 0 is the DC bin of an FFT, whether the grid is log-spaced so that octaves are native), the time axes, the
    grid of a record with the rows a band keeps (`resolve_grid`, a `Grid`), the operator restricted to those rows
    (`restricted`, a new operator: the model's own is never written), the transient memory of the transforms, and
    what a chunk must be at least.
"""

import importlib.util
import os
import warnings
from dataclasses import dataclass

import numpy as np
from scipy import signal
from scipy.signal import check_NOLA
from cats.common.lazy_imports import ssq
from cats.tf.stft import check_nola, istft_fft, pad_window, stft_fft
from cats.tf import cwt as cwt_module
from cats.common.arrays import ReshapeArraysDecorator, format_interval_by_limits, give_index_slice_by_limits
from typing import Union, Literal, Any, ClassVar, Protocol, runtime_checkable
from cats.common.parameters import param, ParameterStateMixin
from pydantic import BaseModel

STFT_BACKENDS = ("fft", "scipy", "ssqueezepy", "ssqueezepy_gpu")


@dataclass
class Grid:
    """The rows of a transform for a record of `n_samples` samples and the band kept on them (`resolve_grid`).

    `scales` is None for a fixed grid (the STFT bins), the scale array of a CWT otherwise; `frequencies` is one
    Hz value per row (the bins, or each scale's peak frequency); `kept` is the slice of rows inside the band,
    `band_Hz` that band clipped to the grid, and `band_scales` its `(low, high)` in scales for a CWT (None for
    the STFT). Rows outside `kept` are zeroed by B-E-DATE; `restricted` drops them from the transform."""
    scales: Any
    frequencies: Any
    kept: slice
    band_Hz: tuple
    band_scales: Any
    n_samples: Any


@runtime_checkable
class TimeFrequencyOperator(Protocol):
    """What the CATS pipeline needs from a time-frequency transform; `STFTOperator` and `CWTOperator` implement it.

    Facts (class attributes):
        name: the transform's name in the stage names of the pipeline ('STFT', 'CWT', 'MODWT')
        fixed_grid: True when the frequency grid does not depend on the record length (the STFT bins); False when
            it does (the CWT scales), so the pipeline resolves it per record
        fft_base: True when index 0 of the frequency axis is the DC bin of an FFT (B-E-DATE's frequency grouping)
        octave_grid: True when the frequency axis is log-spaced, so that cluster sizes in octaves are a fixed
            number of rows (the CWT voices, the MODWT levels); False when the clustering converts octaves per row
            (the STFT bins)
        rows_per_octave: rows of an octave grid per octave (the CWT's voices, 1 for the MODWT), None for a
            linear grid
        trimming_dim: dimension of the coefficients' distribution for B-E-DATE (2 for complex coefficients, 1
            for real ones)
    Attributes:
        dt_sec, dtype, itemsize (bytes per real component of a coefficient, what the transforms compute in),
        tf_dt_sec (time step of the frames), time_edge (frames at each end B-E-DATE ignores),
        circular (the transform wraps the record: its coefficients at one end depend on the samples at the other, so
        a chunk at a record's end takes its context from the other end), context_samples(scales) (the transient:
        samples at each end whose coefficients or inverse depend on the padding, what a chunk needs from its
        neighbours), min_chunk_samples (shortest record the
        transform accepts as a chunk, None for no requirement)
    Methods:
        resolve_grid(n_samples, band_Hz, band_scales) -> Grid: the rows of a record and the band kept on them;
        restricted(grid) -> operator: the transform over the kept rows only (a new operator, or the operator
        itself for a fixed grid).
    """
    name: ClassVar[str]
    fixed_grid: ClassVar[bool]
    fft_base: ClassVar[bool]
    octave_grid: ClassVar[bool]
    rows_per_octave: ClassVar[Any]
    trimming_dim: ClassVar[int]
    circular: ClassVar[bool]

    def forward(self, x, /): ...
    def inverse(self, coefficients, /): ...
    def frequencies(self, n_samples=None): ...
    def scale_grid(self, n_samples=None): ...
    def n_frequencies(self, n_samples=None): ...
    def forward_time_axis(self, n_samples): ...
    def inverse_time_samples(self, n_frames): ...
    def resolve_grid(self, n_samples=None, band_Hz=None, band_scales=None): ...
    def restricted(self, grid): ...
    def check_invertible(self): ...
    def context_samples(self, scales=None): ...
    def forward_work_bytes(self, n_traces, n_freqs, n_time): ...
    def inverse_work_bytes(self, n_freqs, n_time, n_samples): ...


# --------------------- STFT transform --------------------- #


PAD_MODES = {"reflect": "reflect", "symmetric": "symmetric", "replicate": "edge", "wrap": "wrap",
             "zero": "constant"}  # `padtype` -> the `np.pad` mode of the `fft` and `scipy` backends


class STFTOperator(ParameterStateMixin, BaseModel, extra="allow", validate_assignment=True):
    """
        STFT operator (a `TimeFrequencyOperator`)
    """
    name: ClassVar[str] = "STFT"
    fixed_grid: ClassVar[bool] = True     # the bins depend on the window and nfft only
    fft_base: ClassVar[bool] = True       # bin 0 is the DC bin
    octave_grid: ClassVar[bool] = False   # linear bins: the clustering converts octaves per row
    rows_per_octave: ClassVar[Any] = None
    trimming_dim: ClassVar[int] = 2       # complex coefficients
    circular: ClassVar[bool] = False    # reflect padding: a record's ends do not meet

    window_specs: Union[float,
                        tuple[str, float],
                        tuple[tuple[str, float], float]] = param(
        ..., stage="stft", level="major", unit="object",
        doc="window length in seconds, (type, length) or ((type, parameter), length)")
    overlap: float = param(0.75, stage="stft", level="major", unit="fraction", ge=0.0, lt=1.0,
                           doc="overlap of consecutive windows")
    dt_sec: float = param(1.0, stage="data", level="major", unit="sec", gt=0.0, doc="sampling interval")
    backend: Literal["fft", "scipy", "ssqueezepy", "ssqueezepy_gpu"] = param(
        "fft", stage="stft", level="secondary", unit="text", doc="STFT implementation")
    dtype: Literal["float32", "float64"] = param("float32", stage="stft", level="secondary", unit="text",
                                                 doc="computation precision of the 'fft' backend")
    nfft: int = param(None, stage="stft", level="secondary", unit="bins",
                      doc="zero-padded length of a window; None picks the next power of two")
    padtype: Literal["reflect", "symmetric", "replicate", "wrap", "zero"] = param(
        'reflect', stage="stft", level="secondary", unit="text", doc="padding of the signal's ends")
    scipy_padded: bool = param(False, stage="stft", level="secondary", unit="bool", doc="scipy backend: padded")
    scipy_detrend: bool = param(False, stage="stft", level="secondary", unit="bool", doc="scipy backend: detrend")
    ssqueezepy_modulated: bool = param(False, stage="stft", level="secondary", unit="bool",
                                       doc="ssqueezepy backend: modulated windows")
    ssqueezepy_win_exp: int = param(1, stage="stft", level="secondary", unit="object",
                                    doc="ssqueezepy backend: window exponent")

    def __init__(self, **kwargs):
        """
            Operator for Short-Term Fourier Transform (STFT) (forward & inverse)

            Arguments:
                window_specs: int / tuple(str, float) : weighting window for STFT
                overlap: float : [0, 1) : overlapping of sliding windows
                dt : float : sampling time (in seconds)
                backend : str : `fft` (default: numpy framing + scipy.fft, same conventions and
                             bit-identical forward transform as `ssqueezepy`), `scipy`
                             (scipy.signal.stft), `ssqueezepy` or `ssqueezepy_gpu` (require the
                             ssqueezepy package; fall back to `fft` with a warning when it is absent)
                dtype : str : computation precision of the `fft` backend, 'float32' (default, as
                             ssqueezepy) or 'float64'
                nfft : int : how many frequency bins for each individual window.
                             If `nfft > len(window)`, then zero-padding is performed.
                             if `nfft < 0`, then `nfft` is rounded to the closest `2**ceil(log2(len(window)))`
                             Default `nfft = len(window)`
                padtype : str : padding type at both ends ('reflect', 'symmetric', 'replicate', 'wrap', 'zero').
                                Default 'reflect'

                scipy_padded : bool : applied for Forward STFT. Default False.
                             Used when `backend = 'scipy'` (see `scipy.signal.stft`)
                scipy_detrend : bool : applied for Forward STFT. Default False.
                             Used when `backend = 'scipy'` (see `scipy.signal.stft`)
                ssqueezepy_modulated : bool : applied for Forward & Inverse STFT. Default False.
                             Used when `backend = 'ssqueezepy'` (see `ssqueezepy.stft` & `ssqueezepy.istft`)
                ssqueezepy_win_exp : int : applied for Inverse STFT. Default `1`.
                             Used when `backend = 'ssqueezepy'` (see `ssqueezepy.stft` & `ssqueezepy.istft`)

        """
        super().__init__(**kwargs)
        self._remember_init(kwargs)
        self._set_params()

    def _set_params(self):
        if self.backend.startswith("ssqueezepy") and importlib.util.find_spec("ssqueezepy") is None:
            warnings.warn(f"STFT backend {self.backend!r} needs the ssqueezepy package, which is not "
                          f"installed; using the equivalent 'fft' backend")
            self.backend = "fft"
        self.window = self.define_stft_window(self.window_specs)
        self.nperseg = len(self.window)
        self.noverlap = int(self.overlap * self.nperseg)
        self.hop = (self.nperseg - self.noverlap)
        self.fs = 1 / self.dt_sec

        self.set_nfft()

        self.padedge = self.nperseg // 2
        self.f = np.linspace(0, 0.5 * self.fs, self.nfft // 2 + 1)
        self.df = self.f[1] - self.f[0]

        # STFT Transform settings
        self._set_STFT_kwargs()

    def define_stft_window(self, window):
        if isinstance(window, tuple):
            wtype, length = window
        elif isinstance(window, (int, float)):
            wtype, length = 'ones', window
        else:
            raise ValueError(f"Unknown type of window {type(window)}")

        nperseg = round(length / self.dt_sec)

        if ('one' in wtype) or (len(wtype) == 0) or (wtype is None):
            window = np.ones(nperseg)
        else:
            window = signal.get_window(wtype, nperseg)

        return window

    def set_nfft(self):
        self.nfft = self.nperseg if (self.nfft is None) else self.nfft  # None means nperseg
        if self.nfft < 0:
            self.nfft = 2 ** int(np.ceil(np.log2(self.nperseg)))  # closest biggest power of 2
        else:
            self.nfft = max(self.nfft, self.nperseg)  # biggest of two
        self.nfft = self.nfft + self.nfft % 2  # Always make "even" number

    def _set_STFT_kwargs(self):
        kwargs = {"padded": self.scipy_padded, "detrend": self.scipy_detrend,
                  "modulated": self.ssqueezepy_modulated, "win_exp": self.ssqueezepy_win_exp}
        forw_kw, inv_kw = {}, {}

        # Common parameters
        forw_kw['window'] = inv_kw['window'] = self.window

        if self.backend == 'fft':
            padded = pad_window(self.window, self.nfft, dtype=np.dtype(self.dtype))
            check_nola(self.window, self.hop)
            forw_kw = {'window': padded, 'n_fft': self.nfft, 'hop': self.hop, 'dtype': np.dtype(self.dtype),
                       'padtype': PAD_MODES[self.padtype]}
            inv_kw = {'window': padded, 'n_fft': self.nfft, 'hop': self.hop, 'win_exp': kwargs.get('win_exp', 1)}
        elif self.backend == 'scipy':
            forw_kw['fs'] = inv_kw['fs'] = self.fs
            forw_kw['nfft'] = inv_kw['nfft'] = self.nfft
            forw_kw['nperseg'] = inv_kw['nperseg'] = self.nperseg
            forw_kw['noverlap'] = inv_kw['noverlap'] = self.noverlap
            forw_kw['return_onesided'] = inv_kw['input_onesided'] = True
            forw_kw['padded'] = kwargs.get('padded', False)
            forw_kw['detrend'] = kwargs.get('detrend', False)
            forw_kw['boundary'], inv_kw['boundary'] = None, True
            forw_kw['axis'], inv_kw['time_axis'], inv_kw['freq_axis'] = -1, -1, -2

        elif 'ssq' in self.backend:
            forw_kw['n_fft'] = inv_kw['n_fft'] = self.nfft
            forw_kw['win_len'] = inv_kw['win_len'] = self.nperseg
            forw_kw['hop_len'] = inv_kw['hop_len'] = self.nperseg - self.noverlap
            forw_kw['modulated'] = inv_kw['modulated'] = kwargs.get('modulated', False)
            inv_kw['win_exp'] = kwargs.get('win_exp', 1)
            forw_kw['padtype'], forw_kw['derivative'] = self.padtype, False
            forw_kw['t'], forw_kw['fs'] = None, self.fs

        self.forw_kw = forw_kw
        self.inv_kw = inv_kw

    def padsignal(self, X: np.ndarray):
        """
            Performs padding of `X` to the last axis with `window_length // 2` to the both ends

            X : numpy array : shape (..., N), `N` time samples
        """
        padmode = PAD_MODES[self.padtype]
        if self.backend == 'scipy':
            Y = np.pad(array=X, pad_width=[(0, 0), (self.padedge, self.padedge)], mode=padmode)
            ext_n = (-(Y.shape[-1] - self.nperseg) % self.hop) % self.nperseg
            return np.pad(array=Y, pad_width=[(0, 0), (0, ext_n)], mode='constant')
        else:
            return X

    def _forward_backend(self, X):
        """
            Performs Forward STFT

            X : numpy array : shape (M, N), where `M` signals, `N` time samples
        """
        Y = self.padsignal(X)
        if self.backend == 'fft':
            C = stft_fft(Y, **self.forw_kw)
        elif self.backend == 'scipy':
            f, t, C = signal.stft(Y, **self.forw_kw)

        else:
            gpu_status = 'gpu' in self.backend
            os.environ['SSQ_GPU'] = '1' if gpu_status else '0'

            C = ssq.stft(Y, **self.forw_kw)
            if not isinstance(C, np.ndarray):
                C = C.cpu().numpy()

        return C

    def _inverse_backend(self, C):
        """
            Performs Inverse STFT

            C : numpy array : shape (M, Nf, Nt), where `M` spectrograms, `Nf` frequencies, `Nt` time frames
        """
        N = self.inverse_time_samples(C.shape[-1])
        if self.backend == 'fft':
            # float64 output as the previous per-trace wrapper (it filled a float64 buffer)
            X = istft_fft(C, n_samples=N, **self.inv_kw).astype(np.float64, copy=False)
        elif self.backend == 'scipy':
            t, X = signal.istft(C, **self.inv_kw)
        else:
            gpu_status = 'gpu' in self.backend
            os.environ['SSQ_GPU'] = '1' if gpu_status else '0'

            X = np.empty((len(C), N))
            for i, ci in enumerate(C):
                xi = ssq.istft(ci, N=N, **self.inv_kw)
                X[i] = xi if isinstance(xi, np.ndarray) else xi.cpu().numpy()

        return X

    @ReshapeArraysDecorator(dim=2, input_num=1, methodfunc=True, output_num=1, first_shape=True)
    def forward(self, X, /):
        """
            Performs Forward STFT

            X : numpy array : shape (..., N), where `N` time samples.
                              `X` can have any dimesional structure for any number of signals,
                              but the last axis `N` must be `time` axis
        """
        return self._forward_backend(X)

    @ReshapeArraysDecorator(dim=3, input_num=1, methodfunc=True, output_num=1, first_shape=True)
    def inverse(self, C, /):
        """
            Performs Inverse STFT

            C : numpy array : shape (..., Nf, Nt), where `Nf` frequencies, `Nt` time frames.
                              `C` can have any dimensional structure for any number of spectrograms,
                              but the last two axes `Nf` and `Nt` must be `frequency` and `time` axes respectively.
        """
        return self._inverse_backend(C)

    # ---- the TimeFrequencyOperator interface ----
    @property
    def tf_dt_sec(self):
        """Time step of the frames: one hop."""
        return self.hop * self.dt_sec

    @property
    def time_edge(self):
        """Frames at each end of the record that B-E-DATE ignores: half a window."""
        return int(self.nperseg // 2 / self.hop)

    def context_samples(self, scales=None):
        """The transient: one window, the samples at each end of a record whose frames reach the
        padding and whose inverse overlap-add is incomplete; what a chunk needs from its neighbours."""
        return int(self.nperseg)

    @property
    def itemsize(self):
        """Bytes per real component of a coefficient: the operator's precision."""
        return np.dtype(self.dtype).itemsize

    @property
    def inverse_itemsize(self):
        return 8  # `inverse` returns float64

    @property
    def min_chunk_samples(self):
        """Shortest chunk of a record: two windows (B-E-DATE adapts its stationary frame to a shorter record)."""
        return int(max(2 * self.nperseg, 1))

    def frequencies(self, n_samples=None):
        return self.f

    def scale_grid(self, n_samples=None):
        return None

    def n_frequencies(self, n_samples=None):
        return len(self.f)

    def resolve_grid(self, n_samples=None, band_Hz=None, band_scales=None):
        """The fixed bins and the slice of them inside `band_Hz` (clipped to the grid; None keeps every bin);
        `band_scales` does not apply to the STFT."""
        band = format_interval_by_limits(band_Hz, (self.f[0], self.f[-1]))
        band = (min(band), max(band))
        return Grid(scales=None, frequencies=self.f, kept=give_index_slice_by_limits(band, self.df), band_Hz=band,
                    band_scales=None, n_samples=n_samples)

    def restricted(self, grid):
        """The STFT computes every bin: the operator itself."""
        return self

    def check_invertible(self):
        """The inverse STFT needs the nonzero overlap-add (NOLA) condition of the window and hop."""
        if not check_NOLA(self.window, self.nperseg, self.noverlap, tol=1e-10):
            raise ValueError("For inverse STFT, Nonzero Overlap Add (NOLA) is required, currently"
                             " STFT overlap is not enough for the inverse STFT.")

    def forward_time_axis(self, N):
        if self.backend == 'scipy':
            N_padded = N + self.padedge * 2
            N_padded += (-(N_padded - self.nperseg) % self.hop) % self.nperseg
            N_padded += 1 - self.nperseg / 2
            time = np.arange(self.nperseg / 2, N_padded, self.hop) * self.dt_sec
            time -= (self.nperseg / 2) * self.dt_sec
        else:
            N_padded = N - 1
            Nt = N_padded // self.hop + 1
            time = np.arange(Nt) * self.dt_sec * self.hop
        return time

    def inverse_time_samples(self, Nt):
        return (Nt - 1) * self.hop + self.nperseg % 2 + self.hop

    # ---- transient memory of the 'fft' backend, per trace, from shapes ----
    def forward_work_bytes(self, n_traces, n_freqs, n_time):
        """Bytes allocated by `forward` beyond the coefficients: per trace the windowed frames `(n_time, n_fft)`
        in the operator's precision, the rfft input (`tf/stft.py:stft_fft`). Validated: forward STFT
        peak 683 MB = 342 MB coefficients + 342 MB frames."""
        return float(n_traces) * np.dtype(self.dtype).itemsize * n_time * self.nfft

    def inverse_work_bytes(self, n_freqs, n_time, n_samples):
        """Bytes allocated by `inverse` per trace beyond its input: the inverse frames `(n_time, n_fft)`
        (`tf/stft.py:istft_fft`), the overlap-add buffer `(n_samples + n_fft)` in the operator's precision,
        and the float64 output. Validated: 760 MB peak for ten traces with 342 MB of masked
        coefficients = 342 masked + 342 frames + 76 outputs."""
        itemsize = np.dtype(self.dtype).itemsize
        return itemsize * n_time * self.nfft + itemsize * (n_samples + self.nfft) + 8 * n_samples

    def __mul__(self, X):
        return self.forward(X)

    def __truediv__(self, C):
        return self.inverse(C)


class CWTOperator(ParameterStateMixin, BaseModel, extra="allow", validate_assignment=True):
    """
        CWT operator (a `TimeFrequencyOperator`)
    """
    name: ClassVar[str] = "CWT"
    fixed_grid: ClassVar[bool] = False    # the scale grid depends on the record length (`process_scales`)
    fft_base: ClassVar[bool] = False      # scales: no DC bin
    octave_grid: ClassVar[bool] = True    # `nv` voices per octave: a size in octaves is a fixed number of rows
    trimming_dim: ClassVar[int] = 2       # the analytic wavelets give complex coefficients
    circular: ClassVar[bool] = False    # reflect padding: a record's ends do not meet

    dt_sec: float = param(1, stage="data", level="major", unit="sec", gt=0.0, doc="sampling interval")

    # forward CWT params
    wavelet: Union[str, tuple[str, dict]] = param(('morlet', {'mu': 5}), stage="cwt", level="secondary",
                                                  unit="object", doc="wavelet name or (name, parameters)")
    scales: Union[Literal['log', 'log-piecewise', 'linear', 'log:maximal'],
                  tuple[float],
                  list[float],
                  Any] = param('log', stage="cwt", level="secondary", unit="text",
                               doc="scale grid type or explicit scales")
    nv: int = param(32, stage="cwt", level="minor", unit="scales", ge=1, doc="voices per octave (16 or more)")
    l1_norm: bool = param(True, stage="cwt", level="secondary", unit="bool",
                     doc="L1 normalisation of the wavelet (ssqueezepy convention)")
    derivative: bool = param(False, stage="cwt", level="secondary", unit="bool",
                        doc="also return the derivative CWT")
    padtype: Literal['reflect', 'symmetric', 'replicate', 'wrap', 'zero'] = param('reflect', stage="cwt", level="secondary", unit="text",
                     doc="padding of the signal's ends")
    rpadded: bool = param(False, stage="cwt", level="secondary", unit="bool",
                     doc="return the padded transform")
    vectorized: bool = param(True, stage="cwt", level="secondary", unit="bool",
                        doc="vectorised computation over scales")
    astensor: bool = param(True, stage="cwt", level="secondary", unit="bool",
                      doc="ssqueezepy backend: keep tensors")
    cache_wavelet: bool = param(None, stage="cwt", level="secondary", unit="bool",
                           doc="cache the wavelet filters")
    order: Union[int, tuple[int]] = param(0, stage="cwt", level="secondary", unit="object",
                   doc="order of the generalised Morse wavelet")
    average: bool = param(None, stage="cwt", level="secondary", unit="bool",
                     doc="average over orders")
    nan_checks: bool = param(True, stage="cwt", level="secondary", unit="bool",
                        doc="check the input for NaN")
    patience: Union[int, tuple[int, int]] = param(0, stage="cwt", level="secondary", unit="object",
                      doc="ssqueezepy backend: patience of the FFT planner")
    one_int: bool = param(True, stage="inverse", level="secondary", unit="bool",
                     doc="one-integral inverse (ssqueezepy)")
    x_len: int = param(None, stage="inverse", level="secondary", unit="samples",
                   doc="signal length the scales were built for")
    x_mean: float = param(0.0, stage="inverse", level="secondary", unit="object",
                    doc="mean of the signal for the inverse CWT (its zero-frequency component)")

    gpu: bool = param(False, stage="cwt", level="secondary", unit="bool",
                 doc="run on the GPU (ssqueezepy backend)")
    backend: Literal["fft", "ssqueezepy"] = param("fft", stage="cwt", level="secondary", unit="text",
                     doc="'fft': the numpy/scipy/numba port (default); 'ssqueezepy' needs the package")
    dtype: Literal["float32", "float64"] = param("float32", stage="cwt", level="secondary", unit="text",
                   doc="computation precision of the 'fft' backend")
    # 'dual': Mallat's dual-frame reconstruction (exact where the scale grid covers the frequency,
    # least squares for modified coefficients); 'one_integral': ssqueezepy's pointwise formula
    inverse_method: Literal["dual", "one_integral"] = param(
        "dual", stage="inverse", level="secondary", unit="text",
        doc="'dual': Mallat's dual-frame reconstruction; 'one_integral': ssqueezepy's pointwise formula")
    dual_floor: float = param(1e-2, stage="inverse", level="secondary", unit="fraction", ge=0.0, lt=1.0,
                              doc="frame-function floor of the dual inverse, as a fraction of its maximum")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._remember_init(kwargs)
        self._set_params()

    def _set_params(self):
        if self.backend == "ssqueezepy" and importlib.util.find_spec("ssqueezepy") is None:
            warnings.warn("CWT backend 'ssqueezepy' needs the ssqueezepy package, which is not installed; "
                          "using the equivalent 'fft' backend")
            self.backend = "fft"
        if self.backend == "fft":
            unsupported = {"derivative": self.derivative, "rpadded": self.rpadded, "order": self.order,
                           "average": self.average, "padtype != 'reflect'": self.padtype != "reflect",
                           "one_int = False": not self.one_int}
            active = [name for name, flag in unsupported.items() if flag]
            if active:
                raise NotImplementedError(f"CWT backend 'fft' does not support {active}; use backend='ssqueezepy'")
            self._wavelet = cwt_module.Wavelet(self.wavelet, dtype=np.dtype(self.dtype), l1_norm=self.l1_norm)
        self.fs = 1 / self.dt_sec
        self.forward_kw = {"wavelet": self.wavelet,
                           "scales": self.scales,
                           "fs": self.fs,
                           "t": None,
                           "nv": self.nv,
                           "l1_norm": self.l1_norm,
                           "derivative": self.derivative,
                           "padtype": self.padtype,
                           "rpadded": self.rpadded,
                           "vectorized": self.vectorized,
                           "astensor": self.astensor,
                           "cache_wavelet": self.cache_wavelet,
                           "order": self.order,
                           "average": self.average,
                           "nan_checks": self.nan_checks,
                           "patience": self.patience}

        self.inverse_kw = {"wavelet": self.wavelet,
                           "scales": self.scales,
                           "nv": self.nv,
                           "one_int": self.one_int,
                           "x_len": self.x_len,
                           "x_mean": self.x_mean,
                           "padtype": self.padtype,
                           "rpadded": self.rpadded,
                           "l1_norm": self.l1_norm}

    @ReshapeArraysDecorator(dim=2, input_num=1, methodfunc=True, output_num=1, first_shape=True)
    def forward(self, X):
        if self.backend == "fft":
            scales, _, _ = cwt_module.process_scales(self.scales, X.shape[-1], self._wavelet, nv=self.nv)
            return cwt_module.cwt(X, self._wavelet, scales)
        W, *_ = ssq.cwt(X, **self.forward_kw)
        return W

    @ReshapeArraysDecorator(dim=3, input_num=1, methodfunc=True, output_num=1, first_shape=True)
    def inverse(self, W):
        if self.backend == "fft":
            x_len = self.x_len or W.shape[-1]
            scales, scaletype, nv = cwt_module.process_scales(self.scales, x_len, self._wavelet, nv=self.nv)
            if len(scales) != W.shape[-2]:
                raise ValueError(f"{len(scales)} scales for x_len {x_len} but W has {W.shape[-2]}")
            if self.inverse_method == "dual":
                return cwt_module.icwt_dual(W, self._wavelet, scales, floor=self.dual_floor, x_mean=self.x_mean)
            return cwt_module.icwt(W, self._wavelet, scales, scaletype, nv=nv, l1_norm=self.l1_norm,
                                   x_mean=self.x_mean)
        os.environ['SSQ_GPU'] = '1' if self.gpu else '0'
        X = ssq.icwt(W, **self.inverse_kw)
        X = X if isinstance(X, np.ndarray) else X.cpu().numpy()
        return X

    def __mul__(self, X):
        return self.forward(X)

    def __truediv__(self, C):
        return self.inverse(C)

    # ---- the TimeFrequencyOperator interface ----
    @property
    def tf_dt_sec(self):
        """Time step of the frames: the sampling interval (the CWT is not decimated in time)."""
        return self.dt_sec

    @property
    def time_edge(self):
        """Frames at each end of the record that B-E-DATE ignores."""
        return 2

    def context_samples(self, scales=None):
        """The transient: four times the largest scale of the grid in samples, the wavelet's
        envelope at four standard deviations (the reflect padding reaches a coefficient only through the wavelet's
        tails). `scales`: the grid's scales in samples (`RunGrid.scales`), required."""
        if scales is None or len(scales) == 0:
            raise ValueError("the CWT's transient needs the scales of the record's grid")
        return int(np.ceil(4.0 * float(np.max(scales))))

    @property
    def rows_per_octave(self):
        """The voices per octave: a size in octaves is `nv` rows."""
        return self.nv

    @property
    def itemsize(self):
        """Bytes per real component of a coefficient: the operator's precision."""
        return np.dtype(self.dtype).itemsize

    @property
    def inverse_itemsize(self):
        return np.dtype(self.dtype).itemsize  # the dual inverse returns the operator's real precision

    @property
    def min_chunk_samples(self):
        return None  # the transform pads any length to a power of two; the pipeline's cluster length decides

    def frequencies(self, n_samples=None):
        return self.get_frequencies(n_samples)

    def scale_grid(self, n_samples=None):
        return self.get_scales(n_samples)

    def n_frequencies(self, n_samples=None):
        return len(self.get_scales(n_samples))

    def forward_time_axis(self, n_samples):
        return np.arange(n_samples) * self.dt_sec

    def inverse_time_samples(self, n_frames):
        return n_frames

    def resolve_grid(self, n_samples=None, band_Hz=None, band_scales=None):
        """The scale grid of a record of `n_samples`, each scale's peak frequency, and the rows kept by the band:
        with `band_Hz`, the rows from the scale nearest (in log frequency) to the high end to the scale nearest
        the low end, so each end is within half a voice of what was asked (the band is clipped to the grid's
        frequencies first); otherwise the rows between `band_scales` (a None end keeps that end of the grid)."""
        scales = self.get_scales(n_samples)
        freqs = self.get_freqs_from_scales(scales, n_samples)  # descending with the scale
        if band_Hz is not None:
            band = format_interval_by_limits(band_Hz, (float(freqs.min()), float(freqs.max())))
            low, high = min(band), max(band)
            log_freqs = np.log2(np.maximum(freqs, np.finfo(np.float64).tiny))
            first = int(np.abs(log_freqs - np.log2(high)).argmin())
            last = int(np.abs(log_freqs - np.log2(low)).argmin())
            kept = slice(min(first, last), max(first, last) + 1, None)
            band_scales = (float(scales[kept.start]), float(scales[kept.stop - 1]))
        else:
            band_scales = format_interval_by_limits(band_scales, (0, None))
            band_scales = (band_scales[0] or 0, band_scales[-1] or scales[-1])
            kept = slice(int(abs(band_scales[0] - scales).argmin()), int(abs(band_scales[1] - scales).argmin()) + 1,
                         None)
        rows = freqs[kept]
        return Grid(scales=scales, frequencies=freqs, kept=kept, band_Hz=(float(rows.min()), float(rows.max())),
                    band_scales=band_scales, n_samples=n_samples)

    def restricted(self, grid):
        """A new operator over the kept scales of `grid` only (`define_scales_by_bandpass`); this operator and its
        grid are left as they are."""
        return type(self)(**{**self.init_params, "scales": np.asarray(grid.scales)[grid.kept]})

    def check_invertible(self):
        return None  # the dual-frame inverse exists for every scale grid

    # ---- transient memory of the 'fft' backend, from shapes ----
    def _chunk_buffer_bytes(self, n_scales, n_samples):
        """Bytes of one padded chunk `(SCALES_PER_CHUNK, up)` of complex coefficients per trace."""
        up = cwt_module.p2up(n_samples)[0]
        return min(cwt_module.SCALES_PER_CHUNK, n_scales) * up * 2 * np.dtype(self.dtype).itemsize

    def forward_work_bytes(self, n_traces, n_scales, n_samples):
        """Bytes allocated by `forward` beyond the coefficients (`tf/cwt.py:cwt`): per trace the
        padded chunk buffer and its inverse FFT (two complex `(SCALES_PER_CHUNK, up)` arrays) and
        the padded signal spectrum; once, the wavelet spectra of the chunk. Validated:
        333 MB peak for 66 MB of coefficients (3 x 41 x 70000, up 131072): 2 x 129 MB buffers."""
        up = cwt_module.p2up(n_samples)[0]
        itemsize = np.dtype(self.dtype).itemsize
        chunk = self._chunk_buffer_bytes(n_scales, n_samples)
        return n_traces * (2 * chunk + up * 2 * itemsize) + min(cwt_module.SCALES_PER_CHUNK, n_scales) * up * itemsize

    def inverse_work_bytes(self, n_scales, n_time, n_samples):
        """Bytes allocated by the dual `inverse` per trace beyond its input (`tf/cwt.py:icwt_dual`):
        the conjugate-reflect padded chunk and its FFT (two complex `(SCALES_PER_CHUNK, up)` arrays),
        the wavelet spectra of the chunk, the complex128 numerator, coverage and spectrum on the
        padded grid, and the output. Validated: 137 MB peak per single-trace block with
        22 MB of masked coefficients (41 scales, up 131072)."""
        up = cwt_module.p2up(n_samples)[0]
        itemsize = np.dtype(self.dtype).itemsize
        chunk = self._chunk_buffer_bytes(n_scales, n_samples)
        return 2 * chunk + min(cwt_module.SCALES_PER_CHUNK, n_scales) * up * itemsize + 3 * up * 16 + itemsize * n_samples

    def get_scales(self, N):
        if self.backend == "fft":
            return cwt_module.process_scales(self.scales, N, self._wavelet, nv=self.nv)[0]
        return ssq.utils.process_scales(self.scales, N, self.wavelet, nv=self.nv).squeeze()

    def get_frequencies(self, N):
        return self.get_freqs_from_scales(self.get_scales(N), N)

    def get_scales_from_freqs(self, freqs, N):
        if self.backend == "fft":
            return cwt_module.freq_to_scale(np.array(freqs), self._wavelet, N, fs=self.fs)
        return ssq.experimental.freq_to_scale(np.array(freqs), self.wavelet, N, fs=self.fs,
                                              n_search_scales=None, kind='peak', base=2)

    def get_freqs_from_scales(self, scales, N):
        if self.backend == "fft":
            return cwt_module.scale_to_freq(scales, self._wavelet, N, fs=self.fs)
        return ssq.experimental.scale_to_freq(scales, self.wavelet, N,
                                              fs=self.fs, padtype=self.padtype).squeeze()
