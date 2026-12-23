"""Bandpass-filter denoiser baseline (`BandpassDenoiser`)."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from pydantic import BaseModel, Field
from cats.common.status import StatusKeeper
from cats.common.parameters import ParameterStateMixin
from cats.common.arrays import format_index_by_dimensions, format_interval_by_limits, give_index_slice_by_limits
from cats.io.formats import save_model, load_model, save_result, load_result
from typing import Any
from cats.results import CATSResult
from cats.common.lazy_imports import hv
from cats.plotting.figures import PANEL_ASPECT


class BandpassDenoiser(ParameterStateMixin, BaseModel, extra="allow"):
    """Butterworth band-pass denoiser (`scipy.signal.sosfiltfilt`, zero phase): the band `f1_Hz` to `f2_Hz`
    must lie below the Nyquist frequency of `dt_sec`, which has no default."""
    dt_sec: float = Field(..., gt=0.0)
    f1_Hz: float = Field(1.0, ge=0.0)
    f2_Hz: float = Field(25.0, gt=0.0)
    order: int = 5

    name: str = 'Bandpass'

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._set_params()

    def _set_params(self):
        self.fs = 1.0 / self.dt_sec
        if not 0.0 <= self.f1_Hz < self.f2_Hz < self.fs / 2:
            raise ValueError(f"the band must satisfy 0 <= f1_Hz < f2_Hz < Nyquist ({self.fs / 2:g} Hz), "
                             f"got {self.f1_Hz} to {self.f2_Hz} Hz")
        self.filter_sos = butter(self.order, [self.f1_Hz, self.f2_Hz],
                                 btype='bandpass', output='sos', fs=self.fs)

    def _denoise(self, x, verbose=False):
        result = {"signal": x}
        history = StatusKeeper(verbose=verbose)
        with history(current_process='Bandpass filtering:'):
            result['signal_denoised'] = sosfiltfilt(self.filter_sos, x, axis=-1)

        history.print_total_time()

        return BandpassDenoisingResult(dt_sec=self.dt_sec,
                                       npts=x.shape[-1],
                                       history=history,
                                       main_params=self.main_params,
                                       **result)

    def denoise(self, x, verbose=False):
        """Zero-phase band-pass filtering of `x (..., N)`; returns `BandpassDenoisingResult`."""
        return self._denoise(x, verbose=verbose)

    def __mul__(self, x):
        return self._denoise(x, verbose=False)

    def __pow__(self, x):
        return self._denoise(x, verbose=True)

    def __matmul__(self, x):
        return self.__pow__(x)

    def save(self, filename, format=None):
        """The model's parameters as JSON with a format version (see `CATSBase.save`)."""
        return save_model(self, filename, format)

    @classmethod
    def load(cls, filename, allow_pickle=False):
        """A model from a JSON file (a stem resolves to `.json`); a legacy pickle only with `allow_pickle=True`
        (see `CATSBase.load`)."""
        return load_model(cls, filename, allow_pickle=allow_pickle)


class BandpassDenoisingResult(BaseModel):
    """Result of `BandpassDenoiser.denoise`: the signal and the denoised signal, with a plot, chunk concatenation and
    the formats."""
    dt_sec: float = None
    npts: int = None
    history: Any = None
    main_params: dict = None
    signal: Any = None
    signal_denoised: Any = None
    header_info: dict = None

    def time(self, time_interval_sec=None):
        """Time axis of the signal in seconds, optionally restricted to `time_interval_sec`."""
        return CATSResult.base_time_func(self.npts, self.dt_sec, 0, time_interval_sec)

    def plot(self, ind=None, time_interval_sec=None):
        """The signal and the denoised signal of the trace `ind` (holoviews)."""
        t_dim = hv.Dimension('Time', unit='s')
        a_dim = hv.Dimension('Amplitude')

        ind = format_index_by_dimensions(ind=ind, shape=self.signal.shape[:-1], slice_dims=0, default_ind=0)
        time_interval_sec = format_interval_by_limits(time_interval_sec, (0, (self.npts - 1) * self.dt_sec))
        i_time = give_index_slice_by_limits(time_interval_sec, self.dt_sec)
        inds_time = ind + (i_time,)

        time = self.time(time_interval_sec)

        fig0 = hv.Curve((time, self.signal[inds_time]), kdims=[t_dim], vdims=a_dim,
                        label='0. Input data: $x(t)$').opts(xlabel='', linewidth=0.5)
        fig1 = hv.Curve((time, self.signal_denoised[inds_time]), kdims=[t_dim], vdims=a_dim,
                        label='1. Denoised data: $\\tilde{s}(t)$').opts(xlabel='', linewidth=0.5)

        fontsize = dict(labels=15, title=16, ticks=14)
        figsize = 250
        xlim = time_interval_sec
        curve_opts = hv.opts.Curve(aspect=PANEL_ASPECT, fig_size=figsize, fontsize=fontsize, xlim=xlim)
        layout_opts = hv.opts.Layout(fig_size=figsize, shared_axes=True, vspace=0.35,
                                     aspect_weight=0, sublabel_format='')

        figs = (fig0 + fig1)
        opts = (layout_opts, curve_opts)
        return figs.opts(*opts).cols(1)

    def append(self, other):
        """Appends `other`, a later chunk, in place."""
        for name in ["signal", "signal_denoised"]:
            self._concat(other, name, -1)
        self.npts += other.time_npts
        self.history.merge(other.history)
        if not (self.dt_sec == other.dt_sec):
            raise ValueError(f"cannot concatenate results with different dt_sec: {self.dt_sec} and {other.dt_sec}")

    def _concat(self, other, attr, axis, increment=None, increment_ind=None):
        if ((self_attr := getattr(self, attr, None)) is not None) and \
                ((other_attr := getattr(other, attr, None)) is not None):
            if increment is not None:
                if increment_ind is not None:
                    if other_attr.dtype.name == 'object':
                        for ind, _ in np.ndenumerate(other_attr):
                            other_attr[ind][increment_ind] += increment
                    else:
                        other_attr[increment_ind] += increment
                else:
                    other_attr += increment

            delattr(self, attr)
            delattr(other, attr)
            if (other_attr.dtype.name == 'object') and (self_attr.dtype.name == 'object'):
                concatenated = np.empty_like(other_attr, dtype=object)
                for ind, i_other in np.ndenumerate(other_attr):
                    concatenated[ind] = np.concatenate((self_attr[ind], i_other), axis=axis)
            else:
                concatenated = np.concatenate((self_attr, other_attr), axis=axis)
            del self_attr, other_attr
            setattr(self, attr, concatenated)
        else:
            pass

    @staticmethod
    def concatenate(*objects):
        """The results appended in order into the first one."""
        obj0 = objects[0]
        for obj in objects[1:]:
            obj0.append(obj)
            del obj
        return obj0

    def save(self, filepath, compress=False, header_info=None):
        """The result as one `.npz` file with a format version (see `CATSResult.save`)."""
        if header_info is not None:
            self.header_info = header_info
        return save_result(self, filepath, compress)

    @classmethod
    def load(cls, filepath, allow_pickle=False):
        """A result from a file written by `save` (`io.formats`); a pickle only with `allow_pickle=True`."""
        return load_result(cls, filepath, allow_pickle=allow_pickle)
