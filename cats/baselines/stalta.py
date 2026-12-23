"""
    Implements similar detector API for STA/LTA
"""

from pydantic import BaseModel
from typing import Union, Tuple, List

import numpy as np
from cats.common.lazy_imports import hv
from cats.common.parameters import ParameterStateMixin
import numba as nb
from cats.common.progress import tqdm

from cats.common.arrays import ReshapeArraysDecorator, intervals_intersection
from cats.common.arrays import aggregate_array_by_axis_and_func, cast_to_bool_dict, del_vals_by_keys
from cats.common.status import StatusKeeper
from cats.common.arrays import make_default_index_if_outrange
from cats.plotting.panels import (plot_dimensions, window_indices, signal_curve, likelihood_panel, baseline_options,
                                  LIKELIHOOD_LABEL)
from cats.stages.projection import FilterDetection
from cats.stages.association import PickDetectedPeaks
from cats.pipeline import CATS
from cats.detection import CATSDetector, CATSDetectionResult
from cats.io.formats import save_model, load_model


# --------------- STA/LTA DETECTOR API --------------- #

@ReshapeArraysDecorator(dim=2, input_num=1, methodfunc=False, output_num=1, first_shape=True)
def STA_LTA(x, long, short, step, overlap, padmode='reflect'):
    """STA/LTA ratio of `x (M, N)`: `long` and `short` windows in samples, every `step` samples, the windows
    overlapping by `overlap`; the record padded at both ends by `padmode`."""
    X = np.pad(x, [(0, 0), (long - overlap, short - 1)], mode=padmode)
    return cpu_STA_LTA_backend(X, long, short, step, overlap)


class STALTADetector(ParameterStateMixin, BaseModel, extra='allow'):
    """Classic STA/LTA detector: the ratio above `threshold`, projected onto intervals (`min_duration_sec`,
    `min_separation_sec`); the interface of `CATSDetector` (chunks, files, the memory estimate)."""
    dt_sec: float
    long_window_sec: float
    short_window_sec: float
    min_duration_sec: float
    min_separation_sec: float
    threshold: float
    windows_overlap_sec: float = None
    step_sec: float = None
    padmode: str = 'reflect'
    characteristic: str = 'square'

    aggregate_axis_for_likelihood: Union[int, Tuple[int], None] = None
    aggregate_func_for_likelihood: Union[str, None] = None

    name: str = "STA/LTA"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._set_params()

    def _set_params(self):
        self.windows_overlap_sec = max(self.windows_overlap_sec or 0, 0)
        self.step_sec = max(self.step_sec or self.dt_sec, self.dt_sec)

        self.long_window_len = max(round(self.long_window_sec / self.dt_sec), 1)
        self.short_window_len = max(round(self.short_window_sec / self.dt_sec), 1)
        self.min_duration_len = max(round(self.min_duration_sec / self.dt_sec), 1)
        self.min_separation_len = max(round(self.min_separation_sec / self.dt_sec), 1)
        self.windows_overlap_len = max(round(self.windows_overlap_sec / self.dt_sec), 1)
        self.step_len = max(round(self.step_sec / self.dt_sec), 1)

        self.ch_functions = {'abs': np.abs, 'square': np.square}
        self.ch_func = self.ch_functions[self.characteristic]

    @classmethod
    def from_result(cls, STALTAResult):
        """A model with the parameters a result recorded."""
        return cls(**STALTAResult.main_params)

    def _detect(self, x, verbose=True, full_info=False):
        full_info = self.parse_info_dict(full_info)

        result = dict.fromkeys(full_info.keys())
        result['signal'] = x if full_info['signal'] else None

        history = StatusKeeper(verbose=verbose)

        with history(current_process='STA/LTA likelihood'):
            result['likelihood'] = STA_LTA(self.ch_func(x), self.long_window_len, self.short_window_len,
                                           self.step_len, self.windows_overlap_len, self.padmode)
            result['likelihood'] = aggregate_array_by_axis_and_func(result['likelihood'],
                                                                    self.aggregate_axis_for_likelihood,
                                                                    self.aggregate_func_for_likelihood,
                                                                    min_last_dims=1)
        stalta_time = np.arange(result['likelihood'].shape[-1]) * self.step_sec

        with history(current_process='Detecting intervals'):
            result['detection'], result['detected_intervals'] = \
                FilterDetection(result['likelihood'] > self.threshold,
                                min_separation=self.min_separation_len, min_duration=self.min_duration_len)

            result['picked_features'] = PickDetectedPeaks(result['likelihood'], result['detected_intervals'],
                                                          dt=self.step_sec, t0=stalta_time[0])
            result['detected_intervals'] = result['detected_intervals'] * self.step_sec + stalta_time[0]

        del_vals_by_keys(result, full_info, ['likelihood', 'detection', 'detected_intervals', 'picked_features'])

        history.print_total_time()

        from_full_info = {kw: result.get(kw, None) for kw in full_info}
        kwargs = {**from_full_info,
                  "dt_sec": self.dt_sec,
                  "stalta_dt_sec": self.step_sec,
                  "time_npts": x.shape[-1],
                  "stalta_npts": len(stalta_time),
                  "threshold": self.threshold,
                  "history": history,
                  "aggregate_axis_for_likelihood": self.aggregate_axis_for_likelihood}

        return STALTADetectionResult(**kwargs)

    def detect(self, x: np.ndarray,
               /,
               verbose: bool = False,
               full_info: Union[bool, str, List[str]] = False):
        """
            Performs the detection on the given dataset. If the data processing does not fit the available memory,
            the data are split into chunks.

            Arguments:
                x : np.ndarray (..., N) : input data with any number of dimensions, but the last axis `N` must be Time.
                verbose : bool : whether to print status and timing
                full_info : bool / str / List[str] : whether to save workflow stages for further quality control.
                        If `True`, then all stages are saved, if `False` then only the `detection` is saved.
                        If string "plot" or "plt" is given, then only stages needed for plotting are saved.
                        Available workflow stages, if any is listed then saved to result:
                            - "signal" - input signal
                            - "likelihood" - calculated STA/LTA
                            - "detection" - binary classification [noise / signal], always returned.
        """

        n_chunks = self.split_data_by_memory(x, full_info=full_info, to_file=False)
        single_chunk = n_chunks <= 1
        data_chunks = np.array_split(x, n_chunks, axis=-1)
        results = []
        for dc in tqdm(data_chunks, desc='Data chunks', display=not single_chunk):
            results.append(self._detect(dc, verbose=verbose, full_info=full_info))
        return STALTADetectionResult.concatenate(*results)

    def apply(self, x, verbose, full_info):
        """`detect`, under the name the tuners call."""
        return self.detect(x, verbose=verbose, full_info=full_info)

    def __mul__(self, x):
        return self.apply(x, verbose=False, full_info=False)

    def __pow__(self, x):
        return self.apply(x, verbose=True, full_info='qc')

    def __matmul__(self, x):
        return self.apply(x, verbose=True, full_info=True)

    @staticmethod
    def get_qc_keys():
        """The result keys the plots read."""
        return ["signal", "likelihood", "detected_intervals", "picked_features"]

    @staticmethod
    def parse_info_dict(full_info):
        """`full_info` as `{key: keep}` over the result keys, from True or False, 'plot' or a list of keys."""
        info_keys = ["signal",
                     "likelihood",
                     "detection",
                     "detected_intervals",
                     "picked_features"]

        if isinstance(full_info, str) and \
                (full_info in ['plot', 'plotting', 'plt', 'qc', 'main']):  # only those needed for plotting step-by-step
            full_info = STALTADetector.get_qc_keys()

        full_info = cast_to_bool_dict(full_info, info_keys)

        full_info["detected_intervals"] = True  # default saved result
        full_info["picked_features"] = True  # default saved result

        return full_info

    def memory_usage_estimate(self, x, /, full_info=False):
        """Bytes of the ratio and the deliverables for `x`, in the layout of `CATS.memory_usage_estimate`."""
        stalta_time_len = int(x.shape[-1] / self.step_len)
        stalta_shape = x.shape[:-1] + (stalta_time_len,)
        stalta_size = np.prod(stalta_shape)

        x_bytes = x.nbytes
        precision_order = x_bytes / x.size

        aggregated_axis_len = x.shape[ax] if (ax := self.aggregate_axis_for_likelihood) is not None else 1
        n, mod = divmod(stalta_time_len, self.min_duration_len + self.min_separation_len)
        num_intervals = n + mod // self.min_duration_len
        intervals_size = 2 * np.prod(x.shape[:-1]) / aggregated_axis_len * num_intervals

        memory_usage_bytes = {
            "signal": 1. * x_bytes,  # float / int
            "likelihood": 1. * precision_order * stalta_size,  # float
            "detection": 1. * stalta_size,  # bool always
            "detected_intervals": 8. * intervals_size,  # ~ float64, upper bound
            "picked_features": 8. * intervals_size,  # ~ float64, upper bound
        }

        used_together = [('likelihood', 'detection', 'detected_intervals', 'picked_features')]
        base_info = ["signal"]
        full_info = self.parse_info_dict(full_info)

        return CATS.memory_info_from_groups(memory_usage_bytes, used_together, base_info, full_info)

    def split_data_by_memory(self, x, /, full_info, to_file=False):
        """Number of chunks `x` needs under the memory limit (`CATS.memory_chunks`)."""
        memory_info = self.memory_usage_estimate(x, full_info=full_info)
        return CATS.memory_chunks(memory_info, to_file)

    def detect_to_file(self, x, /, path_destination, verbose=False, full_info=False, compress=False):
        """`detect` chunk by chunk, every chunk's result saved under `path_destination`."""
        CATSDetector.basefunc_detect_to_file(self, x, path_destination, verbose, full_info, compress)

    def detect_on_files(self, data_folder, data_format, result_folder=None,
                        verbose=False, full_info=False, compress=False):
        """`detect_to_file` on every file of `data_format` under `data_folder`."""
        CATSDetector.basefunc_detect_on_files(self, data_folder, data_format, result_folder, verbose, full_info,
                                              compress)

    def save(self, filename, format=None):
        """The model's parameters as JSON with a format version (see `CATS.save`)."""
        return save_model(self, filename, format)

    @classmethod
    def load(cls, filename, allow_pickle=False):
        """A model from a JSON file (a stem resolves to `.json`); a legacy pickle only with `allow_pickle=True`
        (see `CATS.load`)."""
        return load_model(cls, filename, allow_pickle=allow_pickle)


class STALTADetectionResult(CATSDetectionResult):
    """Result of `STALTADetector.detect`: the ratio as the likelihood on its own time axis, the intervals and the
    picks, with plots."""
    stalta_dt_sec: float = None
    stalta_npts: int = None
    threshold: float = None

    def plot(self,
             ind: Tuple[int] = None,
             time_interval_sec: Tuple[float] = None,
             detrend_type='constant',
             **kwargs):
        """Panels of the trace `ind`: the signal and the STA/LTA ratio with the intervals, the picks and the
        threshold (holoviews, `plotting.panels`)."""
        dims = plot_dimensions()
        t_dim, L_dim = dims[0], dims[3]
        ind, time_interval_sec, i_time, i_stalta = window_indices(self, ind, time_interval_sec,
                                                                  tf_dt_sec=self.stalta_dt_sec)
        t1, t2 = time_interval_sec
        fig0 = signal_curve(self.time(time_interval_sec), self.signal[ind + (i_time,)], dims, detrend_type,
                            opts=(hv.opts.Curve(xlabel=''),))

        ind = make_default_index_if_outrange(ind, self.likelihood.shape[:-1], default_ind_value=0)
        P = self.picked_features[ind]
        P = P[(t1 <= P[..., 0]) & (P[..., 0] <= t2)]
        intervals = intervals_intersection(self.detected_intervals[ind], (t1, t2))
        fig1, _ = likelihood_panel(self.stalta_time(time_interval_sec), self.likelihood[ind + (i_stalta,)],
                                   (t_dim, L_dim), intervals=intervals, peaks=P, threshold=self.threshold,
                                   label='1. ' + LIKELIHOOD_LABEL)

        layout_opts, curve_opts, _ = baseline_options(xlim=time_interval_sec)
        return (fig0 + fig1).cols(1).opts(layout_opts, curve_opts)

    def stalta_time(self, time_interval_sec=None):
        """Time axis of the ratio in seconds, optionally restricted to `time_interval_sec`."""
        return self.base_time_func(self.stalta_npts, self.stalta_dt_sec, 0, time_interval_sec)

    def append(self, other):

        """Appends `other`, a later chunk, in place: the arrays along time, the intervals and picks shifted."""
        concat_attrs = ["signal",
                        "likelihood",
                        "detection"]

        for name in concat_attrs:
            self._concat(other, name, -1)

        stalta_t0 = self.stalta_dt_sec * (self.stalta_npts - 1)

        self._concat(other, "detected_intervals", -2, stalta_t0)
        self._concat(other, "picked_features", -2, stalta_t0, (..., 0))

        self.time_npts += other.time_npts
        self.stalta_npts += other.stalta_npts

        self.history.merge(other.history)

        if not (self.threshold == other.threshold):
            raise ValueError(f"cannot concatenate results with different threshold: {self.threshold} and {other.threshold}")
        if not (self.dt_sec == other.dt_sec):
            raise ValueError(f"cannot concatenate results with different dt_sec: {self.dt_sec} and {other.dt_sec}")
        if not (self.stalta_dt_sec == other.stalta_dt_sec):
            raise ValueError(f"cannot concatenate results with different stalta_dt_sec: {self.stalta_dt_sec} and {other.stalta_dt_sec}")


# -------------  STA/LTA BACKENDS  ------------- #

@nb.njit(["f8[:](f8[:], i8, i8, i8, i8, i8)",
          "f8[:](f4[:], i8, i8, i8, i8, i8)"], cache=True)
def cpu_STA_LTA_backend_vector(x, left, lleft, right, rright, step):
    """STA/LTA of one padded trace: running sums over `left` (LTA) and `right` (STA) samples every `step`, `lleft` and
    `rright` the ends of the two windows."""
    n = len(x)
    M = int((n - rright) / step) + 1

    y = np.zeros(M)

    lta = np.sum(x[: left])
    sta = np.sum(x[lleft: rright])
    y[0] = sta / (lta + 1e-16) * left / right
    for i in range(1, M):
        k0, k1 = step * (i - 1), step * i
        if step > 1:
            lta = lta - np.sum(x[k0: k1]) + np.sum(x[left + k0: left + k1])
            sta = sta - np.sum(x[lleft + k0: lleft + k1]) + np.sum(x[rright + k0: rright + k1])
        else:
            lta = lta - x[k0] + x[left + k0]
            sta = sta - x[lleft + k0] + x[rright + k0]
        y[i] = sta / (lta + 1e-16) * left / right

    return y


@nb.njit(["f8[:, :](f8[:, :], i8, i8, i8, i8)",
          "f8[:, :](f4[:, :], i8, i8, i8, i8)"], parallel=True, cache=True)
def cpu_STA_LTA_backend(X, left, right, step, overlap):
    """`cpu_STA_LTA_backend_vector` over the traces of `X (N, n)` and, in parallel, over parts of every trace with
    overlapping windows."""
    lleft = left - overlap
    rright = lleft + right
    N, n = X.shape

    M = int((n - rright) / step) + 1
    cpu = min(nb.get_num_threads(), max(M, 1))  # read when called (a pool worker lowers it); one frame per thread at least
    Mp = int(M / cpu)

    Y = np.zeros((N, M))
    for i in nb.prange(N):
        xi = X[i]
        for j in nb.prange(cpu):
            j0, j1 = j * Mp, (j + 1) * Mp
            k0, k1 = j0 * step, (j1 - 1) * step + rright
            if j != cpu - 1:
                j1, k1 = M, n
            Y[i, j0: j1] = cpu_STA_LTA_backend_vector(xi[k0: k1], left, lleft,
                                                      right, rright, step)

    return Y
