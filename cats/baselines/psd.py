"""
    Implements detector API for Power-Spectral-Density detector (Yoones & van der Baan, GJI, 2015)
"""

from pydantic import BaseModel, Field
from typing import Callable, Union, Tuple, List, Any
from pathlib import Path
from cats.common.progress import tqdm
from cats.common.parameters import ParameterStateMixin

import numpy as np
from cats.common.lazy_imports import hv
from cats.stages.projection import FilterDetection
from cats.tf.operators import STFTOperator
from cats.stages.association import PickDetectedPeaks
from cats.common.arrays import format_interval_by_limits, give_index_slice_by_limits
from cats.common.arrays import aggregate_array_by_axis_and_func, cast_to_bool_dict, del_vals_by_keys
from cats.common.arrays import give_nonzero_limits, complex_abs_square, intervals_intersection
from cats.plotting.panels import (plot_dimensions, window_indices, signal_curve, likelihood_panel, interval_boxes,
                                  peak_marks, weighted_spectrogram, baseline_options, LIKELIHOOD_LABEL)
from cats.common.status import StatusKeeper
from cats.common.arrays import make_default_index_if_outrange
from cats.pipeline import CATS
from cats.detection import CATSDetector, CATSDetectionResult
from cats.denoising import CATSDenoiser, CATSDenoisingResult
from cats.io.readers import read_data
from cats.io.formats import save_model, load_model


# --------------- PSD DETECTOR API --------------- #

class PSDDetector(ParameterStateMixin, BaseModel, extra="allow"):
    # STFT params
    """Detector on the STFT power against a noise PSD model (`set_noise_model`): the pixels above `threshold` times
    the noise level, projected onto time and filtered by duration and separation; the interface of `CATSDetector`
    (chunks, files, the memory estimate)."""
    dt_sec: float
    min_duration_sec: float
    min_separation_sec: float
    threshold: float  # threshold ~ 0.065

    stft_window_type: str = 'hann'
    stft_window_sec: float = 0.5
    stft_overlap: float = Field(0.75, ge=0.0, lt=1.0)
    stft_backend: str = 'fft'
    stft_kwargs: dict = {}
    stft_nfft: int = -1
    freq_bandpass_Hz: Union[Tuple[float, float], Any, None] = None
    characteristic: str = 'abs'

    aggregate_axis_for_likelihood: Union[int, Tuple[int], None] = None
    aggregate_func_for_likelihood: Union[str, Callable, None] = None

    psd_noise_mean: Any = None
    psd_noise_std: Any = None

    name: str = "PSD"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._set_params()

    def _set_params(self):
        self.STFT = STFTOperator(window_specs=(self.stft_window_type, self.stft_window_sec), overlap=self.stft_overlap,
                                 dt_sec=self.dt_sec, nfft=self.stft_nfft, backend=self.stft_backend, **self.stft_kwargs)
        self.stft_overlap_len = self.STFT.noverlap
        self.stft_overlap_sec = self.stft_overlap_len * self.dt_sec
        self.stft_window = self.STFT.window
        self.stft_window_len = len(self.stft_window)
        self.stft_frequency = self.STFT.f
        self.stft_df = self.STFT.df
        self.stft_nfft = self.STFT.nfft
        self.stft_hop_len = self.STFT.hop
        self.stft_hop_sec = self.dt_sec * self.stft_hop_len

        self.freq_bandpass_Hz = format_interval_by_limits(self.freq_bandpass_Hz,
                                                          (self.stft_frequency[0], self.stft_frequency[-1]))
        self.freq_bandpass_Hz = (min(self.freq_bandpass_Hz), max(self.freq_bandpass_Hz))
        self.freq_bandpass_slice = give_index_slice_by_limits(self.freq_bandpass_Hz, self.stft_df)
        self.freq_bandpass_len = (self.freq_bandpass_slice.start, self.freq_bandpass_slice.stop)

        self.min_duration_len = max(round(self.min_duration_sec / self.stft_hop_sec), 1)
        self.min_separation_len = max(round(self.min_separation_sec / self.stft_hop_sec), 1)

        self.ch_functions = {'abs': np.abs, 'square': np.square}
        self.ch_func = self.ch_functions[self.characteristic]

        self.time_edge = int(self.stft_window_len // 2 / self.stft_hop_len)

    @classmethod
    def from_result(cls, PSDResult):
        """A model with the parameters a result recorded."""
        return cls(**PSDResult.main_params)

    def set_noise_model(self, noisy_pieces):
        """Mean and standard deviation of the STFT power over the noise-only pieces `(..., N)`, per frequency bin."""
        psd_noise_models = np.concatenate([complex_abs_square(self.STFT * xi) for xi in noisy_pieces], axis=-1)
        self.psd_noise_mean = psd_noise_models.mean(axis=-1, keepdims=True)
        self.psd_noise_std = psd_noise_models.std(axis=-1, keepdims=True)
        del psd_noise_models

    def split_data_by_intervals(self, data, intervals_sec):
        """The pieces of `data` inside the `(start, end)` intervals in seconds."""
        intervals_slices = tuple(give_index_slice_by_limits(intv, self.dt_sec) for intv in intervals_sec)
        split_data = tuple(data[..., inds] for inds in intervals_slices)
        return split_data

    def set_noise_model_by_intervals(self, data, intervals_sec):
        """`set_noise_model` on the pieces of `data` inside the noise intervals."""
        self.set_noise_model(self.split_data_by_intervals(data, intervals_sec))

    def _trim_and_detect(self, x, result, full_info, history, level, for_inverse):
        """The STFT of `x`, the SNR map above the noise model trimmed at `level`, the record's edges zeroed, the
        likelihood, the intervals and the peaks into `result`; returns the frames' time axis. The detector trims
        at 1.0 and thresholds the likelihood; the denoiser trims at `threshold` itself and keeps the coefficients
        and the trimmed map for its inverse (`for_inverse`), the detector drops them as soon as they are used."""
        stft_time = self.STFT.forward_time_axis(x.shape[-1])

        with history(current_process='STFT'):
            result['coefficients'] = self.STFT * x
            result['spectrogram'] = np.abs(result['coefficients'])**2

        if not for_inverse:
            del_vals_by_keys(result, full_info, ['coefficients'])

        # bandpass + time edges of STFT result
        bandpass_slice = (..., self.freq_bandpass_slice, slice(None))

        with history(current_process='Trimming'):
            result['spectrogram_SNR_trimmed'] = np.zeros_like(result['spectrogram'])
            result['spectrogram_SNR_trimmed'][bandpass_slice] = \
                (result['spectrogram'][bandpass_slice] - self.psd_noise_mean[bandpass_slice])
            result['spectrogram_SNR_trimmed'][bandpass_slice] /= self.psd_noise_std[bandpass_slice] + 1e-16
            del_vals_by_keys(result, full_info, ['spectrogram'])
            result['spectrogram_SNR_trimmed'] = \
                np.where(result['spectrogram_SNR_trimmed'] >= level,
                         self.ch_func(result['spectrogram_SNR_trimmed']), 0.0)

            # Removing spiky high-energy edges
            result['spectrogram_SNR_trimmed'][..., :self.time_edge] = 0.0
            result['spectrogram_SNR_trimmed'][..., -self.time_edge - 1:] = 0.0

        with history(current_process='Likelihood'):
            # Aggregation
            result['likelihood'] = result['spectrogram_SNR_trimmed'].mean(axis=-2)
            result['likelihood'] = aggregate_array_by_axis_and_func(result['likelihood'],
                                                                    self.aggregate_axis_for_likelihood,
                                                                    self.aggregate_func_for_likelihood,
                                                                    min_last_dims=1)

        if not for_inverse:
            del_vals_by_keys(result, full_info, ['spectrogram_SNR_trimmed'])

        with history(current_process='Detecting intervals'):
            result['detection'], result['detected_intervals'] = \
                FilterDetection(result['likelihood'] > self.threshold,
                                min_separation=self.min_separation_len, min_duration=self.min_duration_len)

            result['picked_features'] = PickDetectedPeaks(result['likelihood'], result['detected_intervals'],
                                                          dt=self.stft_hop_sec, t0=stft_time[0])

            result['detected_intervals'] = result['detected_intervals'] * self.stft_hop_sec + stft_time[0]

        del_vals_by_keys(result, full_info, ['likelihood', 'detection', 'detected_intervals', 'picked_features'])
        return stft_time

    def _result_kwargs(self, result, full_info, history, x, stft_time):
        """The fields of the result: the kept arrays, the noise model, the axes, the threshold, the history and the
        model's parameters (the plots read `background_weight`)."""
        history.print_total_time()
        from_full_info = {kw: result.get(kw, None) for kw in full_info}
        return {**from_full_info,
                "noise_mean": self.psd_noise_mean,
                "noise_std": self.psd_noise_std,
                "dt_sec": self.dt_sec,
                "tf_dt_sec": self.stft_hop_sec,
                "tf_t0_sec": stft_time[0],
                "time_npts": x.shape[-1],
                "tf_time_npts": len(stft_time),
                "frequencies": self.stft_frequency,
                "threshold": self.threshold,
                "history": history,
                "aggregate_axis_for_likelihood": self.aggregate_axis_for_likelihood,
                "main_params": self.main_params}

    def _detect(self, x, verbose=True, full_info=False):
        """The detection of `x` as a `PSDDetectionResult` (`_trim_and_detect` at the level 1.0); the noise model
        must be set."""
        if not (self.psd_noise_mean is not None):
            raise ValueError("Noise model must be set priorly, use `.set_noise_model(...)`")
        full_info = self.parse_info_dict(full_info)
        result = dict.fromkeys(full_info.keys())
        result['signal'] = x if full_info['signal'] else None
        history = StatusKeeper(verbose=verbose)
        stft_time = self._trim_and_detect(x, result, full_info, history, level=1.0, for_inverse=False)
        return PSDDetectionResult(**self._result_kwargs(result, full_info, history, x, stft_time))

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
                            - "coefficients" - STFT coefficients
                            - "spectrogram" - absolute value of `coefficients`
                            - "noise_mean" - average of noise model
                            - "noise_std" - average std of noise level
                            - "spectrogram_SNR_trimmed" - `spectrogram / noise_std` trimmed by `noise_threshold`
                            - "likelihood" - projected `spectrogram_SNR_clustered`
                            - "detection" - binary classification [noise / signal], always returned.
                            - "detected_intervals" - detected intervals (start, end) in seconds (always returned)
                            - "picked_features" - features in intervals [onset, peak likelihood] (always returned)
        """
        n_chunks = self.split_data_by_memory(x, full_info=full_info, to_file=False)
        single_chunk = n_chunks <= 1
        data_chunks = np.array_split(x, n_chunks, axis=-1)
        results = []
        for dc in tqdm(data_chunks, desc='Data chunks', display=not single_chunk):
            results.append(self._detect(dc, verbose=verbose, full_info=full_info))
        return PSDDetectionResult.concatenate(*results)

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
        return ["signal", "spectrogram", "spectrogram_SNR_trimmed",
                "likelihood", "detected_intervals", "picked_features"]

    @staticmethod
    def parse_info_dict(full_info):
        """`full_info` as `{key: keep}` over the result keys, from True or False, 'plot' or a list of keys."""
        info_keys = ["signal",
                     "coefficients",
                     "spectrogram",
                     "spectrogram_SNR_trimmed",
                     "likelihood",
                     "detection",
                     "detected_intervals",
                     "picked_features"]

        if isinstance(full_info, str) and \
           (full_info in ['plot', 'plotting', 'plt', 'qc', 'main']):  # only those needed for plotting step-by-step
            full_info = PSDDetector.get_qc_keys()
        full_info = cast_to_bool_dict(full_info, info_keys)

        full_info["detected_intervals"] = True  # default saved result
        full_info["picked_features"] = True     # default saved result

        return full_info

    def memory_usage_estimate(self, x, /, full_info=False):
        """Bytes of the STFT, the noise model and the deliverables for `x`, in the layout of
        `CATS.memory_usage_estimate`."""
        stft_time_len = len(self.STFT.forward_time_axis(x.shape[-1]))
        stft_shape = x.shape[:-1] + (len(self.stft_frequency), stft_time_len)
        stft_size = np.prod(stft_shape)

        noise_shape = x.shape[:-1] + (len(self.stft_frequency),)
        noise_size = np.prod(noise_shape)

        likelihood_shape = x.shape[:-1] + (stft_time_len,)
        likelihood_size = np.prod(likelihood_shape)

        x_bytes = x.nbytes
        precision_order = x_bytes / x.size

        aggregated_axis_len = x.shape[ax] if (ax := self.aggregate_axis_for_likelihood) is not None else 1
        n, mod = divmod(stft_time_len, self.min_duration_len + self.min_separation_len)
        num_intervals = n + mod // self.min_duration_len  # upper bound estimate
        intervals_size = 2 * np.prod(x.shape[:-1]) / aggregated_axis_len * num_intervals

        memory_usage_bytes = {
            "frequencies":           8. * stft_shape[-2],                     # float64 always
            "signal":                   1. * x_bytes,                            # float / int
            "coefficients":             2. * precision_order * stft_size,        # complex
            "spectrogram":              1. * precision_order * stft_size,        # float
            "spectrogram_SNR_trimmed":  1. * precision_order * stft_size,        # float
            "noise_mean":               1. * precision_order * noise_size,       # float
            "noise_std":                1. * precision_order * noise_size,       # float
            "likelihood":               1. * precision_order * likelihood_size,  # float
            "detection":                1. * likelihood_size,                    # bool always
            "detected_intervals":       8. * intervals_size,                     # ~ float64, upper bound
            "picked_features":          8. * intervals_size,                     # ~ float64, upper bound
        }

        used_together = [('coefficients', 'spectrogram'),
                         ('spectrogram', 'spectrogram_SNR_trimmed'),
                         ('spectrogram_SNR_trimmed', 'likelihood'),
                         ('likelihood', 'detection', 'detected_intervals', 'picked_features')]
        base_info = ["signal", "frequencies", "noise_mean", "noise_std"]
        full_info = self.parse_info_dict(full_info)

        return CATS.memory_info_from_groups(memory_usage_bytes, used_together, base_info, full_info)

    def split_data_by_memory(self, x, /, full_info, to_file):
        """Number of chunks `x` needs under the memory limit (`CATS.memory_chunks`)."""
        memory_info = self.memory_usage_estimate(x, full_info=full_info)
        return CATS.memory_chunks(memory_info, to_file)

    def detect_to_file(self, x, /, path_destination, verbose=False, full_info=False, compress=False):
        """`detect` chunk by chunk, every chunk's result saved under `path_destination`."""
        CATSDetector.basefunc_detect_to_file(self, x, path_destination, verbose, full_info, compress)

    def detect_on_files(self, data_folder, data_format, noise_model_intervals_sec=None, result_folder=None,
                        verbose=False, full_info=False, compress=False):
        """`detect_to_file` on every file of `data_format` under `data_folder`, the noise model from
        `noise_model_intervals_sec` of each file."""
        folder = Path(data_folder)
        data_format = "." * ("." not in data_format) + data_format
        result_folder = Path(result_folder) if (result_folder is not None) else folder
        files = [fi for fi in folder.rglob("*" + data_format)]

        for fi in (pbar := tqdm(files, desc="Files")):
            pbar.set_postfix({"File": fi})
            rel_folder = fi.relative_to(folder).parent
            save_path = result_folder / rel_folder / Path(str(fi.name).replace(data_format, "_detection"))
            x = read_data(fi)['data']
            if noise_model_intervals_sec is not None:
                self.set_noise_model_by_intervals(x, noise_model_intervals_sec)
            self.detect_to_file(x, save_path, verbose=verbose, full_info=full_info, compress=compress)
            del x

    def save(self, filename, format=None):
        """The model's parameters as JSON with a format version (see `CATS.save`)."""
        return save_model(self, filename, format)

    @classmethod
    def load(cls, filename, allow_pickle=False):
        """A model from a JSON file (a stem resolves to `.json`); a legacy pickle only with `allow_pickle=True`
        (see `CATS.load`)."""
        return load_model(cls, filename, allow_pickle=allow_pickle)


class PSDDetectionResult(CATSDetectionResult):
    """Result of `PSDDetector.detect`: the trimmed SNR map, the likelihood, the intervals and the picks, with the
    plots of `CATSDetectionResult`."""
    noise_mean: Any = None
    threshold: float = None
    spectrogram_SNR_trimmed: Any = None

    def plot(self,
             ind=None,
             time_interval_sec=None,
             SNR_spectrograms: bool = True,
             detrend_type: str = 'constant',
             **kwargs):
        """Panels of the trace `ind`: the signal, the spectrogram, the trimmed SNR map and the likelihood with the
        intervals, the picks and the threshold (holoviews, `plotting.panels`)."""
        dims = plot_dimensions()
        t_dim, f_dim, L_dim = dims[0], dims[1], dims[3]
        ind, time_interval_sec, i_time, i_stft = window_indices(self, ind, time_interval_sec)
        t1, t2 = time_interval_sec
        inds_Stft = ind + (slice(None), i_stft)

        PSD = self.spectrogram[inds_Stft]
        SNR = self.spectrogram_SNR_trimmed[inds_Stft]
        PSD_clims = give_nonzero_limits(PSD, initials=(1e-1, 1e1))
        SNR_clims = give_nonzero_limits(SNR, initials=(1e-1, 1e1))
        stft_time = self.tf_time(time_interval_sec)

        fig0 = signal_curve(self.time(time_interval_sec), self.signal[ind + (i_time,)], dims, detrend_type,
                            opts=(hv.opts.Curve(xlabel='', linewidth=0.5),))
        fig1 = hv.Image((stft_time, self.frequencies, PSD), kdims=[t_dim, f_dim],
                        label='1. Power spectrogram: $|X(t,f)|^2$').opts(clim=PSD_clims, clabel='Power')
        fig2 = hv.Image((stft_time, self.frequencies, SNR), kdims=[t_dim, f_dim],
                        label='2. Trimmed SNR spectrogram: $T(t,f)$').opts(clim=SNR_clims)

        ind = make_default_index_if_outrange(ind, self.likelihood.shape[:-1], default_ind_value=0)
        P = self.picked_features[ind]
        P = P[(t1 <= P[..., 0]) & (P[..., 0] <= t2)]
        intervals = intervals_intersection(self.detected_intervals[ind], (t1, t2))
        fig3, _ = likelihood_panel(stft_time, self.likelihood[ind + (i_stft,)], (t_dim, L_dim), intervals=intervals,
                                   peaks=P, threshold=self.threshold, label='3. ' + LIKELIHOOD_LABEL)

        layout_opts, curve_opts, spectr_opts = baseline_options(xlim=time_interval_sec,
                                                                ylim=(max(1e-1, self.frequencies[1]), None),
                                                                spectrograms=True)
        return hv.Layout([fig0, fig1, fig2, fig3]).cols(1).opts(layout_opts, curve_opts, spectr_opts)

    def append(self, other):

        """Appends `other`, a later chunk, in place: the arrays along time, the intervals and picks shifted."""
        concat_attrs = ["signal",
                        "coefficients",
                        "spectrogram",
                        "spectrogram_SNR_trimmed",
                        "likelihood",
                        "detection"]

        for name in concat_attrs:
            self._concat(other, name, -1)

        stft_t0 = self.tf_dt_sec * (self.tf_time_npts - 1)

        self._concat(other, "detected_intervals", -2, stft_t0)
        self._concat(other, "picked_features", -2, stft_t0, (..., 0))

        self.time_npts += other.time_npts
        self.tf_time_npts += other.tf_time_npts

        self.history.merge(other.history)

        if not (self.threshold == other.threshold):
            raise ValueError(f"cannot concatenate results with different threshold: {self.threshold} and {other.threshold}")
        if not (self.dt_sec == other.dt_sec):
            raise ValueError(f"cannot concatenate results with different dt_sec: {self.dt_sec} and {other.dt_sec}")
        if not (self.tf_dt_sec == other.tf_dt_sec):
            raise ValueError(f"cannot concatenate results with different tf_dt_sec: {self.tf_dt_sec} and {other.tf_dt_sec}")
        if not (np.all(self.frequencies == other.frequencies)):
            raise ValueError(f"cannot concatenate results with different frequencies: {self.frequencies} and {other.frequencies}")
        if not (np.all(self.noise_mean == other.noise_mean)):
            raise ValueError(f"cannot concatenate results with different noise_mean: {self.noise_mean} and {other.noise_mean}")
        if not (np.all(self.noise_std == other.noise_std)):
            raise ValueError(f"cannot concatenate results with different noise_std: {self.noise_std} and {other.noise_std}")


# --------------- Denoising API --------------- #


class PSDDenoiser(PSDDetector):
    """Denoiser on the PSD detector's trimming: the inverse STFT of the coefficients above the noise model, the rest
    weighted by `background_weight`."""
    background_weight: float = 0.0

    def _denoise(self, x, verbose=True, full_info=False):
        """The denoising of `x` as a `PSDDenoisingResult`: `_trim_and_detect` at `threshold`, then the inverse STFT
        of the coefficients under the trimmed map, the rest weighted by `background_weight`; the noise model must
        be set."""
        if not (self.psd_noise_mean is not None):
            raise ValueError("Noise model must be set priorly, use `.set_noise_model(...)`")
        full_info = self.parse_info_dict(full_info)
        result = dict.fromkeys(full_info.keys())
        result['signal'] = x if full_info['signal'] else None
        history = StatusKeeper(verbose=verbose)
        stft_time = self._trim_and_detect(x, result, full_info, history, level=self.threshold, for_inverse=True)

        with history(current_process='Inverse STFT:'):
            weights = result['spectrogram_SNR_trimmed'] > 0
            if self.background_weight:
                weights = np.where(weights, 1.0, self.background_weight)

            weighted_coefficients = result['coefficients'] * weights

            result['signal_denoised'] = (self.STFT / weighted_coefficients)[..., :x.shape[-1]]
            del weights, weighted_coefficients

        del_vals_by_keys(result, full_info, ['coefficients', 'spectrogram_SNR_trimmed'])
        return PSDDenoisingResult(**self._result_kwargs(result, full_info, history, x, stft_time))

    def denoise(self, x: np.ndarray,
                /,
                verbose: bool = False,
                full_info: Union[bool, str, List[str]] = False):

        """Denoises `x (..., N)` in memory chunks; returns `PSDDenoisingResult`."""
        n_chunks = self.split_data_by_memory(x, full_info=full_info, to_file=False)
        single_chunk = n_chunks <= 1
        data_chunks = np.array_split(x, n_chunks, axis=-1)
        results = []
        for dc in tqdm(data_chunks, desc='Data chunks', display=not single_chunk):
            results.append(self._denoise(dc, verbose=verbose, full_info=full_info))
        return PSDDenoisingResult.concatenate(*results)

    def __mul__(self, x):
        return self.denoise(x, verbose=False, full_info=False)

    def __pow__(self, x):
        return self.denoise(x, verbose=True, full_info='qc')

    def __matmul__(self, x):
        return self.denoise(x, verbose=True, full_info=True)

    @staticmethod
    def get_qc_keys():
        """The result keys the plots read."""
        return ["signal", "spectrogram", "spectrogram_SNR_trimmed", "likelihood", "signal_denoised"]

    @staticmethod
    def parse_info_dict(full_info):
        """`full_info` as `{key: keep}` over the result keys, from True or False, 'plot' or a list of keys."""
        info_keys = ["signal",
                     "coefficients",
                     "spectrogram",
                     "spectrogram_SNR_trimmed",
                     "likelihood",
                     "detection",
                     "detected_intervals",
                     "picked_features",
                     "signal_denoised"]

        if isinstance(full_info, str) and \
                (full_info in ['plot', 'plotting', 'plt', 'qc', 'main']):  # only those needed for plotting step-by-step
            full_info = PSDDenoiser.get_qc_keys()
        full_info = cast_to_bool_dict(full_info, info_keys)

        full_info["signal_denoised"] = True  # default saved result

        return full_info

    def memory_usage_estimate(self, x, /, full_info=False):
        """Bytes of the STFT, the noise model and the deliverables for `x`, in the layout of
        `CATS.memory_usage_estimate`."""
        stft_time_len = len(self.STFT.forward_time_axis(x.shape[-1]))
        stft_shape = x.shape[:-1] + (len(self.stft_frequency), stft_time_len)
        stft_size = np.prod(stft_shape)

        noise_shape = x.shape[:-1] + (len(self.stft_frequency),)
        noise_size = np.prod(noise_shape)

        likelihood_shape = x.shape[:-1] + (stft_time_len,)
        likelihood_size = np.prod(likelihood_shape)

        x_bytes = x.nbytes
        precision_order = x_bytes / x.size

        aggregated_axis_len = x.shape[ax] if (ax := self.aggregate_axis_for_likelihood) is not None else 1
        n, mod = divmod(stft_time_len, self.min_duration_len + self.min_separation_len)
        num_intervals = n + mod // self.min_duration_len  # upper bound estimate
        intervals_size = 2 * np.prod(x.shape[:-1]) / aggregated_axis_len * num_intervals

        memory_usage_bytes = {
            "frequencies": 8. * stft_shape[-2],  # float64 always
            "signal": 1. * x_bytes,  # float / int
            "coefficients": 2. * precision_order * stft_size,  # complex
            "spectrogram": 1. * precision_order * stft_size,  # float
            "spectrogram_SNR_trimmed": 1. * precision_order * stft_size,  # float
            "noise_mean": 1. * precision_order * noise_size,  # float
            "noise_std": 1. * precision_order * noise_size,  # float
            "likelihood": 1. * precision_order * likelihood_size,  # float
            "detection": 1. * likelihood_size,  # bool always
            "detected_intervals": 8. * intervals_size,  # ~ float64, upper bound
            "picked_features": 8. * intervals_size,  # ~ float64, upper bound
            "signal_denoised": 1. * x_bytes,  # float / int
        }

        used_together = [('coefficients', 'spectrogram'),
                         ('coefficients', 'spectrogram', 'spectrogram_SNR_trimmed'),
                         ('coefficients', 'spectrogram_SNR_trimmed', 'likelihood'),
                         ('coefficients', 'spectrogram_SNR_trimmed', 'likelihood', 'detection',
                          'detected_intervals', 'picked_features'),
                         ('coefficients', 'spectrogram_SNR_trimmed', 'signal_denoised')
                         ]
        base_info = ["signal", "frequencies", "noise_mean", "noise_std"]
        full_info = self.parse_info_dict(full_info)

        return CATS.memory_info_from_groups(memory_usage_bytes, used_together, base_info, full_info)

    def denoise_to_file(self, x, /, path_destination, verbose=False, full_info=False, compress=False):
        """`denoise` chunk by chunk, every chunk's result saved under `path_destination`."""
        CATSDenoiser.basefunc_denoise_to_file(self, x, path_destination, verbose, full_info, compress)

    def denoise_on_files(self, data_folder, data_format, noise_model_intervals_sec=None, result_folder=None,
                         verbose=False, full_info=False, compress=False):
        """`denoise_to_file` on every file of `data_format` under `data_folder`, the noise model from
        `noise_model_intervals_sec` of each file."""
        folder = Path(data_folder)
        data_format = "." * ("." not in data_format) + data_format
        result_folder = Path(result_folder) if (result_folder is not None) else folder
        files = [fi for fi in folder.rglob("*" + data_format)]

        for fi in (pbar := tqdm(files, desc="Files")):
            pbar.set_postfix({"File": fi})
            rel_folder = fi.relative_to(folder).parent
            save_path = result_folder / rel_folder / Path(str(fi.name).replace(data_format, "_detection"))
            x = read_data(fi)['data']
            if noise_model_intervals_sec is not None:
                self.set_noise_model_by_intervals(x, noise_model_intervals_sec)
            self.denoise_to_file(x, save_path, verbose=verbose, full_info=full_info, compress=compress)
            del x


class PSDDenoisingResult(CATSDenoisingResult):
    """Result of `PSDDenoiser.denoise`: the trimmed SNR map, the likelihood and the denoised signal, with plots."""
    noise_mean: Any = None
    signal_denoised: Any = None
    threshold: float = None
    spectrogram_SNR_trimmed: Any = None
    aggregate_axis_for_likelihood: Any = None

    def plot(self,
             ind=None,
             time_interval_sec=None,
             SNR_spectrograms: bool = False,
             weighted_coefficients: bool = False,
             intervals=False,
             picks=False,
             detrend_type='constant'):
        """Panels of the trace `ind`: the signal, the spectrogram, the trimmed map (SNR, or the power under the
        trimmed mask), the weighted spectrogram when asked, and the denoised signal with the picks and the intervals
        when asked (holoviews, `plotting.panels`)."""
        dims = plot_dimensions()
        t_dim, f_dim, A_dim, L_dim = dims
        ind, time_interval_sec, i_time, i_stft = window_indices(self, ind, time_interval_sec)
        t1, t2 = time_interval_sec
        inds_time = ind + (i_time,)
        inds_Stft = ind + (slice(None), i_stft)

        PSD = self.spectrogram[inds_Stft]
        SNR = self.spectrogram_SNR_trimmed[inds_Stft]
        PSD_clims = give_nonzero_limits(PSD, initials=(1e-1, 1e1))
        if not SNR_spectrograms:
            SNR = PSD * (SNR > 0)
            label_trimmed = r'power spectrogram: $|X(t,f)|^2 \cdot (T(t,f) > 0)$'
            SNR_clims = PSD_clims
        else:
            label_trimmed = r'SNR spectrogram: $T(t,f)$'
            SNR_clims = give_nonzero_limits(SNR, initials=(1e-1, 1e1))

        time = self.time(time_interval_sec)
        stft_time = self.tf_time(time_interval_sec)

        fig0 = signal_curve(time, self.signal[inds_time], dims, detrend_type, opts=(hv.opts.Curve(xlabel='', linewidth=0.5),))
        fig1 = hv.Image((stft_time, self.frequencies, PSD), kdims=[t_dim, f_dim],
                        label=r'1. Power spectrogram: $|X(t,f)|^2$').opts(clim=PSD_clims, clabel='Power')
        fig2 = hv.Image((stft_time, self.frequencies, SNR), kdims=[t_dim, f_dim],
                        label=f'2. Trimmed {label_trimmed}').opts(clim=SNR_clims)
        figs = [fig0, fig1, fig2]

        if weighted_coefficients:
            figs.append(weighted_spectrogram(fig1, fig2.data['z'], self.main_params['background_weight'], (t_dim, f_dim),
                                             label=r'2.1. Weighted amplitude spectrogram: $|X(t,f) \cdot W(t,f)|$',
                                             opts=fig1.opts.get().options))

        if (ax := self.aggregate_axis_for_likelihood) is not None:
            ind = make_default_index_if_outrange(ind, ax, 0)

        last_figs = [signal_curve(time, self.signal_denoised[inds_time], dims, detrend_type='', label='',
                                  opts=(hv.opts.Curve(linewidth=0.5),))]
        if picks:
            P = self.picked_features[ind]
            P = P[(t1 <= P[..., 0]) & (P[..., 0] <= t2)]
            last_figs.append(peak_marks(P, (t_dim, L_dim)))
        if intervals:
            intervals = intervals_intersection(self.detected_intervals[ind], (t1, t2))
            interv_height = np.max(abs(self.signal_denoised[inds_time])) * 1.1
            last_figs.append(interval_boxes(intervals, interv_height, interv_height, (t_dim, L_dim), alpha=0.2))
        figs.append(hv.Overlay(last_figs, label=r'4. Denoised data: $\tilde{s}(t)$'))

        layout_opts, curve_opts, spectr_opts = baseline_options(xlim=time_interval_sec,
                                                                ylim=(max(1e-1, self.frequencies[1]), None),
                                                                spectrograms=True)
        return hv.Layout(figs).cols(1).opts(layout_opts, curve_opts, spectr_opts)

    def append(self, other):

        """Appends `other`, a later chunk, in place: the arrays along time, the intervals and picks shifted."""
        concat_attrs = ["signal",
                        "coefficients",
                        "spectrogram",
                        "spectrogram_SNR_trimmed",
                        "likelihood",
                        "detection",
                        "signal_denoised"]

        for name in concat_attrs:
            self._concat(other, name, -1)

        stft_t0 = self.tf_dt_sec * (self.tf_time_npts - 1)

        self._concat(other, "detected_intervals", -2, stft_t0)
        self._concat(other, "picked_features", -2, stft_t0, (..., 0))

        self.time_npts += other.time_npts
        self.tf_time_npts += other.tf_time_npts

        self.history.merge(other.history)

        if not (self.threshold == other.threshold):
            raise ValueError(f"cannot concatenate results with different threshold: {self.threshold} and {other.threshold}")
        if not (self.dt_sec == other.dt_sec):
            raise ValueError(f"cannot concatenate results with different dt_sec: {self.dt_sec} and {other.dt_sec}")
        if not (self.tf_dt_sec == other.tf_dt_sec):
            raise ValueError(f"cannot concatenate results with different tf_dt_sec: {self.tf_dt_sec} and {other.tf_dt_sec}")
        if not (np.all(self.frequencies == other.frequencies)):
            raise ValueError(f"cannot concatenate results with different frequencies: {self.frequencies} and {other.frequencies}")
        if not (np.all(self.noise_mean == other.noise_mean)):
            raise ValueError(f"cannot concatenate results with different noise_mean: {self.noise_mean} and {other.noise_mean}")
        if not (np.all(self.noise_std == other.noise_std)):
            raise ValueError(f"cannot concatenate results with different noise_std: {self.noise_std} and {other.noise_std}")

