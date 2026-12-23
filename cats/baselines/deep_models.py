"""Deep-learning baselines through SeisBench (`DeepDetector`, `DeepPicker`, `DeepDenoiser`; the `[deep]` extra)."""

from typing import Any, Callable, Union
from pydantic import BaseModel
import numpy as np

from cats.io import convert_dict_to_stream, convert_stream_to_dict
from cats.io.formats import save_model, load_model
from cats.stages.projection import FilterDetection
from cats.stages.association import PickDetectedPeaks
from cats.common.arrays import intervals_intersection
from cats.common.parameters import ParameterStateMixin
from cats.common.arrays import format_interval_by_limits, give_index_slice_by_limits
from cats.common.status import StatusKeeper
from cats.common.arrays import make_default_index_if_outrange
from cats.plotting.panels import (plot_dimensions, window_indices, signal_curve, likelihood_panel, baseline_options,
                                  multi_grid, LIKELIHOOD_LABEL)

from scipy.signal import decimate
from typing import Tuple
from cats.common.lazy_imports import hv


def _seisbench_models():
    """`seisbench.models`, imported at first use so that the module imports without the `[deep]` extra."""
    try:
        import seisbench.models as sbm
    except ImportError as error:
        raise ImportError("the deep baselines need seisbench: pip install seisbench") from error
    return sbm


class DeepModel(ParameterStateMixin, BaseModel, extra='allow'):
    """A SeisBench model (`name`, `pretrained`) on `(components, ..., N)` records: decimation to the model's rate,
    padding to its input length, the annotations back on the record's time axis; the `[deep]` extra."""
    dt_sec: float
    scale: float = 1.0
    name: str = "EQTransformer"
    pretrained: str = "original"
    seisbench_models_cache: Union[dict, None] = None
    comp_axis: int = 0
    comp_labels: list = ['E', 'N', 'Z']  # the order of the sample data
    annotate_kwargs: dict = {}
    max_ndims: int = 3  # max number of dimensions for input data
    reshape_rule: Union[Callable, str, None] = None  # function to reshape output data

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model = self.get_model_from_cache()
        self.scale = self.scale if self.scale > 0 else 1 / self.model.sampling_rate / self.dt_sec  # scale freqs

    def apply(self, x, verbose=True, **kwargs):
        """Checks the record's dimensions; the subclasses annotate the record."""
        if not (x.ndim <= self.max_ndims):
            raise ValueError(f"Number of data dimensions {x.ndim} exceeded max {self.max_ndims}!")

    def detect(self, x, verbose=False, **kwargs):
        """`apply`, under the name the tuners call."""
        return self.apply(x, verbose=verbose)

    def __mul__(self, x):
        return self.apply(x, verbose=False)

    def __pow__(self, x):
        return self.apply(x, verbose=True)

    def __matmul__(self, x):
        return self.apply(x, verbose=True)

    def get_stats(self, shape):
        """
            Creates channel names to preserve the order
        """
        stats = np.empty(shape, dtype=dict)
        if not (shape[0] == 3):
            raise ValueError("expected shape[0] == 3")
        comp_names = self.comp_labels  # strictly, this order
        # 'ZNE' order for PhaseNet?
        model_dt = self.dt_sec * self.scale

        digs = list(map(lambda x: len(str(x)), shape))

        def indexer(i, d):
            return str(i).zfill(d)  # zero padding is EXTREMELY important for keeping the order in Stream!
        # when Stream is sorted by station names, not zero-padded names will be in the wrong order: 0, 1, 10, 2, ...

        for ind in np.ndindex(shape):
            stats[ind] = dict(delta=model_dt,
                              station="_".join(map(indexer, ind[1:], digs[1:])),
                              channel=comp_names[ind[0]])
        return stats

    def get_model_from_cache(self):
        """The pretrained SeisBench model at the record's sampling rate, from `seisbench_models_cache` when given."""
        if self.seisbench_models_cache is None:
            fs = 1 / self.dt_sec
            model = getattr(_seisbench_models(), self.name)(sampling_rate=fs).from_pretrained(self.pretrained)
        else:
            model = self.seisbench_models_cache.get((self.name, self.pretrained), None)
        return model

    def padding(self, x):
        # to avoid cases when the number of samples is lower than a minimum for 'picker'

        # 'ratio' - from 'scale sampling rate' to 'model sampling rate'
        """Zero-pads the record's end so that the decimated record reaches the model's input length."""
        ratio = int(1 / (self.dt_sec * self.scale * self.model.sampling_rate))
        len_x = x.shape[-1] // ratio
        min_n = self.model.in_samples
        pad_n = max(0, (min_n - len_x) * ratio + 1)

        pads = [(0, 0)] * (x.ndim - 1)  # no padding for "not time" axes
        pads.append((0, pad_n))  # zero-pad from right only

        x_pad = np.pad(x, pad_width=pads, mode='constant', constant_values=0.0)
        return x_pad

    def decimate(self, x, original_dt_sec, **kwargs):
        """Decimates `x` from `original_dt_sec` to the model's `dt_sec` (an integer factor); the record itself for a
        factor of one."""
        dec_c = int(self.dt_sec / original_dt_sec)
        if dec_c > 1:
            return decimate(x, q=dec_c, **kwargs)
        else:
            return x

    def reshape_data(self, x, shape):
        """
            Reshapes data according to the `reshape_rule`.
            If `reshape_rule` is None, returns the input data.
        """
        if self.reshape_rule is None:
            return x
        elif callable(self.reshape_rule):
            return self.reshape_rule(x, shape)
        elif self.reshape_rule == '3d':
            if not (len(shape) == 3):
                raise ValueError(f"Expected shape of 3 dimensions, got {shape}!")
            return np.reshape(x, (shape[1], shape[0], shape[2])).swapaxes(0, 1)
        else:
            raise ValueError(f"Unknown reshape rule: {self.reshape_rule}")

    @property
    def main_params(self):
        """The fields that are set, the model cache left out: what a result records."""
        params = {kw: val for kw in type(self).model_fields.keys()
                  if ((val := getattr(self, kw, None)) is not None) and ('cache' not in kw)}
        return params

    def save(self, filename, format=None):
        """The model's parameters as JSON with a format version (see `CATSBase.save`)."""
        return save_model(self, filename, format)

    @classmethod
    def load(cls, filename, allow_pickle=False):
        """A model from a JSON file (a stem resolves to `.json`); a legacy pickle only with `allow_pickle=True`
        (see `CATSBase.load`)."""
        return load_model(cls, filename, allow_pickle=allow_pickle)


class DeepModelResult(BaseModel):
    """Result of a deep model: the signal, the likelihood on the model's time axis (`new_dt_sec`, `t0_offset`) and the
    history."""
    dt_sec: float
    signal: Any = None
    likelihood: Any = None
    t0_offset: float = 0.0
    history: Any = None
    time_npts: int = None
    new_dt_sec: float = None
    new_npts: int = None
    threshold: float = None

    @staticmethod
    def base_time_func(npts, dt_sec, t0, time_interval_sec):
        """Time axis of `npts` samples from `t0`, optionally restricted to `time_interval_sec`."""
        if time_interval_sec is None:
            return t0 + np.arange(npts) * dt_sec
        else:
            time_interval_sec = format_interval_by_limits(time_interval_sec, (0, (npts - 1) * dt_sec))
            time_slice = give_index_slice_by_limits(time_interval_sec, dt_sec)
            return t0 + np.arange(time_slice.start, time_slice.stop) * dt_sec

    def time(self, time_interval_sec=None):
        """Time axis of the signal in seconds."""
        return DeepModelResult.base_time_func(self.time_npts, self.dt_sec, 0, time_interval_sec)

    def new_time(self, time_interval_sec=None):
        """Time axis of the model's outputs in seconds (`new_dt_sec`, from `t0_offset`)."""
        return DeepModelResult.base_time_func(self.new_npts, self.new_dt_sec, self.t0_offset, time_interval_sec)

    def plot(self, *args, **kwargs):
        """Nothing to draw for the base result; the subclasses plot."""
        return None


class DeepDetector(DeepModel):
    """Detector: the SeisBench detection likelihood above `threshold`, projected onto intervals (`min_duration_sec`,
    `min_separation_sec`)."""
    threshold: float = 0.1
    min_separation_sec: float = 0.5
    min_duration_sec: float = 1.0

    def apply(self, x, verbose=True, **kwargs):
        """Annotates `x` with the detection model: the likelihood, then the intervals and the picks; returns
        `DeepDetectorResult`."""
        super().apply(x, verbose=verbose, **kwargs)

        history = StatusKeeper(verbose=verbose)
        shape = x.shape[:-1]

        with history(f"Applying {self.name}"):
            x_stream = convert_dict_to_stream({'data': self.padding(x),
                                               'stats': self.get_stats(shape)})
            annotated = self.model.annotate(x_stream, **self.annotate_kwargs)

        with history("Aggregating"):
            likelihood = self.aggregate_annotations(annotated, verbose)
            if likelihood.ndim < x.ndim:
                likelihood = np.expand_dims(likelihood, self.comp_axis)

        new_dt_sec = annotated[0].stats.delta
        t0_offset = (annotated[0].stats.starttime - x_stream[0].stats.starttime)  # time offset

        with history("Detecting intervals"):
            make_int = lambda n: round(n / new_dt_sec)
            detection, detected_intervals = FilterDetection(likelihood > self.threshold,
                                                            min_separation=make_int(self.min_separation_sec),
                                                            min_duration=make_int(self.min_duration_sec))

            picked_features = PickDetectedPeaks(likelihood, detected_intervals, dt=new_dt_sec, t0=t0_offset)

            detected_intervals = (detected_intervals * new_dt_sec + t0_offset) / self.scale

        history.print_total_time()

        return DeepDetectorResult(signal=x,
                                  likelihood=likelihood,
                                  threshold=self.threshold,
                                  dt_sec=self.dt_sec,
                                  time_npts=x.shape[-1],
                                  new_dt_sec=new_dt_sec,
                                  new_npts=likelihood.shape[-1],
                                  t0_offset=t0_offset,
                                  detected_intervals=detected_intervals,
                                  picked_features=picked_features,
                                  history=history)

    def aggregate_annotations(self, annotated, verbose=False):
        """The detection likelihood per trace from the annotated stream: the model's detection channel, or one minus
        its noise channel."""
        available = [tr.stats.channel for tr in annotated]
        detection_trace = f"{self.name}_Detection"
        noise_trace = f"{self.name}_N"
        P_trace = f"{self.name}_P"
        S_trace = f"{self.name}_S"

        if detection_trace in available:
            phase = detection_trace
            aggregated = annotated.select(channel=detection_trace)
            likelihood = convert_stream_to_dict(aggregated)['data']
        elif noise_trace in available:
            phase = noise_trace
            aggregated = annotated.select(channel=noise_trace)
            likelihood_N = convert_stream_to_dict(aggregated)['data']
            likelihood = 1 - likelihood_N  # presence of signal
        else:
            phase = P_trace + " and " + S_trace
            aggregated_P = annotated.select(channel=P_trace)
            aggregated_S = annotated.select(channel=S_trace)

            likelihood_P = convert_stream_to_dict(aggregated_P)['data']
            likelihood_S = convert_stream_to_dict(aggregated_S)['data']

            likelihood = np.maximum(likelihood_P, likelihood_S)  # max of P and S likelihoods

        if verbose:
            print(f"{phase}", end='\t')
        return likelihood


class DeepDetectorResult(DeepModelResult):
    """Result of `DeepDetector`: the likelihood, the intervals and the picks per trace, with plots."""
    detected_intervals: Any
    picked_features: Any

    def plot(self,
             ind: Tuple[int] = None,
             time_interval_sec: Tuple[float] = None,
             detrend_type='constant',
             **kwargs):
        """Panels of the trace `ind`: the signal and the likelihood with the intervals, the picks and the threshold
        (holoviews, `plotting.panels`)."""
        dims = plot_dimensions()
        t_dim, L_dim = dims[0], dims[3]
        ind, time_interval_sec, i_time, i_model = window_indices(self, ind, time_interval_sec, tf_dt_sec=self.new_dt_sec)
        t1, t2 = time_interval_sec
        fig0 = signal_curve(self.time(time_interval_sec), self.signal[ind + (i_time,)], dims, detrend_type,
                            opts=(hv.opts.Curve(xlabel=''),))

        ind = make_default_index_if_outrange(ind, self.likelihood.shape[:-1], default_ind_value=0)
        P = self.picked_features[ind]
        P = P[(t1 <= P[..., 0]) & (P[..., 0] <= t2)]
        intervals = intervals_intersection(self.detected_intervals[ind], (t1, t2))
        fig1, _ = likelihood_panel(self.new_time(time_interval_sec), self.likelihood[ind + (i_model,)], (t_dim, L_dim),
                                   intervals=intervals, peaks=P, threshold=self.threshold, label='1. ' + LIKELIHOOD_LABEL)

        layout_opts, curve_opts, _ = baseline_options(xlim=time_interval_sec)
        return (fig0 + fig1).cols(1).opts(layout_opts, curve_opts)

    def plot_multi(self,
                   inds,
                   share_time_labels=True,
                   share_vertical_axes=True,
                   hspace=None,
                   vspace=None,
                   **kwargs):
        """`plot` of several traces side by side (`plotting.panels.multi_grid`)."""
        figs = [self.plot(ind, **kwargs) for ind in inds]
        return multi_grid(figs, inds, share_time_labels, share_vertical_axes, True, hspace, vspace)


class DeepPicker(DeepModel):
    """
        Can be applied only on a single event (takes MAX likelihood of picks)
    """
    threshold_P: float = 0.0
    threshold_S: float = 0.0

    def apply(self, x, verbose=True, **kwargs):
        """Annotates `x` with the picker: the P and S likelihoods and picks; returns `DeepPickerResult`."""
        super().apply(x, verbose=verbose, **kwargs)

        history = StatusKeeper(verbose=verbose)
        shape = x.shape[:-1]
        with history(f"Applying {self.name}"):
            x_stream = convert_dict_to_stream({'data': self.padding(x),
                                               'stats': self.get_stats(shape)})
            annotated = self.model.annotate(x_stream, **self.annotate_kwargs)

        new_dt_sec = annotated[0].stats.delta
        t0_offset = (annotated[0].stats.starttime - x_stream[0].stats.starttime)  # time offset

        with history("Getting picks"):
            Lp, Ls, P_picks, S_picks = self.get_picks(annotated, verbose)

            picks = np.stack([P_picks, S_picks], axis=-1)
            picks = (picks * new_dt_sec + t0_offset) / self.scale
            P_picks = picks[..., 0]
            S_picks = picks[..., 1]

        history.print_total_time()

        return DeepPickerResult(dt_sec=new_dt_sec,
                                threshold_P=self.threshold_P,
                                threshold_S=self.threshold_S,
                                likelihood_P=Lp,
                                likelihood_S=Ls,
                                P_picks=np.expand_dims(P_picks, self.comp_axis),
                                S_picks=np.expand_dims(S_picks, self.comp_axis),
                                t0_offset=t0_offset,
                                picks=np.expand_dims(picks, self.comp_axis),
                                history=history)

    def get_picks(self, annotated, verbose=False):

        """The P and S likelihoods above their thresholds and the picked times per trace from the annotated stream."""
        aggregated_P = annotated.select(channel=f"{self.name}_P")
        aggregated_S = annotated.select(channel=f"{self.name}_S")

        likelihood_P = convert_stream_to_dict(aggregated_P)['data']
        likelihood_P[likelihood_P < self.threshold_P] = 0.0
        likelihood_S = convert_stream_to_dict(aggregated_S)['data']
        likelihood_S[likelihood_S < self.threshold_S] = 0.0

        P_empty = (np.count_nonzero(likelihood_P, axis=-1) == 0)
        S_empty = (np.count_nonzero(likelihood_S, axis=-1) == 0)

        P_picks = np.argmax(likelihood_P, axis=-1).astype(float)
        S_picks = np.argmax(likelihood_S, axis=-1).astype(float)

        P_picks[P_empty] = np.nan
        S_picks[S_empty] = np.nan

        return likelihood_P, likelihood_S, P_picks, S_picks


class DeepPickerResult(DeepModelResult):
    """Result of the picker: the P and S likelihoods and their picks per trace."""
    t0_offset: float
    threshold_P: float
    threshold_S: float
    likelihood_P: Any
    likelihood_S: Any
    P_picks: Any
    S_picks: Any
    picks: Any


class DeepDenoiser(DeepModel):
    """Denoiser: SeisBench's DeepDenoiser on every three-component record."""
    name: str = "DeepDenoiser"

    def apply(self, x, verbose=True, **kwargs):
        """Denoises `x` with SeisBench's DeepDenoiser per three-component record; returns `DeepDenoiserResult`."""
        super().apply(x, verbose=verbose, **kwargs)

        history = StatusKeeper(verbose=verbose)
        trace_shape = x.shape[:-1]
        with history(f"Applying {self.name}"):
            x_stream = convert_dict_to_stream({'data': self.padding(x),
                                               'stats': self.get_stats(trace_shape)})
            annotated = self.model.annotate(x_stream, **self.annotate_kwargs)

        signal_denoised = convert_stream_to_dict(annotated)['data']
        time_shape = (signal_denoised.shape[-1],)
        shape = trace_shape + time_shape
        signal_denoised = self.reshape_data(signal_denoised, shape)

        new_dt_sec = annotated[0].stats.delta
        t0_offset = (annotated[0].stats.starttime - x_stream[0].stats.starttime)  # time offset

        return DeepDenoiserResult(dt_sec=self.dt_sec,
                                  new_dt_sec=new_dt_sec,
                                  signal=x,
                                  signal_denoised=signal_denoised,
                                  t0_offset=t0_offset,
                                  time_npts=x.shape[-1],
                                  new_npts=signal_denoised.shape[-1],
                                  history=history,)

    def denoise(self, x, verbose=True):
        """`apply`, under the name the tuners call."""
        return self.apply(x, verbose=verbose)


class DeepDenoiserResult(DeepModelResult):
    """Result of `DeepDenoiser`: the signal and the denoised signal."""
    signal_denoised: Any
