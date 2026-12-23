"""The CATS pipeline (`CATS`): Cluster Analysis of Trimmed Spectrograms on any time-frequency transform.

One class runs the stages in order: the transform (`transform='stft'` or `'cwt'`, an operator of `cats.tf`),
B-E-DATE noise estimation and trimming, clustering of the trimmed map, phase separation, the cluster catalog,
then the projection of the clusters onto time (`projection=True`: detected intervals and picks) and the inverse
transform of the kept coefficients (`inverse_transform=True`: the denoised signal). `CATSDetector`,
`CATSDenoiser` and `CATSDenoiserCWT` are presets of these switches with their result classes and method names.
Everything a stage needs from the transform (the grid, the time axes, the band, the memory of the transforms) is
read through the `TimeFrequencyOperator` interface, so a new transform is a new operator, not a new pipeline.

Every parameter is declared with its stage, level (major, minor, secondary), unit and meaning
(`common.parameters.param`): `describe()` prints them, `parameter_catalog()` returns the table,
`tunable_parameters()` the ones the tuner searches, `derived_quantities()` what is computed from them. An
unknown parameter name raises `UnknownParameterError` with the closest valid one.
"""

import warnings
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Union, Callable, ClassVar, List, Literal, Optional, Tuple

import numpy as np
from pydantic import BaseModel, PrivateAttr, ValidationError

from cats.common.lazy_imports import obspy
from cats.common.progress import tqdm
from cats.common.status import StatusKeeper
from cats.common.arrays import (get_interval_division, cast_to_bool_dict, aggregate_array_by_axis_and_func,
                                format_interval_by_limits, del_vals_by_keys)
from cats.common.env import get_min_bedate_block_size, get_max_memory_available_for_cats
from cats.common.files import process_files, files_and_save_paths, AHEAD
from cats.common.parameters import param, ParameterCatalogMixin, raise_for_unknown
from cats.io.readers import convert_stream_to_dict, is_stream, read_traces
from cats.io.formats import save_model, load_model, RESULT_EXTENSIONS
from cats.tf.operators import STFTOperator, CWTOperator
from cats.tf.modwt import MODWTOperator
from cats.derived import Chunk, DERIVED_CLASSES, RunGrid
from cats.stages.attributes import resolve_attribute_kernels
from cats.stages.clustering import Clustering, ClusterCatalogs, default_attributes, check_catalog_query
from cats.stages.date import BEDATE_trimming, divide_into_groups
from cats.stages.masking import masked_inverse, inverse_block_traces
from cats.stages.phaseseparation import NewMapFromClusters, PhaseSeparator, event_id_recorder
from cats.stages.projection import ProjectCatalogs
from cats.results import CATSResult

TRANSFORMS = ("stft", "cwt", "modwt")


class CATS(ParameterCatalogMixin, BaseModel, extra='forbid', arbitrary_types_allowed=True, validate_assignment=True):
    """
        Cluster Analysis of Trimmed Spectrograms on the STFT or the CWT (module docstring): the stages are
            1) the time-frequency transform
            2) noise estimation via B-E-DATE and trimming of the spectrogram by `minSNR`
            3) clustering of the trimmed spectrogram, phase separation, the cluster catalog
            4) `projection`: intervals and picks of the clusters projected onto time (detection)
            5) `inverse_transform`: the inverse transform of the kept coefficients (denoising)

        `CATS(dt_sec, projection=True, inverse_transform=True)` gives both in one run; the presets `CATSDetector`,
        `CATSDenoiser` and `CATSDenoiserCWT` fix the switches and name the methods `detect` and `denoise`.
        """
    _operator_attribute: ClassVar[str] = "operator"
    result_class: ClassVar[type] = CATSResult   # the presets return their own result type
    file_suffix: ClassVar[str] = "_cats"        # of the result files of `run_on_files`
    _init_params: dict = PrivateAttr(default_factory=dict)
    _resolved: Any = PrivateAttr(default=None)
    _pinned_grid: Any = PrivateAttr(default=None)  # the record's grid `run_to_file` pins for its file chunks
    _chunk_context_fallback: Any = PrivateAttr(default=None)  # the transient, when the frames do not fit the budget

    # data
    dt_sec: float = param(..., stage="data", level="major", unit="sec", gt=0.0,
                          doc="sampling interval of the traces")
    transform: Literal["stft", "cwt", "modwt"] = param(
        "stft", stage="data", level="secondary", unit="text",
        doc="time-frequency transform of the pipeline: 'stft', 'cwt' or 'modwt'")

    # STFT
    stft_window_type: str = param('hann', stage="stft", level="minor", unit="text",
                                  doc="weighting window of the STFT ('hann', 'hamming', 'ones', ...)")
    stft_window_sec: float = param(0.5, stage="stft", level="major", unit="sec", gt=0.0, tunable=True,
                                   search=[0.064, 0.128, 0.256, 0.512, 1.024, 2.048],
                                   doc="length of the STFT window; the time resolution of the spectrogram")
    stft_overlap: float = param(0.75, stage="stft", level="major", unit="fraction", ge=0.0, lt=1.0, tunable=True,
                                search=(0.2, 0.95), doc="overlap of consecutive STFT windows (0.5 is 50 %)")
    freq_bandpass_Hz: Union[Tuple[Optional[float], Optional[float]], List, None] = param(
        None, stage="stft", level="major", unit="Hz", tunable=True,
        doc="(low, high) band kept in the spectrogram, the rest zeroed; None keeps the whole band. With the CWT "
            "and `define_scales_by_bandpass`, the band defines the scales")
    stft_backend: str = param('fft', stage="stft", level="secondary", unit="text",
                              doc="STFT implementation: 'fft' (default), 'scipy', 'ssqueezepy', 'ssqueezepy_gpu'")
    stft_kwargs: Union[dict, None] = param(None, stage="stft", level="secondary", unit="object",
                                           doc="additional keyword arguments of `STFTOperator`")
    stft_nfft: int = param(-1, stage="stft", level="secondary", unit="bins",
                           doc="zero-padded length of every STFT window (a power of two); -1 picks it from the window")

    # CWT and MODWT
    wavelet_type: Union[str, tuple[str, dict]] = param(
        ('morlet', {'mu': 5}), stage="cwt", level="secondary", unit="object",
        doc="wavelet: the CWT's name or (name, parameters), e.g. ('morlet', {'mu': 5}); the MODWT's filter name, "
            "e.g. 'db4'")
    modwt_levels: Union[int, None] = param(
        None, stage="modwt", level="secondary", unit="levels", ge=1,
        doc="MODWT: detail levels, one octave each below the Nyquist frequency; None takes as many as the record "
            "allows (the grid then follows the record)")
    scales_type: Union[Literal['log', 'log-piecewise', 'linear', 'log:maximal'], tuple[float], list[float]] = param(
        'log', stage="cwt", level="secondary", unit="text",
        doc="scale grid: 'log', 'log-piecewise', 'linear', 'log:maximal', or explicit scales")
    nvoices: int = param(16, stage="cwt", level="minor", unit="scales", ge=1,
                         doc="voices per octave: scales are spaced by 2 ** (1 / nvoices)")
    cwt_kwargs: Union[dict, None] = param(None, stage="cwt", level="secondary", unit="object",
                                          doc="additional keyword arguments of `CWTOperator`")
    bandpass_scale_octaves: Union[Tuple[Optional[float], Optional[float]], List, None] = param(
        None, stage="cwt", level="minor", unit="octaves",
        doc="(low, high) band of scales in octaves kept in the scalogram when `freq_bandpass_Hz` is None; "
            "None keeps all")
    define_scales_by_bandpass: bool = param(True, stage="cwt", level="secondary", unit="bool",
                                            doc="compute only the scales of the band (`freq_bandpass_Hz` or "
                                                "`bandpass_scale_octaves`) instead of zeroing the rest")

    # B-E-DATE
    minSNR: float = param(8.0, stage="bedate", level="major", unit="snr", gt=0.0, tunable=True, search=(4.0, 15.0),
                          doc="minimum signal-to-noise ratio of the B-E-DATE trimming: pixels below it are noise")
    stationary_frame_sec: Union[float, None] = param(
        None, stage="bedate", level="major", unit="sec", tunable=True,
        doc="length of the frame in which the noise is stationary; None or 0 gives the shortest frame "
            "(`MIN_BEDATE_BLOCK_SIZE` frames)")
    bedate_freq_grouping_Hz: Union[float, None] = param(
        None, stage="bedate", level="minor", unit="Hz",
        doc="STFT: width of the frequency bands over which the noise is estimated; None gives one bin")
    bedate_freq_grouping_octaves: Union[float, None] = param(
        None, stage="bedate", level="minor", unit="octaves",
        doc="width of the noise-estimation bands in octaves; when given it replaces `bedate_freq_grouping_Hz` "
            "(the CWT's default is one voice)")
    date_Nmin_percentile: float = param(0.25, stage="bedate", level="minor", unit="fraction", ge=0.0, lt=1.0,
                                        tunable=True,
                                        doc="fraction of the sorted samples of a block below which the DATE "
                                            "estimate is not trusted")
    date_bigSNR: float = param(4.0, stage="bedate", level="minor", unit="snr", tunable=True,
                               doc="`minSNR` above which the last DATE estimate of a block is taken as valid")
    date_Q: float = param(0.95, stage="bedate", level="secondary", unit="probability", gt=0.0, lt=1.0,
                          doc="probability that the samples after `Nmin` exceed the noise standard deviation "
                              "(Bienayme-Chebyshev bound of the DATE criterion)")
    date_original_mode: bool = param(False, stage="bedate", level="secondary", unit="bool",
                                     doc="True runs the original DATE criterion, False the DATE2 adaptation")

    # clustering
    cluster_size_t_sec: float = param(0.2, stage="clustering", level="major", unit="sec", ge=0.0, tunable=True,
                                      search=(0.0, 5.0),
                                      doc="minimum duration of a cluster; about the length of the strongest phase")
    cluster_size_f_Hz: float = param(3.0, stage="clustering", level="major", unit="Hz", ge=0.0, tunable=True,
                                     search=(0.0, 50.0),
                                     doc="STFT: minimum bandwidth of a cluster; 0 sets no minimum")
    cluster_size_f_octaves: Union[float, None] = param(
        None, stage="clustering", level="major", unit="octaves", tunable=True, search=(0.0, 5.0),
        doc="minimum bandwidth of a cluster in octaves, required together with `cluster_size_f_Hz` (a cluster "
            "must span both; the CWT uses the octaves alone; alias `cluster_size_scale_octaves`)")
    cluster_distance_t_sec: Union[float, None] = param(
        None, stage="clustering", level="major", unit="sec", tunable=True, search=(0.0, 1.0),
        doc="time gap under which two pixel groups belong to one cluster; None gives one frame")
    cluster_distance_f_Hz: Union[float, None] = param(
        None, stage="clustering", level="major", unit="Hz", tunable=True, search=(0.0, 15.0),
        doc="STFT: frequency gap under which two pixel groups belong to one cluster; None gives one bin")
    cluster_distance_f_octaves: Union[float, None] = param(
        None, stage="clustering", level="major", unit="octaves", tunable=True,
        doc="frequency gap in octaves; when given it replaces `cluster_distance_f_Hz` (the CWT's default is one "
            "voice; alias `cluster_distance_scale_octaves`)")
    clustering_multitrace: Union[bool, None] = param(
        False, stage="clustering", level="major", unit="bool", tunable=True,
        doc="mCATS: clusters extend over neighbouring traces (the axis before time)")
    cluster_size_trace: int = param(1, stage="clustering", level="major", unit="traces", ge=1, tunable=True,
                                    doc="mCATS: minimum number of traces a cluster spans")
    cluster_distance_trace: int = param(1, stage="clustering", level="major", unit="traces", ge=1, tunable=True,
                                        doc="mCATS: trace gap under which two pixel groups belong to one cluster")
    chunk_context_sec: Union[float, Literal["frames"], None] = param(
        "frames", stage="misc", level="secondary", unit="sec",
        doc="context on each side of every memory chunk and file chunk: 'frames' cuts the record "
            "into whole B-E-DATE stationary frames and adds whole frames as context, so a chunked run equals the "
            "whole run (a cluster crossing a cut is two rows); a duration in seconds pads sample-cut chunks by that "
            "much (at least the transform's transient, `memory_info['chunk_context']['context_samples']`, keeps "
            "the cuts free of zeroed edges); None runs the chunks as records, the behaviour of CATS 0.3")
    aggr_clustering_axis: Union[int, Tuple[int], None] = param(
        None, stage="clustering", level="minor", unit="object",
        doc="axis (or axes) of the input aggregated by maximum before clustering, e.g. 0 for the components")
    full_aggregated_mask: Union[bool, None] = param(
        False, stage="clustering", level="secondary", unit="bool",
        doc="True keeps the aggregated cluster mask for every trace, False intersects it with each trace's mask")

    # catalog
    cluster_catalogs_funcs: Union[List[Callable], None] = param(
        None, stage="catalog", level="secondary", unit="object",
        doc="legacy per-cluster attribute functions `f(freq, time, values, inds) -> dict`, run after the kernels")
    cluster_attribute_kernels: Union[List[Any], None] = param(
        None, stage="catalog", level="secondary", unit="object",
        doc="batched attribute kernels (`cats.stages.attributes`), by registry name or instance, run first")
    cluster_feature_distributions: Union[List[str], None] = param(
        None, stage="catalog", level="secondary", unit="object",
        doc="time-frequency maps the attributes read ('spectrogram', 'spectrogram_SNR', ...)")
    cluster_catalogs_opts: Union[dict, None] = param(
        None, stage="catalog", level="secondary", unit="object", doc="options of the catalog computation")
    cluster_catalogs_filter: Union[Callable, str, None] = param(
        None, stage="catalog", level="secondary", unit="object",
        doc="row filter of the catalog: a query string over its columns (`'SNR_mean > 4 and Frequency_peak_Hz < 8'`: "
            "column names, numbers, comparisons, and/or/not, & | ~, arithmetic, parentheses and abs, sqrt, log, log10, "
            "exp, nothing else) or a function of the DataFrame returning a boolean mask")
    phase_separation: Union[PhaseSeparator, Callable, None] = param(
        None, stage="catalog", level="secondary", unit="object",
        doc="phase separator applied to the clusters (`cats.stages.phaseseparation`), None for none")

    # projection and inverse transform
    projection: bool = param(False, stage="inverse", level="secondary", unit="bool",
                             doc="whether the clusters are projected onto time (detected intervals and picks)")
    inverse_transform: bool = param(False, stage="inverse", level="secondary", unit="bool",
                                    doc="whether the inverse transform of the kept coefficients is applied (denoising)")
    background_weight: Union[float, None] = param(
        None, stage="inverse", level="minor", unit="fraction", ge=0.0,
        doc="weight of the pixels outside the clusters in the inverse transform; None is 0")

    # misc
    name: str = param("CATS", stage="misc", level="secondary", unit="text", doc="name of the model")

    def __init__(self, **kwargs):
        """
            Parameters: see `describe()` and `parameter_catalog()`;
            every field above carries its stage, level, unit, bounds and meaning.
        """
        try:
            super().__init__(**kwargs)
        except ValidationError as error:
            raise_for_unknown(type(self), error)
        self._remember_init(kwargs)
        self._set_params()

    def __getattr__(self, name):
        # derived quantities (`stft_hop_len`, `min_duration_len`, `operator`, ...) are read from `_resolved`
        private = object.__getattribute__(self, '__pydantic_private__') or {}
        resolved = private.get('_resolved')
        if resolved is not None and name in resolved.__dataclass_fields__:
            return getattr(resolved, name)
        return super().__getattr__(name)

    # ------------------------------------------------------------------ parameters
    def _set_params(self):
        """The derived quantities from the parameters through the operator (`cats.derived`): the operator, the
        B-E-DATE frame, the sizes over frequency, time and traces, the catalog options and the B-E-DATE groups."""
        d = DERIVED_CLASSES[self.transform]()
        op = self._make_operator(d)
        d.tf_dt_sec = op.tf_dt_sec
        d.time_edge = op.time_edge
        if self.inverse_transform:
            op.check_invertible()
        self._set_frame(d)
        self._set_frequency_sizes(d, op)
        self._set_time_sizes(d)
        self._set_catalog_options(d)
        self._set_bedate_groups(d, op)
        self._resolved = d

    def _make_operator(self, d):
        """The transform's operator on `d` (`STFT`, `CWT` or `MODWT`, and `operator`), with the STFT's derived
        window, hop and frequency quantities; returns the operator."""
        if self.transform == "stft":
            stft_kwargs = {} if self.stft_kwargs is None else self.stft_kwargs
            d.STFT = d.operator = STFTOperator(window_specs=(self.stft_window_type, self.stft_window_sec),
                                               overlap=self.stft_overlap, dt_sec=self.dt_sec, nfft=self.stft_nfft,
                                               backend=self.stft_backend, **stft_kwargs)
            d.stft_overlap_len = d.STFT.noverlap
            d.stft_overlap_sec = (d.stft_overlap_len - 1) * self.dt_sec
            d.stft_window = d.STFT.window
            d.stft_window_len = len(d.stft_window)
            d.stft_frequency = d.STFT.f
            d.stft_df = d.STFT.df
            d.stft_nfft = d.STFT.nfft
            d.stft_hop_len = d.STFT.hop
            d.stft_hop_sec = d.stft_hop_len * self.dt_sec
        elif self.transform == "cwt":
            d.cwt_kwargs = self.cwt_kwargs or {}
            d.CWT = d.operator = CWTOperator(dt_sec=self.dt_sec, wavelet=self.wavelet_type, scales=self.scales_type,
                                             nv=self.nvoices, **d.cwt_kwargs)
        else:
            if not isinstance(self.wavelet_type, str):
                raise ValueError(f"transform='modwt' takes `wavelet_type` as a filter name ('db4', 'sym8', ...), "
                                 f"got {self.wavelet_type!r}")
            d.modwt_levels = self.modwt_levels
            d.MODWT = d.operator = MODWTOperator(wavelet=self.wavelet_type, levels=self.modwt_levels, dt_sec=self.dt_sec,
                                                 analytic=True, align=True)  # the envelope per level, centred on the signal
        return d.operator

    def _set_frame(self, d):
        """The B-E-DATE stationary frame in frames and in seconds, at least the minimum block."""
        frame_sec = v if (v := self.stationary_frame_sec) is not None else 0.0
        d.stationary_frame_len = max(round(frame_sec / d.tf_dt_sec), get_min_bedate_block_size())
        d.stationary_frame_sec = d.stationary_frame_len * d.tf_dt_sec

    def _set_frequency_sizes(self, d, op):
        """The band and the cluster sizes over frequency: the STFT's grid is fixed (bins, Hz); the CWT's and the
        MODWT's are octave grids (a size in octaves is `rows_per_octave` rows: the voices, or one level) whose band
        is resolved per record by `resolve_run_grid`."""
        rows_per_octave = op.rows_per_octave
        if self.transform == "stft":
            grid = op.resolve_grid(None, band_Hz=self.freq_bandpass_Hz)  # the same for every record
            d.freq_bandpass_Hz, d.freq_bandpass_slice = grid.band_Hz, grid.kept
            d.freq_bandwidth_Hz = d.freq_bandpass_Hz[1] - d.freq_bandpass_Hz[0]
            d.cluster_size_f_len = max(round(self.cluster_size_f_Hz / d.stft_df), 1)
            d.cluster_size_f_octaves = self.cluster_size_f_octaves or -1.0
            d.cluster_distance_f_octaves = self.cluster_distance_f_octaves or -1.0
            d.cluster_distance_f_Hz = v if (v := self.cluster_distance_f_Hz) is not None else d.stft_df
            d.cluster_distance_f_len = max(round(d.cluster_distance_f_Hz / d.stft_df), 1)
            if d.cluster_size_f_octaves <= 0.0:
                if not ((fbw := d.freq_bandwidth_Hz) > (csf := self.cluster_size_f_Hz)):
                    raise ValueError(f"Frequency bandpass width `{fbw}` must be bigger than min frequency cluster size `{csf}`")
        else:
            d.bandpass_scale_octaves = format_interval_by_limits(self.bandpass_scale_octaves, (0, None))
            d.cluster_size_f_octaves = self.cluster_size_f_octaves if self.cluster_size_f_octaves is not None else 2.0
            d.cluster_size_f_len = max(round(d.cluster_size_f_octaves * rows_per_octave), 1)
            d.cluster_distance_f_octaves = self.cluster_distance_f_octaves or 1 / rows_per_octave
            d.cluster_distance_f_len = max(round(d.cluster_distance_f_octaves * rows_per_octave), 1)
            if (d.bandpass_scale_octaves[0] is not None) and (d.bandpass_scale_octaves[1] is not None):
                bandwidth = d.bandpass_scale_octaves[1] - d.bandpass_scale_octaves[0]
                if not (bandwidth > (css := d.cluster_size_f_octaves)):
                    raise ValueError(f"Scale bandwidth `{bandwidth}` must be bigger than min scale cluster size `{css}`")

    def _set_time_sizes(self, d):
        """The cluster sizes and distances over time and traces, and the projection's minimum duration and
        separation in frames and seconds."""
        d.cluster_size_t_len = max(round(self.cluster_size_t_sec / d.tf_dt_sec), 1)
        d.cluster_size_trace_len = self.cluster_size_trace
        d.cluster_distance_t_sec = v if (v := self.cluster_distance_t_sec) is not None else d.tf_dt_sec
        d.cluster_distance_t_len = max(round(d.cluster_distance_t_sec / d.tf_dt_sec), 1)
        d.cluster_distance_trace_len = self.cluster_distance_trace

        d.min_duration_len = max(d.cluster_size_t_len, 1)  # `-1` to include bounds (0, 1, 0)
        d.min_separation_len = max(d.cluster_distance_t_len + 1, 2)  # `+1` to exclude bounds (1, 0, 1)
        d.min_duration_sec = d.min_duration_len * d.tf_dt_sec
        d.min_separation_sec = d.min_separation_len * d.tf_dt_sec

    def _set_catalog_options(self, d):
        """The catalog functions (the event-ID recorder first; the inputs stay as given, so a parameter round trip
        through `main_params` is idempotent), the maps the requested kernels read, a copy of the options, and the
        filter string checked against its grammar (the columns are checked at filter time)."""
        if isinstance(self.cluster_catalogs_filter, str):
            check_catalog_query(self.cluster_catalogs_filter)  # a bad expression fails here and at JSON load
        if self.cluster_catalogs_funcs is None:
            d.cluster_catalogs_funcs = [event_id_recorder, default_attributes]
        elif event_id_recorder not in self.cluster_catalogs_funcs:
            d.cluster_catalogs_funcs = [event_id_recorder] + list(self.cluster_catalogs_funcs)
        else:
            d.cluster_catalogs_funcs = list(self.cluster_catalogs_funcs)

        d.cluster_feature_distributions = list(self.cluster_feature_distributions or ['spectrogram', 'spectrogram_SNR'])
        if 'spectrogram_event_ID' not in d.cluster_feature_distributions:
            d.cluster_feature_distributions = d.cluster_feature_distributions + ['spectrogram_event_ID']
        # the maps the requested kernels read join the list (`coefficients`,
        # `spectrogram`), so the catalog stage receives them; `_deleted_after`
        # keeps the coefficients alive until then when a kernel reads them
        for kernel in self._requested_kernels():
            reads = getattr(kernel, "distribution", None)
            if reads and reads not in d.cluster_feature_distributions:
                d.cluster_feature_distributions.append(reads)

        # a copy: `_run` adds `update_cluster_ID` to the resolved options, never to the field
        d.cluster_catalogs_opts = dict(self.cluster_catalogs_opts) if self.cluster_catalogs_opts is not None else {}

    def _set_bedate_groups(self, d, op):
        """B-E-DATE grouping of the rows: bins or octaves for the STFT (its groups are fixed), rows of the octave
        grids (their groups follow the record's grid, `resolve_run_grid`)."""
        rows_per_octave = op.rows_per_octave
        if self.transform == "stft":
            d.bedate_freq_grouping_Hz = self.bedate_freq_grouping_Hz or d.stft_df
            d.bedate_freq_grouping_octaves = self.bedate_freq_grouping_octaves or 0.0
            d.is_octaves_step = d.bedate_freq_grouping_octaves > 0.0
            d.freq_group_step = d.bedate_freq_grouping_octaves if d.is_octaves_step \
                else max(int(round(d.bedate_freq_grouping_Hz / d.stft_df)), 1)
            d.frequency_groups_indexes = self._frequency_groups(d, op.n_frequencies())
        else:
            d.bedate_freq_grouping_octaves = self.bedate_freq_grouping_octaves or 1 / rows_per_octave
            d.is_octaves_step = False
            d.freq_group_step = max(round(d.bedate_freq_grouping_octaves * rows_per_octave), 1)

    def _requested_kernels(self):
        """The attribute kernels of `cluster_attribute_kernels`, names resolved (empty without any)."""
        if not self.cluster_attribute_kernels:
            return []
        return [kernel for group in resolve_attribute_kernels(None, self.cluster_attribute_kernels) for kernel in group]

    @staticmethod
    def _frequency_groups(derived, n_rows):
        """The B-E-DATE row groups of `n_rows` rows with the grouping step of `derived` (`date.divide_into_groups`)."""
        return divide_into_groups(num_freqs=n_rows, group_step=derived.freq_group_step,
                                  is_octaves_step=derived.is_octaves_step, fft_base=derived.operator.fft_base)

    def resolve_run_grid(self, n_samples):
        """The grid of one record (`derived.RunGrid`): the operator's rows for `n_samples` samples and the band
        kept on them (`resolve_grid`), the operator restricted to those rows when `define_scales_by_bandpass`
        applies (a new operator: the model's own is never written), and the B-E-DATE groups of the rows. `run`
        resolves it once from the whole record's length and every chunk uses it, so chunked and whole runs share
        one grid and a run never changes what the next one sees."""
        op = self.operator
        band_scales = format_interval_by_limits(self.bandpass_scale_octaves, (0, None))
        grid = op.resolve_grid(n_samples, band_Hz=self.freq_bandpass_Hz, band_scales=band_scales)
        run_operator, scales, frequencies, kept = op, grid.scales, grid.frequencies, grid.kept
        if grid.scales is not None and self.define_scales_by_bandpass:
            run_operator = op.restricted(grid)
            if run_operator is not op:  # the CWT computes the kept scales only; the MODWT computes every level
                scales, frequencies, kept = grid.scales[grid.kept], grid.frequencies[grid.kept], slice(None)
        groups = self._frequency_groups(self.resolved, len(frequencies))
        context = run_operator.context_samples(scales[kept] if scales is not None else None)
        return RunGrid(operator=run_operator, scales=scales, frequencies=frequencies, kept=kept, groups=groups,
                       band_Hz=grid.band_Hz, band_scales=grid.band_scales, n_samples=int(n_samples),
                       context_samples=int(context))

    # ------------------------------------------------------------------ chunks
    def _samples_per_frame(self, grid):
        """Samples of one time-frequency frame: the STFT's hop, one for the undecimated transforms."""
        return max(int(round(grid.operator.tf_dt_sec / self.dt_sec)), 1)

    def chunk_context(self, grid):
        """`(context_samples, context_frames, whole_frames)` of `chunk_context_sec` on `grid`: the context on each
        side of a chunk in samples and in frames (the largest a chunk takes), and for the 'frames' mode the number
        of whole stationary frames that cover the larger of the transform's transient and the clustering
        neighbourhood (0 otherwise); in that mode a chunk also completes the frames its cut falls in, so the
        context is up to `whole + 1` frames a side. After a memory fallback (`split_data_by_memory`) the context
        is the transform's transient."""
        hop = self._samples_per_frame(grid)
        mode = self.chunk_context_sec
        if mode is None:
            return 0, 0, 0
        if self._chunk_context_fallback is not None:
            samples = int(np.ceil(self._chunk_context_fallback / hop)) * hop
            return samples, samples // hop, 0
        if mode == "frames":
            neighbourhood = int(self.resolved.cluster_distance_t_len + self.resolved.cluster_size_t_len)
            frames = max(int(np.ceil(grid.context_samples / hop)), neighbourhood, 1)
            whole = max(int(np.ceil(frames / self.resolved.stationary_frame_len)), 1)
            frame_samples = int(self.resolved.stationary_frame_len) * hop
            return (whole + 1) * frame_samples, (whole + 1) * int(self.resolved.stationary_frame_len), whole
        samples = int(np.ceil(float(mode) / self.dt_sec / hop)) * hop  # a hop multiple: the chunk's frames stay the record's
        return samples, samples // hop, 0

    def chunk_plan(self, n_samples, n_chunks, grid, span=None):
        """The chunks of a record of `n_samples` samples (`derived.Chunk` each): the cores are the sample cuts of
        `np.array_split` at frame boundaries (hop multiples), their union the record. 'frames': the padded chunk
        holds every whole stationary frame of the record's own table (`get_interval_division`, what B-E-DATE
        divides the whole record into) that overlaps the core, plus `whole` frames of context on each side
        (`chunk_context`), so every noise frame the chunk estimates is the record's, whole; the padded chunk's
        frames are the record's because the frames map to samples by the hop; a circular transform's first and
        last chunks take their context from the record's other end, as the whole transform sees it (a record of
        fewer frames than the context needs gets no repeated frame, and its ends are then not the whole run's). A
        duration, or the transient after a memory fallback: the cores padded by that much, the padded chunk's own
        frames. None: the cores alone, as in CATS 0.3. With `span=(a, b)` the cores partition that span of the
        record and the rest is context only (`run(core=...)`)."""
        op = grid.operator
        hop = self._samples_per_frame(grid)
        n_frames = len(op.forward_time_axis(n_samples))
        context, context_frames, whole = self.chunk_context(grid)
        if self.chunk_context_sec is None:
            mode = "none"
        elif self.chunk_context_sec == "frames" and self._chunk_context_fallback is None:
            mode = "frames"
        else:
            mode = "duration"
        n_chunks = max(1, int(n_chunks))
        a0, b0 = (0, n_samples) if span is None else (int(span[0]), int(span[1]))
        cores = []
        for samples in np.array_split(np.arange(a0, b0), n_chunks):
            a, b = int(samples[0]), int(samples[-1]) + 1
            if mode != "none":  # the cut at a frame boundary of the record
                a = max(a0, (a // hop) * hop)
                b = b0 if b >= b0 else (b // hop) * hop
            cores.append((a, b))
        chunks = []
        if mode == "frames":
            table = get_interval_division(N=n_frames, L=int(self.resolved.stationary_frame_len))
            n_rows = len(table)
            circular = bool(getattr(op, "circular", False)) and n_chunks > 1 and span is None
            span = lambda r: (int(table[r, 0]) * hop, min((int(table[r, 1]) + 1) * hop, n_samples))  # a row's samples
            row_of = lambda frame: int(np.searchsorted(table[:, 1], frame))  # the row holding a frame
            for a, b in cores:
                r_first, r_last = row_of(a // hop), row_of((b - 1) // hop)
                wanted = range(r_first - whole, r_last + whole + 1)
                order = []
                for r in wanted:
                    r = r % n_rows if circular else min(max(r, 0), n_rows - 1)
                    if r not in order:  # a short record: no frame twice
                        order.append(r)
                pieces, frames, offset, core_offset = [], [], 0, None
                for r in order:  # consecutive rows of the table join one piece
                    s0, s1 = span(r)
                    if pieces and pieces[-1][1] == s0:
                        pieces[-1] = (pieces[-1][0], s1)
                    else:
                        pieces.append((s0, s1))
                    if r == r_first:
                        core_offset = offset + (a - s0)
                    frames.append([offset // hop, offset // hop + (s1 - s0 - 1) // hop])
                    offset += s1 - s0
                j0 = core_offset // hop
                j1 = j0 + len(op.forward_time_axis(b - a))
                chunks.append(Chunk(pieces=pieces, core=(a, b), core_offset=core_offset, core_frames=(j0, j1),
                                    frames=np.array(frames), record_start=a == 0, record_end=b == n_samples,
                                    mode=mode, context_samples=context))
            return chunks
        for a, b in cores:
            s0, s1 = max(a - context, 0), min(b + context, n_samples)
            j0 = int(np.ceil((a - s0) / hop))
            j1 = j0 + len(op.forward_time_axis(b - a))
            chunks.append(Chunk(pieces=[(s0, s1)], core=(a, b), core_offset=a - s0, core_frames=(j0, j1), frames=None,
                                record_start=a == 0, record_end=b == n_samples, mode=mode, context_samples=context))
        return chunks

    def _merge_record_frames(self, result, grid, n_samples, span=None):
        """After the concatenation of frame-aligned chunks: the record's own frame table (clipped to `span` when
        the result is a span of the record) instead of the chunks' clipped pieces of it, with one noise column per
        frame (every piece of a frame carries the frame's level)."""
        hop = self._samples_per_frame(grid)
        table = get_interval_division(N=len(grid.operator.forward_time_axis(n_samples)),
                                      L=int(self.resolved.stationary_frame_len))
        a0, b0 = (0, n_samples) if span is None else span
        fa, n_core = a0 // hop, len(grid.operator.forward_time_axis(b0 - a0))
        pieces = np.asarray(result.time_frames)
        starts = np.rint((pieces[:, 0] - result.tf_t0_sec) / result.tf_dt_sec).astype(np.int64) + fa
        first = np.unique(np.searchsorted(table[:, 1], starts), return_index=True)[1]
        inside = (table[:, 1] >= fa) & (table[:, 0] < fa + n_core)
        clipped = np.stack([np.maximum(table[inside, 0], fa), np.minimum(table[inside, 1], fa + n_core - 1)], axis=1) - fa
        result.time_frames = clipped * result.tf_dt_sec + result.tf_t0_sec
        if getattr(result, "noise_std", None) is not None:
            result.noise_std = np.ascontiguousarray(result.noise_std[..., first])

    @staticmethod
    def _relabel_dense(labels):
        """The cluster labels of every map renumbered 1..K in place (the clusters that vanished with the context):
        a lookup table over the labels present, linear in the pixels (`np.unique` sorted every map before)."""
        flat = labels.reshape(-1, labels.shape[-2], labels.shape[-1])
        for k in range(flat.shape[0]):
            largest = int(flat[k].max())
            if largest <= 0:
                continue
            present = np.bincount(flat[k].ravel(), minlength=largest + 1) > 0
            present[0] = False
            lookup = np.cumsum(present).astype(labels.dtype)  # 1..K over the labels present, 0 stays 0
            lookup[0] = 0
            flat[k] = lookup[flat[k]]

    def _trim_to_core(self, result_container, chunk):
        """After the clustering: every map, mask and the noise frames cut to the chunk's core frames, the cluster
        labels renumbered; the padded cluster map and trim mask kept for the inverse (`apply_Inverse` pops them)."""
        j0, j1 = chunk.core_frames
        result_container['_padded_masks'] = (result_container.get('spectrogram_cluster_ID'),
                                             result_container.get('spectrogram_trim_mask'))
        maps = ("spectrogram", "spectrogram_SNR", "spectrogram_trim_mask", "spectrogram_trim_mask_aggr",
                "spectrogram_event_ID", "spectrogram_cluster_ID")
        done = {}
        for key in maps:
            value = result_container.get(key)
            if value is None:
                continue
            if id(value) in done:  # without phase separation the event map is the cluster map
                result_container[key] = done[id(value)]
                continue
            done[id(value)] = result_container[key] = np.ascontiguousarray(value[..., j0:j1])
        for key in ("spectrogram_cluster_ID", "spectrogram_event_ID"):
            value = result_container.get(key)
            if value is not None and value is not result_container.get('_relabelled'):
                self._relabel_dense(value)
                result_container['_relabelled'] = value
        result_container.pop('_relabelled', None)
        frames = result_container['time_frames']
        inside = (frames[:, 1] >= j0) & (frames[:, 0] < j1)
        clipped = np.stack([np.maximum(frames[inside, 0], j0), np.minimum(frames[inside, 1], j1 - 1)], axis=1) - j0
        result_container['time_frames'] = clipped
        if result_container.get('noise_std') is not None:
            result_container['noise_std'] = np.ascontiguousarray(result_container['noise_std'][..., inside])

    def _run_grid(self, n_samples):
        """The pinned grid (`_pin_grid`) or the grid resolved for `n_samples`."""
        return self._pinned_grid if self._pinned_grid is not None else self.resolve_run_grid(n_samples)

    @contextmanager
    def _pin_grid(self, n_samples):
        """Within the block `run` uses the grid of a record of `n_samples` samples instead of resolving one per
        call: `run_to_file` pins the whole file's grid for its file chunks."""
        self._pinned_grid = self.resolve_run_grid(n_samples)
        try:
            yield self._pinned_grid
        finally:
            self._pinned_grid = None

    @property
    def resolved_params(self):
        """ `main_params` with the values resolved from the data for the parameters that default from it
            (`Derived.RESOLVED_PARAMETERS`): what a result records as its `main_params`.
        """
        params = self.main_params
        params.update({name: getattr(self._resolved, name) for name in type(self._resolved).RESOLVED_PARAMETERS})
        return params

    def save(self, filename, format=None, as_dict=None):
        """
            Saves the model's parameters (`main_params`) as JSON with a format version (`io.formats`):
            `filename` gets `.json` when it has no extension. `format='pickle'` (or a `.pickle` name) pickles
            the instance instead, the only way to keep a callable that has no import path; that file loads
            only with `load(path, allow_pickle=True)`.
            `as_dict` is deprecated: the JSON format always stores parameters.
        """
        if as_dict is not None:
            warnings.warn("`as_dict` is deprecated: `save` writes the parameters as JSON", DeprecationWarning,
                          stacklevel=2)
        return save_model(self, filename, format)

    @classmethod
    def load(cls, filename, by_param_set='main_params', allow_pickle=False):
        """
            Loads a model from a JSON file (`io.formats`); `filename` may be the stem (`.json` is tried). A
            legacy pickle loads only with `allow_pickle=True` (a deprecation warning): unpickling runs any code
            the file carries, so only a file you wrote yourself is safe to load.

            Arguments:
                filename : str : path to the file with CATS object.
                by_param_set : str : for a pickled instance, which set of parameters rebuilds the model:
                    'all_params', 'main_params', 'init_params'; None returns the pickled object itself.
                allow_pickle : bool : unpickle a `.pickle` / `.pkl` path (False refuses it with the reason).
        """
        return load_model(cls, filename, by_param_set, allow_pickle=allow_pickle)

    @classmethod
    def from_result(cls, result):
        """A model with the parameters a result recorded (`main_params`)."""
        return cls(**result.main_params)

    # ------------------------------------------------------------------ stages
    def apply_Transform(self, result_container, /, grid):
        """The forward transform on the record's grid (`resolve_run_grid`): the coefficients and their magnitude,
        the frequencies and, for a grid that follows the record, its scales and their B-E-DATE groups."""
        if grid.scales is not None:
            result_container['scales'] = grid.scales
            result_container['scales_groups_indexes'] = grid.groups
        result_container['frequencies'] = grid.frequencies
        result_container['coefficients'] = grid.operator * result_container['signal']
        result_container['spectrogram'] = np.abs(result_container['coefficients'])

    def apply_BEDATE(self, result_container, /, grid, chunk=None):
        """B-E-DATE noise estimation per row group and stationary frame, the SNR map and the trimmed mask (rows
        outside the band and the edge frames zeroed), then the mask aggregated over `aggr_clustering_axis`. With a
        `chunk` the frames are the chunk's table and the core's frames at the record's ends are
        zeroed as in the whole run (a circular transform's chunk has context there, the record has not)."""
        result_container['time_frames'] = chunk.frames if chunk is not None and chunk.frames is not None else \
            get_interval_division(N=result_container['spectrogram'].shape[-1], L=self.stationary_frame_len)

        SNR, T, STD, THR = BEDATE_trimming(result_container['spectrogram'],
                                           grid.groups, grid.kept,
                                           result_container['time_frames'], self.minSNR, self.time_edge,
                                           Q=self.date_Q, Nmin_percentile=self.date_Nmin_percentile,
                                           bigSNR=self.date_bigSNR, original_mode=self.date_original_mode,
                                           fft_base=grid.operator.fft_base, dim=grid.operator.trimming_dim)

        if chunk is not None and self.time_edge > 0:
            j0, j1 = chunk.core_frames
            if chunk.record_start:
                T[..., j0:j0 + self.time_edge] = False
            if chunk.record_end:
                T[..., max(j1 - self.time_edge - 1, j0):j1] = False
        result_container['spectrogram_SNR'] = SNR
        result_container['spectrogram_trim_mask'] = T
        result_container['noise_std'] = STD
        result_container['noise_threshold_conversion'] = THR

        # Aggregate trimmed spectrogram over `aggr_clustering_axis` by `aggr_clustering_func`
        # Useful if multi-component data are used (3-C or receiver groups)
        result_container['spectrogram_trim_mask_aggr'] = aggregate_array_by_axis_and_func(T,
                                                                                          self.aggr_clustering_axis,
                                                                                          func='any', min_last_dims=2)

    def apply_Clustering(self, result_container, /):
        """The cluster map of the trimmed mask (`clustering.Clustering`) with the resolved sizes and distances."""
        mc = self.clustering_multitrace
        q = (self.cluster_distance_trace_len,) * mc + (self.cluster_distance_f_len, self.cluster_distance_t_len)
        s = (self.cluster_size_trace_len,) * mc + (self.cluster_size_f_len, self.cluster_size_t_len)
        # on a log-spaced grid the sizes in octaves are already rows (`cluster_size_f_len`); on a linear grid the
        # clustering converts the octaves per row
        freq_octaves = (-1.0, -1.0) if self.operator.octave_grid \
            else (self.resolved.cluster_size_f_octaves, self.resolved.cluster_distance_f_octaves)

        result_container['spectrogram_cluster_ID'] = Clustering(result_container['spectrogram_trim_mask_aggr'],
                                                                q=q, s=s, freq_octaves=freq_octaves)
        result_container['spectrogram_event_ID'] = result_container['spectrogram_cluster_ID']

    def apply_PhaseSeparation(self, result_container, /, tf_time):
        """The cluster map replaced by the phase map of `phase_separation`; the cluster map stays as
        `spectrogram_event_ID`."""
        cluster_ID = result_container['spectrogram_cluster_ID']
        d_name = self.phase_separation.on_distribution_name
        values_dict = {d_name: result_container[d_name]}

        self.phase_separation.update_params(self)

        Maps = NewMapFromClusters(values_dict=values_dict,
                                  CID=cluster_ID,
                                  freq=result_container['frequencies'],
                                  time=tf_time,
                                  map_funcs=[self.phase_separation],
                                  out_dtypes=[cluster_ID.dtype],
                                  out_is_aggr=[True],
                                  aggr_clustering_axis=self.aggr_clustering_axis)

        result_container['spectrogram_cluster_ID'] = Maps[0]  # Phase IDs

    def apply_ClusterCatalogs(self, result_container, /, tf_time, chunk=None):
        """The cluster catalog (`ClusterCatalogs`) of the cluster map with the configured attribute functions and
        kernels. With a `chunk` the maps are already cut to its core frames (`_trim_to_core`) and the padded
        coefficients enter as a view on the core frames."""
        opts = dict(self.resolved.cluster_catalogs_opts)  # a copy: the user's options must survive the call

        feature_funcs = self.resolved.cluster_catalogs_funcs

        opts.setdefault("trace_dim_names", None)
        cluster_ID = result_container.get('spectrogram_cluster_ID', None)
        update_cluster_ID = opts.pop('update_cluster_ID', False)

        vals_keys = list(self.resolved.cluster_feature_distributions)
        if 'spectrogram_event_ID' not in vals_keys:
            vals_keys.append('spectrogram_event_ID')
        if not (isinstance(vals_keys, (list, tuple)) and len(vals_keys) > 0):
            raise TypeError("expected isinstance(vals_keys, (list, tuple)) and len(vals_keys) > 0")

        values_dict = {}
        for name in vals_keys:
            val = result_container.get(name, None)  # take feature distribution from 'result_container'
            if val is not None:
                values_dict[name] = val

        # the coefficients are the only map `_trim_to_core` leaves padded (the inverse needs the context)
        if chunk is not None and 'coefficients' in values_dict:
            values_dict['coefficients'] = values_dict['coefficients'][..., slice(*chunk.core_frames)]

        # distributions with the trim mask's shape are masked at the cluster pixels (no full-size products)
        mask = None if self.full_aggregated_mask else result_container['spectrogram_trim_mask']

        if (cluster_ID is not None) and (len(values_dict) > 0):

            catalog = ClusterCatalogs(values_dict=values_dict,
                                      CID=cluster_ID,
                                      freq=result_container['frequencies'],
                                      time=tf_time,
                                      feature_funcs=feature_funcs,
                                      attribute_kernels=self.cluster_attribute_kernels,
                                      mask=mask,
                                      aggr_clustering_axis=self.aggr_clustering_axis,
                                      **opts)

            catalog = CATSResult.filter_cluster_catalogs(catalog,
                                                         self.cluster_catalogs_filter,
                                                         cluster_ID if update_cluster_ID else None)
        else:
            catalog = None

        result_container['cluster_catalogs'] = catalog

    def apply_Projection(self, result_container, /, grid, full_info):
        """The clusters projected onto time: the detected intervals and the picked features per trace
        (`stages.projection.ProjectCatalogs`) and, when kept, the likelihood (the clustered SNR summed over the
        band's rows)."""
        if full_info.get("likelihood", False):
            # Project SNR on time axis
            bandpass_slice = (..., grid.kept, slice(None))
            SNR = result_container['spectrogram_SNR'][bandpass_slice]
            T = result_container['spectrogram_trim_mask'][bandpass_slice]
            CID = result_container['spectrogram_cluster_ID'][bandpass_slice]
            S = SNR * T * (CID > 0)
            result_container['likelihood'] = S.sum(axis=-2)  # removed the normalization, for simplicity

        # Extracts intervals of events
        trace_shape = result_container['spectrogram_cluster_ID'].shape[:-2]
        intervals, features = ProjectCatalogs(trace_shape,
                                              result_container['cluster_catalogs'],
                                              dt_sec=self.tf_dt_sec,
                                              min_separation_sec=self.resolved.cluster_distance_t_sec,
                                              min_duration_sec=0.0,
                                              features_cols=None)

        result_container['detected_intervals'] = intervals
        result_container['picked_features'] = features

    def apply_Inverse(self, result_container, /, grid, N):
        """The denoised signal: the coefficients kept by the cluster map (and the trim mask) inverted in blocks of
        traces, the masked product filled by a numba kernel into a reused buffer (`stages.masking`)."""
        padded = result_container.pop('_padded_masks', None)  # a chunk's maps before the trimming
        cluster_map = padded[0] if padded is not None else result_container['spectrogram_cluster_ID']
        trim_mask = padded[1] if padded is not None else result_container['spectrogram_trim_mask']
        mask = None if self.full_aggregated_mask else trim_mask
        signal = masked_inverse(grid.operator, result_container['coefficients'],
                                cluster_map,
                                mask=mask, background_weight=self.background_weight)
        result_container['signal_denoised'] = signal[..., :N]

    def apply_func(self, func_name, result_container, status_keeper, process_name=None, **kwargs):
        """Runs the stage method `func_name` on the result container under the status keeper's timing."""
        process_name = process_name or func_name
        with status_keeper(current_process=process_name):
            getattr(self, func_name)(result_container, **kwargs)

    # ------------------------------------------------------------------ the run
    def _deleted_after(self, stage, full_info):
        """What `del_vals_by_keys` drops after `stage` unless `full_info` keeps it: the memory model
        (`_memory_stages`) reads the same table, so the estimate and the run agree."""
        keep_map = self.projection or self.inverse_transform  # the cluster map and the mask serve a later stage
        mask_needed_later = self.projection and full_info.get("likelihood", False)
        return {
            "transform": ['signal'] + ['coefficients'] * (not self.inverse_transform and
                                                          'coefficients' not in self.resolved.cluster_feature_distributions),
            "bedate": ['spectrogram_trim_mask'] * (bool(self.full_aggregated_mask) and not mask_needed_later
                                                   and not self.inverse_transform),
            "catalog": ['spectrogram', 'spectrogram_event_ID', 'spectrogram_trim_mask_aggr'] +
                       ['spectrogram_SNR'] * (not self.projection) +
                       ['spectrogram_cluster_ID', 'spectrogram_trim_mask'] * (not keep_map) +
                       ['coefficients'] * (not self.inverse_transform),  # kept this far for a kernel only
            "projection": ['spectrogram_SNR', 'likelihood', 'detection'] +
                          ['spectrogram_cluster_ID', 'spectrogram_trim_mask'] * (not self.inverse_transform),
            "inverse": ['spectrogram_trim_mask', 'coefficients', 'spectrogram_cluster_ID'],
        }[stage]

    def _run(self, x, /, grid, verbose=False, full_info=False, chunk=None):
        """One chunk through the stages on the record's `grid` (`resolve_run_grid`); the result of the chunk. With
        a `Chunk`, `x` is the padded chunk: the stages run on it with its frame table, the maps are trimmed to the
        core after the clustering, the inverse runs on the padded coefficients and the result keeps the core."""
        full_info = self.parse_info_dict(full_info)
        op = grid.operator
        N = x.shape[-1]

        result = dict.fromkeys(full_info.keys())
        result['signal'] = x
        history = StatusKeeper(verbose=verbose)

        self.apply_func(func_name='apply_Transform', result_container=result, status_keeper=history,
                        process_name=op.name, grid=grid)
        del_vals_by_keys(result, full_info, self._deleted_after("transform", full_info))
        tf_time = op.forward_time_axis(N)

        self.apply_func(func_name='apply_BEDATE', result_container=result, status_keeper=history,
                        process_name='B-E-DATE trimming', grid=grid, chunk=chunk)
        del_vals_by_keys(result, full_info, self._deleted_after("bedate", full_info))

        self.apply_func(func_name='apply_Clustering', result_container=result, status_keeper=history,
                        process_name='Clustering')

        if self.phase_separation is not None:
            self.apply_func(func_name='apply_PhaseSeparation', result_container=result, status_keeper=history,
                            process_name='Phase separation', tf_time=tf_time)

        trimmed = chunk is not None and chunk.mode != "none"
        if trimmed:
            self._trim_to_core(result, chunk)
            a, b = chunk.core_offset, chunk.core_offset + (chunk.core[1] - chunk.core[0])
            tf_time = op.forward_time_axis(b - a)
            result['signal'] = x[..., a:b]

        self.resolved.cluster_catalogs_opts.setdefault('update_cluster_ID', True)
        self.apply_func(func_name='apply_ClusterCatalogs', result_container=result, status_keeper=history,
                        process_name='Cluster catalog', tf_time=tf_time, chunk=chunk if trimmed else None)
        del_vals_by_keys(result, full_info, self._deleted_after("catalog", full_info))

        if self.projection:
            self.apply_func(func_name='apply_Projection', result_container=result, status_keeper=history,
                            process_name='Projecting intervals', grid=grid, full_info=full_info)
            del_vals_by_keys(result, full_info, self._deleted_after("projection", full_info))

        if self.inverse_transform:
            self.apply_func(func_name='apply_Inverse', result_container=result, status_keeper=history,
                            process_name=f'Inverse {op.name}', grid=grid, N=N)
            if trimmed:
                result['signal_denoised'] = result['signal_denoised'][..., a:b].copy()  # a view keeps the padded array
            del_vals_by_keys(result, full_info, self._deleted_after("inverse", full_info))
        result.pop('_padded_masks', None)
        if trimmed:
            N = b - a
            if result.get('coefficients') is not None:
                result['coefficients'] = np.ascontiguousarray(result['coefficients'][..., slice(*chunk.core_frames)])

        history.print_total_time()

        # the band as resolved on this record's grid goes with the result, not onto the model
        main_params = {**self.resolved_params, "freq_bandpass_Hz": grid.band_Hz}
        if grid.scales is not None:
            main_params["bandpass_scale_octaves"] = grid.band_scales
        from_full_info = {kw: result.get(kw, None) for kw in full_info if kw != 'frequencies'}
        return self.result_class(dt_sec=self.dt_sec,
                                 tf_dt_sec=op.tf_dt_sec,
                                 tf_t0_sec=tf_time[0],
                                 time_npts=N,
                                 tf_time_npts=len(tf_time),
                                 frequencies=grid.frequencies,
                                 time_frames=result['time_frames'] * op.tf_dt_sec + tf_time[0],
                                 minSNR=self.minSNR,
                                 history=history,
                                 frequency_groups_indexes=grid.groups,
                                 main_params=main_params,
                                 **from_full_info)

    def run(self, x: Union[np.ndarray, "obspy.Stream"],
            /,
            verbose: bool = False,
            full_info: Union[bool, str, List[str]] = False,
            core=None):
        """
            Runs the pipeline on the given dataset. If the data processing does not fit the available memory,
            the data are split into chunks along time and the chunk results concatenated.

            Arguments:
                x : np.ndarray (..., N) : input data with any number of dimensions, but the last axis `N` must be Time.
                        A one-dimensional record is one trace: every array of the result carries a trace axis of one.
                        A batch without traces, `(0, N)`, gives arrays without traces and a catalog without rows.
                core : (a, b) / None : the samples of `x` that are the record when the rest is context read around it
                        (a part of a longer record): the stages see the context, the
                        result holds `[a, b)` alone.
                verbose : bool : whether to print status and timing
                full_info : bool / str / List[str] : whether to save workflow stages for further quality control.
                        If `True`, then all stages are saved, if `False` then only the deliverables are saved
                        (the cluster catalog; `detected_intervals` and `picked_features` with `projection`;
                        `signal_denoised` with `inverse_transform`).
                        If string "plot" or "plt" is given, then only stages needed for plotting are saved.
                        Available workflow stages, if any is listed then saved to result:
                            - "signal" - input signal
                            - "coefficients" - time-frequency coefficients
                            - "spectrogram" - absolute value of `coefficients`
                            - "noise_std" - noise level, standard deviation
                            - "noise_threshold_conversion" - conversion to threshold from `noise_std`
                            - "spectrogram_SNR" - `spectrogram / noise_std`
                            - "spectrogram_trim_mask" - `spectrogram_SNR` trimmed by `minSNR`
                            - "spectrogram_cluster_ID" - cluster indexes on the trimmed spectrogram
                            - "likelihood" - projected `spectrogram_SNR` of the clusters (`projection`)
                            - "detected_intervals", "picked_features" - intervals (start, end) in seconds and
                              the picked features per interval, `Time_peak_sec`, `SNR_peak`, `Frequency_peak_Hz`
                              (`projection`; always returned)
                            - "signal_denoised" - inverse transform of the kept coefficients (`inverse_transform`)
                            - "scales", "scales_groups_indexes" - the scale grid and its B-E-DATE groups (CWT)
        """
        data, stats = self.convert_input_data(x)
        if data.shape[-1] == 0:
            raise ValueError(f"the record has no samples (the last axis of the input {data.shape} is time)")

        grid = self._run_grid(data.shape[-1])  # once for the record: every chunk shares it
        if data.ndim == 1:  # a one-dimensional record is one trace: every array of the result carries a trace axis
            data = data[None]
        n_chunks = self.split_data_by_memory(data, full_info=full_info, to_file=False)
        span = None if core is None else (int(core[0]), int(core[1]))
        plan = self.chunk_plan(data.shape[-1], n_chunks, grid, span=span)
        results = []
        for chunk in tqdm(plan, desc='Data chunks', display=len(plan) > 1):
            padded = data[..., chunk.pieces[0][0]:chunk.pieces[0][1]] if len(chunk.pieces) == 1 else \
                np.concatenate([data[..., s0:s1] for s0, s1 in chunk.pieces], axis=-1)
            results.append(self._run(padded, grid, verbose=verbose, full_info=full_info,
                                     chunk=chunk if len(plan) > 1 or span is not None else None))  # one: as it is

        result = self.result_class.concatenate(*results)
        if (len(plan) > 1 or span is not None) and plan[0].mode == "frames":
            self._merge_record_frames(result, grid, data.shape[-1], span)
        result.memory_info = self.memory_record(self.memory_usage_estimate(data, full_info=full_info), len(plan), plan)
        setattr(result, "stats", stats)
        return result

    def apply(self, x: Union[np.ndarray, "obspy.Stream"],
              /,
              verbose: bool = False,
              full_info: Union[bool, str, List[str]] = False):
        """ Alias of `.run` (`.detect` and `.denoise` on the presets). """
        return self.run(x, verbose=verbose, full_info=full_info)

    # ------------------------------------------------------------------ files
    @staticmethod
    def run_to_file(model, run, x, /, path_destination, verbose=False, full_info=False, compress=False):
        """`run(x, ...)` saved to `<path_destination>.npz`, in file chunks when `x` does not fit the memory
        (`<stem>_chunk_<k>.npz`); an extension on the destination is dropped, the folder is kept. `model`
        plans the chunks (`split_data_by_memory`); a CATS model runs them with their context (`chunk_plan`)
        and saves the cores; the baselines call this with their own methods and split without
        context."""
        path_destination = Path(path_destination)
        path_destination.parent.mkdir(parents=True, exist_ok=True)
        stem = path_destination.with_suffix('') if path_destination.suffix.lower() in RESULT_EXTENSIONS + ('.mat',) \
            else path_destination
        filepath = stem.as_posix()

        # the whole file's grid for every file chunk (the baselines have no grid to pin)
        with model._pin_grid(x.shape[-1]) if hasattr(model, "_pin_grid") else nullcontext() as grid:
            if x.ndim == 1:  # a one-dimensional record is one trace (`run`)
                x = x[None]
            n_chunks = model.split_data_by_memory(x, full_info=full_info, to_file=True)
            if grid is not None:  # a CATS model: the file chunks with their context, the cores saved
                plan = model.chunk_plan(x.shape[-1], n_chunks, grid)
                estimate = model.memory_usage_estimate(x, full_info=full_info)
                chunks = [(chunk, np.concatenate([x[..., s0:s1] for s0, s1 in chunk.pieces], axis=-1)
                           if len(chunk.pieces) > 1 else x[..., chunk.pieces[0][0]:chunk.pieces[0][1]]) for chunk in plan]
            else:
                plan, chunks = None, [(None, fc) for fc in np.array_split(x, n_chunks, axis=-1)]
            single_chunk = len(chunks) <= 1
            for i, (chunk, data) in enumerate(tqdm(chunks, desc='File chunks', disable=single_chunk)):
                chunk_suffix = (f'_chunk_{i}' * (not single_chunk))
                path_i = filepath + chunk_suffix + '.npz'
                if plan is not None:
                    result = model._run(data, grid, verbose=verbose, full_info=full_info,
                                        chunk=chunk if not single_chunk else None)
                    result.memory_info = model.memory_record(estimate, len(plan), plan)
                else:
                    result = run(data, verbose=verbose, full_info=full_info)
                result.save(path_i, compress=compress)
                if verbose:
                    print("Result" + f" chunk {i}" * (not single_chunk), f"has been saved to `{path_i}`",
                          sep=' ', end='\n\n')

    @staticmethod
    def run_on_files(to_file, suffix, data_folder, data_format, result_folder, verbose, full_info, compress,
                     concurrency='auto', workers='auto', ahead=AHEAD):
        """`to_file(traces, save_path, ...)` over every `data_format` file of `data_folder`, the results next to
        the data or in `result_folder` with `suffix` (`common.files.process_files`); returns the regime used."""
        files, save_paths = files_and_save_paths(data_folder, data_format, result_folder, suffix)
        return process_files(files, save_paths, read=read_traces, process=to_file,
                             kwargs=dict(verbose=verbose, full_info=full_info, compress=compress),
                             concurrency=concurrency, workers=workers, ahead=ahead, verbose=verbose)

    def apply_to_file(self, x, /, path_destination, verbose=False, full_info=False, compress=False):
        """`run` saved to files (see `run_to_file`)."""
        self.run_to_file(self, self.run, x, path_destination=path_destination, verbose=verbose,
                         full_info=full_info, compress=compress)

    def apply_on_files(self, data_folder, data_format, result_folder=None,
                       verbose=False, full_info=False, compress=False,
                       concurrency='auto', workers='auto', ahead=AHEAD):
        """
            `apply_to_file` on every file of a folder.

            `concurrency`: `'auto'` (default) times the first file here and runs the rest the fastest predicted
            way; `'asyncio'` keeps the next files' reads in flight while this process works; `'processes'`
            runs the files on a spawned worker pool (`workers='auto'` or an integer); `'sequential'` is the
            plain loop. `ahead`: reads in flight of the pipeline. See `common.files`. Returns the regime used.
        """
        return self.run_on_files(self.apply_to_file, self.file_suffix, data_folder, data_format, result_folder,
                                 verbose, full_info, compress, concurrency=concurrency, workers=workers, ahead=ahead)

    # ------------------------------------------------------------------ result keys
    BASE_KEYS: ClassVar[tuple] = ("signal", "coefficients", "spectrogram", "noise_std", "noise_threshold_conversion",
                                  "spectrogram_SNR", "spectrogram_trim_mask", "spectrogram_trim_mask_aggr",
                                  "spectrogram_event_ID", "spectrogram_cluster_ID", "cluster_catalogs")
    PROJECTION_KEYS: ClassVar[tuple] = ("likelihood", "detection", "detected_intervals", "picked_features")
    GRID_KEYS: ClassVar[tuple] = ("scales", "frequencies", "scales_groups_indexes")  # of a grid that follows the record

    @classmethod
    def _switches(cls, projection, inverse_transform):
        """The switches given, or the class's defaults (the presets fix them) for the class-level key lists."""
        if projection is None:
            projection = cls.model_fields["projection"].default
        if inverse_transform is None:
            inverse_transform = cls.model_fields["inverse_transform"].default
        return bool(projection), bool(inverse_transform)

    @classmethod
    def get_all_keys(cls):
        """Every result key the pipeline can produce."""
        return list(cls.BASE_KEYS + cls.PROJECTION_KEYS + cls.GRID_KEYS + ("signal_denoised",))

    @classmethod
    def get_qc_keys(cls, projection=None, inverse_transform=None):
        # what `CATSResult.plot` reads
        """The result keys the plots read, for the given switches."""
        projection, inverse_transform = cls._switches(projection, inverse_transform)
        keys = ["signal", "spectrogram", "spectrogram_SNR", "spectrogram_trim_mask", "noise_std",
                "noise_threshold_conversion", "spectrogram_event_ID", "spectrogram_cluster_ID", "cluster_catalogs"]
        keys += ["likelihood", "detected_intervals", "picked_features"] * projection
        keys += ["signal_denoised"] * inverse_transform
        return keys

    @classmethod
    def get_cluster_catalog_keys(cls):
        """The result keys of the cluster maps."""
        return ["spectrogram_event_ID", "spectrogram_cluster_ID"]

    @classmethod
    def get_default_keys(cls, projection=None, inverse_transform=None):
        """The deliverables, always kept."""
        projection, inverse_transform = cls._switches(projection, inverse_transform)
        keys = ["noise_std", "noise_threshold_conversion", "cluster_catalogs"]
        keys += ["detected_intervals", "picked_features"] * projection
        keys += ["signal_denoised"] * inverse_transform
        return keys

    def parse_info_dict(self, full_info):

        """`full_info` as `{key: keep}`: True or False for every key, 'plot' for the plotting keys, 'cluster' for the
        cluster maps, or a list of keys."""
        if isinstance(full_info, str):
            if full_info in ['plot', 'plotting', 'plt', 'qc', 'main']:  # only those needed for plotting step-by-step
                full_info = self.get_qc_keys(self.projection, self.inverse_transform)
            elif full_info in ['cluster', 'cluster_catalog', 'cc', 'features']:
                full_info = self.get_cluster_catalog_keys()
            else:
                raise KeyError(f"Unknown {full_info = } code")
        elif isinstance(full_info, bool):
            full_info = self.get_all_keys() * full_info
        elif isinstance(full_info, list):
            pass
        else:
            raise ValueError(f"Invalid {type(full_info) = }")

        # the deliverables are always kept; the feature distributions of the catalog are read from the
        # container by the catalog stage and dropped afterwards unless requested
        full_info = list(full_info) + self.get_default_keys(self.projection, self.inverse_transform)

        # Parse
        full_info = cast_to_bool_dict(full_info, self.get_all_keys())

        return full_info

    # ------------------------------------------------------------------ memory model
    # Every entry of `_memory_sizes` is the byte size of an array the pipeline holds or allocates
    # transiently, computed from shapes; transient entries end with `_work`. `memory_info` walks the
    # stages of the pipeline (`_memory_stages`, mirroring the `del_vals_by_keys` calls of `_run` through
    # `_deleted_after`) to find the largest set of arrays alive at once. The sizes were validated
    # against the peak resident set of the process (sampled every 2 ms) on the sample
    # data and on benchmarks/synthetic_stream.py (10 x 900000 float32, 342 MB of coefficients), and
    # the CWT transients on the sample's first channel (3 x 41 x 70000, up 131072: forward peak 333 MB
    # for 66 MB of coefficients, 137 MB per single-trace inverse block); the measurements are quoted
    # next to the entries they justify and tests/test_memory.py keeps the estimate within 0.8x to
    # 1.25x of the measured peak.

    # Share of a cluster-ID map gathered by the catalog kernels (energy and components per clustered
    # pixel, cats/stages/attributes.py:ClusterGroups.gather). Trimmed masks of the sample data are 22 %
    # dense; a denser mask means the noise model has failed.
    CATALOG_DENSITY_BOUND: ClassVar[float] = 0.25

    # Share of the budget the chunk planner may fill. Measured: nine chunks of the
    # synthetic denoiser peaked 21 % above a forced limit that the per-chunk estimate met exactly,
    # because the arrays freed after each chunk are not returned to the OS at once (allocator
    # fragmentation); the reserve covers that, the model itself is within 10 % (tests/test_memory.py).
    CHUNK_BUDGET_SHARE: ClassVar[float] = 0.8

    def _aggregation_factor(self, shape):
        """Number of traces merged into one cluster-ID map by `aggr_clustering_axis` (1 without aggregation and
        for a batch without traces)."""
        axes = self.aggr_clustering_axis
        if axes is None:
            return 1
        axes = axes if isinstance(axes, (tuple, list)) else (axes,)
        return max(int(np.prod([shape[a] for a in axes])), 1)

    def _memory_sizes(self, x):
        """Bytes of every array of the pipeline for input `x`, held or transient (see the class note)."""
        n_samples = x.shape[-1]
        grid = self._run_grid(n_samples)  # the rows the record's transform computes (its band for a CWT)
        op = grid.operator
        trace_shape = x.shape[:-1]
        n_traces = int(np.prod(trace_shape)) if trace_shape else 1
        n_time = len(op.forward_time_axis(n_samples))
        n_freq = len(grid.frequencies)
        n_frames = len(get_interval_division(N=n_time, L=self.stationary_frame_len))
        n_groups = len(grid.groups)
        aggr = self._aggregation_factor(x.shape)
        tf = op.itemsize  # the transforms compute in the operator's precision, whatever `x` is
        components = 2 if op.trimming_dim == 2 else 1  # complex coefficients (STFT, CWT) or real ones (MODWT)
        tf_count = float(n_traces) * n_freq * n_time  # float: no integer overflow on long records
        map_count = tf_count / aggr  # elements of the cluster-ID maps of an aggregated clustering
        coefficient_bytes = components * tf * n_freq * n_time  # per trace
        inverse_work = op.inverse_work_bytes(n_freq, n_time, n_samples)
        inverse_block = inverse_block_traces(coefficient_bytes, inverse_work, n_traces)
        name = op.name.lower()
        sizes = {
            "signal": float(x.nbytes),
            "frequencies": 8.0 * n_freq,
            "scales": 0.0 if op.fixed_grid else 8.0 * n_freq,
            "time_frames": 16.0 * n_frames,  # int64 (n_frames, 2)
            "coefficients": components * tf * tf_count,
            # the transform's transient: the STFT's windowed frames alive with the coefficients, the CWT's
            # padded chunk buffers (the operators' forward_work_bytes)
            f"{name}_work": float(op.forward_work_bytes(n_traces, n_freq, n_time)),
            "spectrogram": tf * tf_count,
            "spectrogram_SNR": tf * tf_count,
            "spectrogram_trim_mask": tf_count,  # bool
            "noise_std": tf * n_traces * n_groups * n_frames,
            "noise_threshold_conversion": 8.0 * n_groups,
            "spectrogram_trim_mask_aggr": map_count,  # bool
            "spectrogram_cluster_ID": 4 * map_count,  # int32
            # the runs of the mask along time, 28 bytes each (`_label_clusters`, cats/stages/clustering.py): at most
            # 0.9 % of the pixels start one on the sample data, with or without noise added; 2 % assumed
            "clustering_work": 28 * 0.02 * map_count,
            # phase separation writes a new map; without it the event-ID map aliases the cluster-ID map
            "spectrogram_event_ID": 4 * map_count if self.phase_separation is not None else 0.0,
            "catalog_work": 8 * (1 + aggr) * map_count * self.CATALOG_DENSITY_BOUND,
            "signal_denoised": float(op.inverse_itemsize) * x.size,
            # masked block plus the inverse's buffers (cats/stages/masking.py, the operators' inverse_work_bytes)
            f"i{name}_work": float(inverse_block) * (coefficient_bytes + inverse_work),
        }
        if self.projection:
            n, mod = divmod(n_time, self.min_duration_len + self.min_separation_len)
            num_intervals = n + mod // self.min_duration_len  # upper bound: the shortest duration and separation
            sizes.update({
                "likelihood": tf * n_traces * n_time,
                "detection": 1.0 * n_traces * n_time,  # bool
                "detected_intervals": 16.0 * n_traces * num_intervals,  # float64 (start, end) per interval, upper bound
                "picked_features": 24.0 * n_traces * num_intervals,  # float64 (time, SNR, frequency) per interval
                # `SNR * T * (CID > 0)` of `apply_Projection`: two full-size float temporaries
                "projection_work": 2 * sizes["spectrogram"],
            })
        return sizes

    def _memory_stages(self, full_info):
        """Stages of `_run` as `(name, produced, work, deleted)`, the deletions from `_deleted_after`."""
        name = self.operator.name
        deleted = {stage: self._deleted_after(stage, full_info)
                   for stage in ("transform", "bedate", "catalog", "projection", "inverse")}
        stages = [
            # the forward transform frees its transient before the magnitude is taken (apply_Transform)
            (name, ["coefficients"], f"{name.lower()}_work", []),
            (f"{name} magnitude", ["spectrogram"], None, deleted["transform"]),
            ("B-E-DATE trimming", ["spectrogram_SNR", "spectrogram_trim_mask", "noise_std", "noise_threshold_conversion",
                                   "spectrogram_trim_mask_aggr"], None, deleted["bedate"]),
            ("Clustering", ["spectrogram_cluster_ID"], "clustering_work", []),
        ]
        if self.phase_separation is not None:
            stages.append(("Phase separation", ["spectrogram_event_ID"], None, []))
        stages.append(("Cluster catalog", ["cluster_catalogs"], "catalog_work", deleted["catalog"]))
        if self.projection:
            likelihood = bool(full_info.get("likelihood", False))
            stages.append(("Projecting intervals",
                           ["likelihood"] * likelihood + ["detected_intervals", "picked_features"],
                           "projection_work" if likelihood else None, deleted["projection"]))
        if self.inverse_transform:
            stages.append((f"Inverse {name}", ["signal_denoised"], f"i{name.lower()}_work", deleted["inverse"]))
        return stages

    @staticmethod
    def memory_info(sizes, stages, full_info, base_keys=("signal", "frequencies", "scales", "time_frames")):
        """Memory requirements from the byte `sizes` and the pipeline `stages`.

        `stages` is a list of `(name, produced, work, deleted)`: arrays produced by the stage, the
        name of its transient entry (or None) and the arrays `del_vals_by_keys` removes after it
        unless `full_info` keeps them. `base_keys` are alive for the whole call (the input signal
        belongs to the caller). Returns a dict with:
            available_for_cats: budget now (`get_max_memory_available_for_cats`);
            stage_peaks: bytes alive at each stage (arrays plus the stage's transient);
            min_required: the largest stage peak, what one call needs;
            kept: bytes of the arrays the result holds, beyond the base;
            required_by_info: base plus kept, the size of the returned result;
            max_required: every array ever produced, for reference;
            fixed, variable: parts of `min_required` that chunking does not and does shrink
                (`memory_chunks`); `fixed` counts the kept arrays twice because
                `CATSResult.append` concatenates them into new arrays while the chunk results exist;
            detailed_memory_usage: `sizes`.
        """
        alive = set(base_keys)
        produced_all = set(base_keys)
        peaks = {}
        for name, produced, work, deleted in stages:
            alive.update(produced)
            produced_all.update(produced)
            peaks[name] = sum(sizes.get(key, 0.0) for key in alive) + (sizes.get(work, 0.0) if work else 0.0)
            for key in deleted:
                if key not in base_keys and not full_info.get(key, False):
                    alive.discard(key)
        base = sum(sizes.get(key, 0.0) for key in base_keys)
        kept = sum(sizes.get(key, 0.0) for key in alive if key not in base_keys)
        min_required = max(peaks.values()) if peaks else base
        return {'available_for_cats': get_max_memory_available_for_cats(),
                'stage_peaks': peaks,
                'min_required': min_required,
                'kept': kept,
                'required_by_info': base + kept,
                'max_required': sum(sizes.get(key, 0.0) for key in produced_all),
                'fixed': base + 2 * kept,
                'variable': min_required - base,
                'detailed_memory_usage': sizes}

    @staticmethod
    def memory_info_from_groups(memory_usage_bytes, used_together, base_info, full_info):
        """`memory_info` for the simpler models of the baselines that describe their memory as groups of
        arrays alive together (`used_together`) instead of stages: every group is a stage that produces its
        arrays and deletes nothing, so `kept` is everything produced."""
        if isinstance(full_info, dict):
            kept = full_info
        elif isinstance(full_info, (list, tuple)):
            kept = {key: True for key in full_info}
        else:
            kept = {key: bool(full_info) for key in memory_usage_bytes}
        stages = [(f"group {i}", list(group), None, []) for i, group in enumerate(used_together)]
        return CATS.memory_info(memory_usage_bytes, stages, kept, base_keys=tuple(base_info))

    @staticmethod
    def memory_chunks(memory_info, to_file, n_samples=None, min_chunk_samples=1, context_samples=0, max_chunks=None):
        """Number of chunks along time so that one chunk fits the budget.

        Per chunk the pipeline needs `fixed + variable / n`: `variable` shrinks with the chunk,
        `fixed` (the input signal, the kept results of all chunks and their concatenation copy)
        does not. With `to_file` every chunk is saved and freed, so only the base is fixed. With
        `context_samples` on each side of a chunk the chunk's share grows by the
        context, so the count is the smallest that fits the padded chunk, at most `max_chunks`: the number above
        which the chunks take no less memory. Raises `MemoryError` when the
        fixed part alone (or with the context) exceeds the budget or when the chunks would be shorter
        than `min_chunk_samples`. `CHUNK_BUDGET_SHARE` of the budget is planned for.
        """
        budget = CATS.CHUNK_BUDGET_SHARE * memory_info['available_for_cats']
        base = memory_info['required_by_info'] - memory_info['kept']
        fixed = base if to_file else memory_info['fixed']
        variable = memory_info['variable']
        gb = 1024.0 ** 3
        if fixed >= budget:
            what = "The input signal" if to_file else "The input signal and the result (with its concatenation copy)"
            raise MemoryError(f"{what} need {fixed / gb:.2f} GB but {budget / gb:.2f} GB are available to CATS. "
                              "Keep less in `full_info`, use the `*_to_file` method, or free memory "
                              "(`cats.set_max_memory_for_cats` raises the cap if it is set).")
        room = budget - fixed
        n_chunks = max(1, int(np.ceil(variable / room)))
        # a single chunk carries no context: the context's share of the variable part counts only when the record
        # must be cut (otherwise a record that fits in one chunk would raise when the
        # transform's context exceeds the record, the CWT preset on a short record)
        if n_chunks > 1 and context_samples and n_samples:
            room -= 2.0 * context_samples * variable / n_samples
            if room <= 0:
                raise MemoryError(f"the context of {int(context_samples)} samples on each side of a chunk needs "
                                  f"{2 * context_samples * variable / n_samples / gb:.2f} GB of the "
                                  f"{(budget - fixed) / gb:.2f} GB left for a chunk (`chunk_context_sec`, "
                                  "`stationary_frame_sec`). Keep less in `full_info`, or free memory.")
            n_chunks = min(int(np.ceil(variable / room)), max_chunks or n_samples)
        if n_samples is not None:
            n_max = max(1, int(n_samples // max(int(min_chunk_samples), 1)))
            if n_chunks > n_max:
                raise MemoryError(f"{n_chunks} chunks are needed ({(fixed + variable) / gb:.2f} GB against "
                                  f"{budget / gb:.2f} GB available) but the record allows {n_max} chunks of at "
                                  f"least {min_chunk_samples} samples. Free memory, keep less in `full_info` "
                                  "or use the `*_to_file` method.")
        return n_chunks

    @staticmethod
    def memory_record(memory_info, n_chunks, plan=None):
        """What a result records about its run: the budget, the chunk count, the estimate behind them and, with
        the chunk plan, how the record was cut (`chunk_context`: the mode, the context in samples, the cores)."""
        chunk_context = None
        if plan:
            chunk_context = {'mode': plan[0].mode, 'context_samples': int(plan[0].context_samples),
                             'span': (int(plan[0].core[0]), int(plan[-1].core[1])),
                             'cores': [tuple(int(v) for v in chunk.core) for chunk in plan],
                             'pieces': [[tuple(int(v) for v in piece) for piece in chunk.pieces] for chunk in plan]}
        return {'budget_bytes': memory_info['available_for_cats'],
                'n_chunks': int(n_chunks),
                'chunk_context': chunk_context,
                'min_required': memory_info['min_required'],
                'required_by_info': memory_info['required_by_info'],
                'fixed': memory_info['fixed'],
                'variable': memory_info['variable'],
                'per_chunk_estimate': memory_info['fixed'] + memory_info['variable'] / max(int(n_chunks), 1),
                'stage_peaks': dict(memory_info['stage_peaks'])}

    def memory_usage_estimate(self, x, /, full_info=False):
        """Memory requirements of `run` for `x` (see `memory_info`)."""
        full_info = self.parse_info_dict(full_info)
        return self.memory_info(self._memory_sizes(x), self._memory_stages(full_info), full_info)

    @property
    def _min_chunk_samples(self):
        """Shortest chunk the pipeline accepts: what the transform needs (two STFT windows), otherwise two
        minimum cluster durations (B-E-DATE adapts its stationary frame to a shorter record)."""
        return int(self.operator.min_chunk_samples or max(2 * self.cluster_size_t_len, 2))

    def split_data_by_memory(self, x, /, full_info, to_file):
        """Number of chunks along time for processing `x` within the budget (`memory_chunks` of the estimate)."""
        memory_info = self.memory_usage_estimate(x, full_info=full_info)
        grid = self._run_grid(x.shape[-1])
        self._chunk_context_fallback = None
        context, _, whole = self.chunk_context(grid)
        try:
            # a chunk reads whole stationary frames: with a core shorter than one it takes the same memory
            frame_samples = int(self.resolved.stationary_frame_len) * self._samples_per_frame(grid)
            max_chunks = int(np.ceil(x.shape[-1] / frame_samples)) if whole else None
            return self.memory_chunks(memory_info, to_file, x.shape[-1], self._min_chunk_samples, context, max_chunks)
        except MemoryError as error:
            if not whole:
                raise
            # the stationary frames do not fit the budget: the transform's transient as context, the chunks' own
            # noise frames (the results are then not the whole run's near the cuts, as with a duration)
            self._chunk_context_fallback = int(grid.context_samples)
            warnings.warn(f"the stationary frames of `chunk_context_sec='frames'` do not fit the memory budget "
                          f"({error}); the chunks take the transform's transient of {grid.context_samples} samples "
                          "as context and estimate their own noise frames", stacklevel=2)
            context, _, _ = self.chunk_context(grid)
            return self.memory_chunks(memory_info, to_file, x.shape[-1], self._min_chunk_samples, context)

    # ------------------------------------------------------------------ input
    def convert_input_data(self, x):
        """`x` as an array with the traces' stats: an obspy stream converted (its sampling interval checked against
        `dt_sec`), an array as it is."""
        if is_stream(x):
            x_dict = convert_stream_to_dict(x)
            data, stats = x_dict['data'], x_dict['stats']
            dt_sec_data = stats.flat[0].delta
            if self.dt_sec != dt_sec_data:  # update sampling rate if different from data
                updates = {"dt_sec": dt_sec_data}
                if self.transform == "stft":
                    updates["stft_nfft"] = -1  # the window length in samples changes with dt: nfft follows it
                self.reset_params(**updates)
        else:
            data, stats = x, None
        return data, stats

    def __mul__(self, x):
        return self.apply(x, verbose=False, full_info=False)

    def __pow__(self, x):
        return self.apply(x, verbose=True, full_info='qc')

    def __matmul__(self, x):
        return self.apply(x, verbose=True, full_info=True)


CATSBase = CATS  # the name of the base class before the single pipeline
