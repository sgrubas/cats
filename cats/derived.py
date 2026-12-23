"""The derived quantities of the CATS pipeline: what `CATS._set_params` computes from the parameters through the
time-frequency operator, read through the model's attributes (`model.stft_hop_len`, `model.CWT`) and
`model.resolved`, never assigned. `Derived` holds what every transform shares; `STFTDerived` and `CWTDerived`
add what one transform has (the STFT window, hop and fixed band; the CWT scale band as given).

What depends on the record is not derived from the parameters: `RunGrid` is what `CATS.resolve_run_grid`
resolves once per record (the rows of the grid, the band kept on them, the operator restricted to them, the
B-E-DATE groups), read afterwards from the result (`frequencies`, `scales`, `scales_groups_indexes`,
`frequency_groups_indexes`), never from the model."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RunGrid:
    """The grid of one record (`CATS.resolve_run_grid`): the operator that transforms it (`restricted` to the
    kept rows for a CWT with `define_scales_by_bandpass`, else the model's own), the rows it computes
    (`scales`, None for the STFT; `frequencies` in Hz), the slice of rows the band keeps (`kept`, every row when
    the operator was restricted), the B-E-DATE row groups, the band as resolved on this grid, and the record
    length it was resolved for."""
    operator: Any
    scales: Any
    frequencies: Any
    kept: slice
    groups: Any
    band_Hz: tuple
    band_scales: Any
    n_samples: int
    context_samples: int = 0          # the transform's transient on this grid (`context_samples`), samples


@dataclass
class Chunk:
    """One chunk of a record (`CATS.chunk_plan`): the sample spans of the record concatenated into
    the padded chunk the stages run on (`pieces`: one span, or the record's other end first or last for a circular
    transform), the core sample span the result keeps and its offset inside the padded chunk, the core's frames
    inside the padded chunk, the padded chunk's B-E-DATE frame table (rows `[start, end]` in frames, relative to
    the padded chunk; None: divided by the chunk itself), whether the core touches the record's start and end
    (there B-E-DATE ignores `time_edge` frames as in the whole run), the mode of `chunk_context_sec` and the
    context in samples."""
    pieces: list
    core: tuple
    core_offset: int
    core_frames: tuple
    frames: Any
    record_start: bool
    record_end: bool
    mode: str
    context_samples: int

    @property
    def n_padded(self):
        return sum(s1 - s0 for s0, s1 in self.pieces)


@dataclass
class Derived:
    """Shared by the transforms (units in `UNITS`): the operator and the time-frequency grid, the B-E-DATE
    frame and groups, the cluster sizes in frames and rows (bins or scales), the projection lengths, the
    catalog settings."""
    operator: Any = None                  # the `TimeFrequencyOperator` (also `STFT` or `CWT`, see the subclasses)
    tf_dt_sec: float = 0.0                # time step of the frames
    time_edge: int = 0                    # frames at each end B-E-DATE ignores
    stationary_frame_sec: float = 0.0
    stationary_frame_len: int = 0
    cluster_size_t_len: int = 0
    cluster_size_f_len: int = 0           # rows, when the cluster size is not in octaves
    cluster_size_trace_len: int = 0
    cluster_size_f_octaves: float = -1.0  # -1: the size in rows applies
    cluster_distance_f_octaves: float = -1.0
    cluster_distance_t_sec: float = 0.0
    cluster_distance_t_len: int = 0
    cluster_distance_f_len: int = 0
    cluster_distance_trace_len: int = 0
    min_duration_len: int = 0
    min_separation_len: int = 0
    min_duration_sec: float = 0.0
    min_separation_sec: float = 0.0
    cluster_catalogs_funcs: Any = None
    cluster_feature_distributions: Any = None
    cluster_catalogs_opts: Any = field(default_factory=dict)
    bedate_freq_grouping_octaves: float = 0.0
    freq_group_step: Any = 1              # rows per B-E-DATE group, or the step in octaves
    is_octaves_step: bool = False

    UNITS = {"tf_dt_sec": "sec", "time_edge": "frames", "stationary_frame_sec": "sec", "stationary_frame_len": "frames",
             "cluster_size_t_len": "frames", "cluster_size_f_len": "rows", "cluster_size_trace_len": "traces",
             "cluster_size_f_octaves": "octaves", "cluster_distance_f_octaves": "octaves",
             "cluster_distance_t_sec": "sec", "cluster_distance_t_len": "frames", "cluster_distance_f_len": "rows",
             "cluster_distance_trace_len": "traces", "min_duration_len": "frames", "min_separation_len": "frames",
             "min_duration_sec": "sec", "min_separation_sec": "sec", "bedate_freq_grouping_octaves": "octaves",
             "freq_group_step": "rows"}
    # the parameters whose resolved value differs from the input (None or a sentinel resolved from the data)
    RESOLVED_PARAMETERS = ("stationary_frame_sec", "cluster_size_f_octaves", "cluster_distance_f_octaves",
                           "cluster_distance_t_sec", "cluster_catalogs_funcs", "cluster_feature_distributions",
                           "cluster_catalogs_opts", "bedate_freq_grouping_octaves")


@dataclass
class STFTDerived(Derived):
    """The STFT pipelines: the window, hop and bins of the operator (`STFT`), the band in Hz and in bins and the
    B-E-DATE groups, fixed because the bins do not depend on the record."""
    STFT: Any = None
    freq_bandpass_slice: Any = None       # bins kept by the band
    frequency_groups_indexes: Any = None  # B-E-DATE groups of the bins
    stft_overlap_len: int = 0
    stft_overlap_sec: float = 0.0
    stft_window: Any = None
    stft_window_len: int = 0
    stft_frequency: Any = None
    stft_df: float = 0.0
    stft_nfft: int = 0
    stft_hop_len: int = 0
    stft_hop_sec: float = 0.0
    freq_bandpass_Hz: Any = None
    freq_bandwidth_Hz: float = 0.0
    cluster_distance_f_Hz: float = 0.0
    bedate_freq_grouping_Hz: float = 0.0

    UNITS = {**Derived.UNITS, "stft_overlap_len": "samples", "stft_overlap_sec": "sec", "stft_window_len": "samples",
             "stft_frequency": "Hz", "stft_df": "Hz", "stft_nfft": "bins", "stft_hop_len": "samples",
             "stft_hop_sec": "sec", "freq_bandpass_Hz": "Hz", "freq_bandwidth_Hz": "Hz", "cluster_size_f_len": "bins",
             "cluster_distance_f_Hz": "Hz", "cluster_distance_f_len": "bins", "bedate_freq_grouping_Hz": "Hz",
             "freq_group_step": "bins"}
    RESOLVED_PARAMETERS = Derived.RESOLVED_PARAMETERS + ("stft_nfft", "freq_bandpass_Hz", "cluster_distance_f_Hz",
                                                         "bedate_freq_grouping_Hz")


@dataclass
class CWTDerived(Derived):
    """The CWT pipeline: the operator (`CWT`), its keyword arguments and the band of scales as given (a None
    end open); the band resolved on a record's grid is on its result (`main_params`, `RunGrid`)."""
    CWT: Any = None
    cwt_kwargs: Any = field(default_factory=dict)
    bandpass_scale_octaves: Any = None

    UNITS = {**Derived.UNITS, "tf_dt_sec": "sec", "time_edge": "samples", "stationary_frame_len": "samples",
             "cluster_size_t_len": "samples", "cluster_size_f_len": "scales", "cluster_distance_t_len": "samples",
             "cluster_distance_f_len": "scales", "min_duration_len": "samples", "min_separation_len": "samples",
             "bandpass_scale_octaves": "octaves", "freq_group_step": "scales"}
    RESOLVED_PARAMETERS = Derived.RESOLVED_PARAMETERS + ("cwt_kwargs", "bandpass_scale_octaves")


@dataclass
class MODWTDerived(Derived):
    """The MODWT pipeline: the operator (`MODWT`), its level count and the band of scales as given."""
    MODWT: Any = None
    modwt_levels: Any = None
    bandpass_scale_octaves: Any = None

    UNITS = {**Derived.UNITS, "tf_dt_sec": "sec", "time_edge": "samples", "stationary_frame_len": "samples",
             "cluster_size_t_len": "samples", "cluster_size_f_len": "levels", "cluster_distance_t_len": "samples",
             "cluster_distance_f_len": "levels", "min_duration_len": "samples", "min_separation_len": "samples",
             "modwt_levels": "levels", "bandpass_scale_octaves": "octaves", "freq_group_step": "levels"}
    RESOLVED_PARAMETERS = Derived.RESOLVED_PARAMETERS + ("bandpass_scale_octaves",)


DERIVED_CLASSES = {"stft": STFTDerived, "cwt": CWTDerived, "modwt": MODWTDerived}
