"""The result of the CATS pipeline (`CATSResult`): the arrays a run kept, its deliverables, the grid and the
parameters resolved for it, with the concatenation of chunk results and the versioned save and load. The
presets' results (`CATSDetectionResult`, `CATSDenoisingResult`, `CATSDenoisingCWTResult`) add their panels."""

from typing import Any, Callable, List

import numpy as np
import pandas as pd
from pydantic import BaseModel

from cats.common.arrays import format_interval_by_limits, give_index_slice_by_limits
from cats.io.formats import save_result, load_result
from cats.stages.clustering import (ClusterCatalogs, concatenate_cluster_catalogs,
                                    update_cluster_ID_by_catalog, catalog_query_mask)
from cats.result_plotting import ResultPlotting


class MissingIntermediateError(AttributeError):
    """A result field the run did not keep: the message says why it is empty and how to request it."""


# intermediate arrays of the pipelines: dropped after the stage that needs them unless `full_info` keeps
# them (lean results); reading an empty one raises MissingIntermediateError
INTERMEDIATE_KEYS = frozenset(["signal", "coefficients", "spectrogram", "spectrogram_SNR", "spectrogram_trim_mask",
                               "spectrogram_trim_mask_aggr", "spectrogram_event_ID", "spectrogram_cluster_ID",
                               "noise_std", "noise_threshold_conversion", "likelihood", "detection"])
DELIVERABLE_KEYS = ("cluster_catalogs", "detected_intervals", "picked_features", "signal_denoised")


class CATSResult(ResultPlotting, BaseModel):
    """The result of a `CATS` run: the arrays kept by `full_info`, the deliverables (the cluster catalog; the
    detected intervals and picks of a projection; the denoised signal of an inverse transform), the grid, the
    parameters resolved for the run and its history. Chunk results are concatenated along time (`append`)."""
    signal: Any = None
    signal_denoised: Any = None
    likelihood: Any = None
    detection: Any = None
    coefficients: Any = None
    spectrogram: Any = None
    noise_threshold_conversion: Any = None
    noise_std: Any = None
    spectrogram_SNR: Any = None
    spectrogram_trim_mask: Any = None
    spectrogram_trim_mask_aggr: Any = None
    spectrogram_event_ID: Any = None
    spectrogram_cluster_ID: Any = None
    cluster_catalogs: Any = None
    detected_intervals: Any = None
    picked_features: Any = None
    dt_sec: float = None
    tf_dt_sec: float = None
    tf_t0_sec: float = 0.0
    time_npts: int = None
    tf_time_npts: int = None
    frequencies: Any = None
    time_frames: Any = None
    frequency_groups_indexes: Any = None
    scales: Any = None                  # the CWT's scale grid of the run
    scales_groups_indexes: Any = None   # and its B-E-DATE groups
    minSNR: float = None
    history: Any = None
    main_params: dict = None
    stats: Any = None
    picks_stream: Any = None
    picks: Any = None
    memory_info: Any = None  # budget, chunk count and estimate of the run (CATSBase.memory_record)

    def _missing(self, name):
        held = ", ".join(self.available()) or "nothing"
        return MissingIntermediateError(
            f"`{name}` is empty: intermediate arrays are dropped after the stage that needs them, to keep "
            f"results small. Request it when running, e.g. `model.detect(x, full_info=['{name}'])` or "
            f"`model.denoise(x, full_info=['{name}'])`; `full_info='plot'` keeps the plotting set, "
            f"`full_info=True` everything. Available in this result: {held}.")

    def __getattribute__(self, name):
        """An empty intermediate raises `MissingIntermediateError` (an `AttributeError`, so
        `getattr(result, name, None)` and `hasattr` keep working) instead of returning None silently."""
        value = super().__getattribute__(name)
        if value is None and name in INTERMEDIATE_KEYS:
            raise self._missing(name)
        return value

    def __getattr__(self, name):
        # Python calls this fallback after `__getattribute__` raised; keep the explanatory error instead of
        # pydantic's generic "has no attribute"
        if name in INTERMEDIATE_KEYS and object.__getattribute__(self, "__dict__").get(name) is None:
            raise self._missing(name)
        return super().__getattr__(name)

    def available(self):
        """Names of the arrays this result holds (intermediates kept by `full_info` and deliverables)."""
        held = object.__getattribute__(self, "__dict__")
        return [key for key in list(INTERMEDIATE_KEYS) + list(DELIVERABLE_KEYS)
                if held.get(key) is not None]

    def is_available(self, name):
        """Whether the array `name` is held by this result (the check to use instead of `is None`)."""
        return object.__getattribute__(self, "__dict__").get(name) is not None

    @staticmethod
    def base_time_func(npts, dt_sec, t0, time_interval_sec):
        if time_interval_sec is None:
            return t0 + np.arange(npts) * dt_sec
        else:
            time_interval_sec = format_interval_by_limits(time_interval_sec, (0, (npts - 1) * dt_sec))
            time_slice = give_index_slice_by_limits(time_interval_sec, dt_sec)
            return t0 + np.arange(time_slice.start, time_slice.stop) * dt_sec

    def time(self, time_interval_sec=None):
        return CATSResult.base_time_func(self.time_npts, self.dt_sec, 0, time_interval_sec)

    def tf_time(self, time_interval_sec=None):
        return CATSResult.base_time_func(self.tf_time_npts, self.tf_dt_sec, 0, time_interval_sec)

    @classmethod
    def get_qc_keys(cls):
        from cats.pipeline import CATS  # the pipeline imports this module
        return CATS.get_qc_keys()

    def check_qc_attributes(self):
        qc_keys = self.get_qc_keys()
        missed_keys = list(filter(lambda key: getattr(self, key, None) is None, qc_keys))
        if missed_keys:
            raise AttributeError(f"Result does not have enough saved attributes to plot. "
                                 f"Required:\n{qc_keys},\nmissing:\n{missed_keys}")

    def get_cluster_catalogs(self,
                             values_keys: List[str] = None,
                             feature_funcs: List[Callable] = None,
                             trace_dim_names: List[str] = None):
        """
            Calculates statistics/features of cluster in each trace

            Arguments:
                values_keys : list[str] : names of attributes / values in T-F domain to calculate features on
                                    (e.g. 'spectrogram', 'spectrogram_trim_mask_aggr')
                feature_funcs : list[callable] : Funcs of signature
                         `func(freq, time, values_dict, inds) -> dict[str, float]`,
                         where `freq`, `time`, `values` are 1D arrays, `inds = [freq_inds, time_inds]`.
                         Must return dict with the calculated features.
                trace_dim_names : list[str] : names of trace dimensions for DataFrame MultiIndex
        """
        if not (self.spectrogram_cluster_ID is not None):
            raise ValueError("CATS result must contain `spectrogram_cluster_ID` " "(use `full_info`)")

        if (values_keys is None) or (len(values_keys) == 0):
            values_keys = ['spectrogram', 'spectrogram_SNR']

        values_dict = {name: val for name in values_keys if (val := getattr(self, name)) is not None}

        catalog = ClusterCatalogs(values_dict=values_dict,
                                  CID=self.spectrogram_cluster_ID,
                                  freq=self.frequencies,
                                  time=self.tf_time(),
                                  feature_funcs=feature_funcs,
                                  aggr_clustering_axis=self.main_params['aggr_clustering_axis'],
                                  frequency_unit='Hz',
                                  time_unit='sec',
                                  trace_dim_names=trace_dim_names)

        if isinstance(self.cluster_catalogs, pd.DataFrame):
            merge_cols = self.cluster_catalogs.index.names + ['Cluster_ID']
            self.cluster_catalogs = pd.merge(self.cluster_catalogs, catalog, how='outer',
                                             on=merge_cols, suffixes=("_old", "_new"))
        else:
            self.cluster_catalogs = catalog

    @staticmethod
    def filter_cluster_catalogs(catalog, cluster_catalogs_filter, cluster_ID=None):
        """Rows of `catalog` kept by the filter: a query string over the columns (`catalog_query_mask`: checked
        against the filter grammar, then `catalog.eval`, e.g. `'SNR_mean > 4 and Frequency_peak_Hz < 8'`) or a
        function of the DataFrame returning a boolean mask; `cluster_ID` maps are updated to the kept clusters
        when given."""
        if (cluster_catalogs_filter is not None) and (len(catalog) > 0):
            if isinstance(cluster_catalogs_filter, str):
                keep_rows = catalog_query_mask(catalog, cluster_catalogs_filter)
            else:
                keep_rows = cluster_catalogs_filter(catalog)
            if cluster_ID is not None:
                update_cluster_ID_by_catalog(cluster_ID, catalog, keep_rows)
            catalog = catalog[keep_rows].copy()  # copy to ensure that next operations are safe and no warnings arise

        return catalog

    def filter_and_update_result(self, cluster_catalogs_filter):
        self.cluster_catalogs = self.filter_cluster_catalogs(self.cluster_catalogs,
                                                             cluster_catalogs_filter,
                                                             self.spectrogram_cluster_ID)

        # this can be followed by inverse transform or by extraction of the detection intervals

    @property
    def _concat_attr_list(self):
        # every array joined along time when chunk results are appended; a name must be listed once
        # (a second listing would join the array twice), an empty field is skipped by `_concat`
        return ["signal",
                "coefficients",
                "spectrogram",
                "noise_std",
                "spectrogram_SNR",
                "spectrogram_trim_mask",
                "spectrogram_trim_mask_aggr",
                "spectrogram_event_ID",
                "spectrogram_cluster_ID",
                "signal_denoised",
                "likelihood",
                "detection",
                "detected_intervals",
                "picked_features",
                "time_frames"]

    @property
    def _update_funcs_before_concat(self):
        return [self._update_cluster_id, self._update_time_frames, self._update_intervals_and_features]

    def _update_intervals_and_features(self, other):
        """The appended chunk's intervals and onsets shifted by the time already held."""
        t0 = self.get_t0_for_append()
        for attr in ("detected_intervals", "picked_features"):
            self_attr = getattr(self, attr, None)
            other_attr = getattr(other, attr, None)
            if (self_attr is not None) and (other_attr is not None):
                if attr == 'detected_intervals':
                    other_attr += t0
                else:
                    for ind in np.ndindex(other_attr.shape):
                        other_attr[ind][..., 0] += t0  # onset time increment

    def _update_cluster_id(self, other):
        attrs = ["spectrogram_event_ID", "spectrogram_cluster_ID"]
        offset_arrays = []  # without phase separation both attributes alias one array: offset it once
        for attr in attrs:
            self_attr = getattr(self, attr, None)
            other_attr = getattr(other, attr, None)
            if (self_attr is not None) and (other_attr is not None):
                if any(other_attr is done for done in offset_arrays):
                    continue
                shape = other_attr.shape[:-2]
                for ind in np.ndindex(shape):
                    other_attr[ind][other_attr[ind] > 0] += self_attr[ind].max()
                offset_arrays.append(other_attr)
                setattr(other, attr, other_attr)  # other's IDs will be updated

    def _update_time_frames(self, other):
        attr = "time_frames"
        self_attr = getattr(self, attr, None)
        other_attr = getattr(other, attr, None)
        if (self_attr is not None) and (other_attr is not None):
            setattr(other, attr, other_attr + self.get_t0_for_append())

    def get_t0_for_append(self):
        """Time origin of an appended chunk: the number of samples already held, in seconds."""
        return self.time_npts * self.dt_sec

    def append(self, other):

        # update items before concatenation
        for update_func in self._update_funcs_before_concat:
            update_func(other=other)

        # concatenation
        for name in self._concat_attr_list:
            # arrays join along time (last axis); `time_frames` is a table of [start, end] rows
            self._concat(other=other, attr=name, axis=0 if name == "time_frames" else -1)

        t0 = self.get_t0_for_append()  # must be before updating `time_npts`
        id_cols = ['Cluster_ID', 'Event_ID', 'Interval_ID']
        cols = self.cluster_catalogs.columns
        id_cols = list(filter(lambda x: x in cols, id_cols))  # remove not existing cols
        self.cluster_catalogs = concatenate_cluster_catalogs(self.cluster_catalogs, other.cluster_catalogs, id_cols, t0)

        self.time_npts += other.time_npts
        self.tf_time_npts += other.tf_time_npts

        self.history.merge(other.history)

        if not (self.minSNR == other.minSNR):
            raise ValueError(f"cannot concatenate results with different minSNR: {self.minSNR} and {other.minSNR}")
        if not (self.dt_sec == other.dt_sec):
            raise ValueError(f"cannot concatenate results with different dt_sec: {self.dt_sec} and {other.dt_sec}")
        if not (self.tf_dt_sec == other.tf_dt_sec):
            raise ValueError(f"cannot concatenate results with different tf_dt_sec: {self.tf_dt_sec} and {other.tf_dt_sec}")
        if not (np.all(self.frequencies == other.frequencies)):
            raise ValueError(f"cannot concatenate results with different frequencies: {self.frequencies} and {other.frequencies}")
        if not (np.all(self.noise_threshold_conversion == other.noise_threshold_conversion)):
            raise ValueError(f"cannot concatenate results with different noise_threshold_conversion: {self.noise_threshold_conversion} and {other.noise_threshold_conversion}")

    def _concat(self, other, attr, axis):
        self_attr = getattr(self, attr, None)
        other_attr = getattr(other, attr, None)
        if (self_attr is not None) and (other_attr is not None):

            if (other_attr.dtype.name == 'object') and (self_attr.dtype.name == 'object'):
                axis_obj = axis - 1  # NOTE: assume that the last axis is for: [invt1, intv2] or [onset, likelihood]
                concatenated = np.empty_like(other_attr, dtype=object)
                for ind, i_other in np.ndenumerate(other_attr):
                    concatenated[ind] = np.concatenate((self_attr[ind], i_other), axis=axis_obj)
            else:
                concatenated = np.concatenate((self_attr, other_attr), axis=axis)

            del self_attr, other_attr
            setattr(self, attr, concatenated)
        else:
            pass

    @staticmethod
    def concatenate(*objects):
        obj0 = objects[0]
        for obj in objects[1:]:
            obj0.append(obj)
            del obj
        return obj0

    def save(self, filepath, compress=False, stats=None):
        """
            Saves the result as one `.npz` file with a format version (`io.formats`): the arrays as entries,
            the parameters, history, memory record, traces' stats and the catalog in the `meta` JSON entry.
            `filepath` gets `.npz` when it has no extension; a `.pickle` name pickles the instance instead (that
            file loads only with `load(path, allow_pickle=True)`).
            `compress` writes a compressed archive. `stats` sets or updates the traces' stats first.
        """
        if stats is not None:
            if self.stats is None:
                self.stats = stats
            elif isinstance(self.stats, dict):
                self.stats.update(stats)
            else:  # an obspy-read record: an object array of `Stats`, one per trace, each updated
                own = np.asarray(self.stats, dtype=object)
                given = None if isinstance(stats, dict) else np.broadcast_to(np.asarray(stats, dtype=object), own.shape)
                for k, trace_stats in np.ndenumerate(own):
                    trace_stats.update(stats if given is None else given[k])
        return save_result(self, filepath, compress)

    @classmethod
    def load(cls, filepath, allow_pickle=False):
        """
            Loads a result from a `.npz` file (`io.formats`); `filepath` may be the stem (`.npz` is tried). A
            legacy pickle loads only with `allow_pickle=True` (a deprecation warning): unpickling runs any code
            the file carries, so only a file you wrote yourself is safe to load.
        """
        return load_result(cls, filepath, allow_pickle=allow_pickle)
