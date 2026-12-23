"""
    API for Detector based on Cluster Analysis of Trimmed Spectrograms (CATS)
    Main operators:
        CATSDetector : Detector of seismic events based on CATS
        CATSDetectionResult : keeps all the results and can plot sample trace with step-by-step visualization
"""

from typing import Union, Tuple, List, ClassVar

from cats.common.lazy_imports import hv
import numpy as np
from pathlib import Path
from cats.common.lazy_imports import obspy
import datetime

from cats.common.progress import tqdm
from cats.common.parameters import param
from cats.common.files import AHEAD
from cats.common.arrays import make_default_index_if_outrange, give_index_slice_by_limits, intervals_intersection
from cats.plotting.panels import likelihood_panel, signal_curve, LIKELIHOOD_LABEL, TRACE_COLUMNS
from cats.stages.clustering import index_cluster_catalog
from cats.pipeline import CATS
from cats.results import CATSResult


# TODO:
#   - detect to/on files: support `obspy.Stream`

# ------------------ CATS DETECTOR API ------------------ #

class CATSDetector(CATS):
    """
        Detector of events based on Cluster Analysis of Trimmed Spectrograms: `CATS` with `projection=True`
        (the clusters projected onto time give the detected intervals and the picks); `inverse_transform=True`
        adds the denoised signal to the same run.
    """
    file_suffix: ClassVar[str] = "_detection"
    projection: bool = param(True, stage="inverse", level="secondary", unit="bool",
                             doc="the detector always projects the clusters onto time")

    def detect(self, x: Union[np.ndarray, "obspy.Stream"],
               /,
               verbose: bool = False,
               full_info: Union[bool, str, List[str]] = False,
             core=None):
        """
            Performs the detection on the given dataset (`CATS.run`). If the data processing does not fit the
            available memory, the data are split into chunks.

            Arguments:
                x : np.ndarray (..., N) : input data with any number of dimensions, but the last axis `N` must be Time.
                verbose : bool : whether to print status and timing
                full_info : bool / str / List[str] : whether to save workflow stages for further quality control.
                        If `True`, then all stages are saved, if `False` then only the deliverables (the cluster
                        catalog, `detected_intervals` and `picked_features`).
                        If string "plot" or "plt" is given, then only stages needed for plotting are saved.
                        Available workflow stages: see `CATS.run`.
        """
        return self.run(x, verbose=verbose, full_info=full_info, core=core)

    def apply(self, x: Union[np.ndarray, "obspy.Stream"],
              /,
              verbose: bool = False,
              full_info: Union[bool, str, List[str]] = False):
        """ Alias of `.detect`. For compatibility with CATS """
        return self.detect(x, verbose=verbose, full_info=full_info)

    @staticmethod
    def basefunc_detect_to_file(detector, x, /, path_destination, verbose=False, full_info=False, compress=False):
        """`detector.detect` saved to files (`CATS.run_to_file`); the baselines call it with their own detector."""
        CATS.run_to_file(detector, detector.detect, x, path_destination=path_destination, verbose=verbose,
                         full_info=full_info, compress=compress)

    def detect_to_file(self, x, /, path_destination, verbose=False, full_info=False, compress=False):
        """
            Performs the detection the same as `detect` method, but also saves the results into files and
            more flexible with memory issues.

            Arguments:
                x : np.ndarray (..., N) : input data with any number of dimensions, but the last axis `N` must be Time.
                path_destination : str : path with filename to save in.
                verbose : bool : whether to print status and timing
                full_info : bool / str / dict[str, bool] : whether to save workflow stages for further quality control.
                        If `True`, then all stages are saved, if `False` then only the deliverables (the cluster
                        catalog, `detected_intervals` and `picked_features`).
                        If string "plot" or "plt" is given, then only stages needed for plotting are saved.
                        For available workflow stages in `full_info` see function `.detect()`.
                compress : bool : whether to compress the saved data
        """
        self.basefunc_detect_to_file(self, x, path_destination=path_destination, verbose=verbose,
                                     full_info=full_info, compress=compress)

    @staticmethod
    def basefunc_detect_on_files(detector, data_folder, data_format, result_folder, verbose, full_info, compress,
                                 concurrency='auto', workers='auto', ahead=AHEAD):
        return CATS.run_on_files(detector.detect_to_file, "_detection", data_folder, data_format, result_folder,
                                 verbose, full_info, compress, concurrency=concurrency, workers=workers, ahead=ahead)

    def detect_on_files(self, data_folder, data_format, result_folder=None,
                        verbose=False, full_info=False, compress=False,
                        concurrency='auto', workers='auto', ahead=AHEAD):
        """
            Performs the detection the same as `detect_to_file` method, but directly on folder with data.

            `concurrency`: `'auto'` (default) times the first file here and runs the rest the fastest predicted
            way; `'asyncio'` keeps the next files' reads in flight while this process detects; `'processes'`
            runs the files on a spawned worker pool (`workers='auto'` or an integer); `'sequential'` is the
            plain loop. `ahead`: reads in flight of the pipeline. See `common.files`. Returns the regime used.
        """
        return self.basefunc_detect_on_files(self, data_folder=data_folder, data_format=data_format,
                                             result_folder=result_folder, verbose=verbose, full_info=full_info,
                                             compress=compress, concurrency=concurrency, workers=workers,
                                             ahead=ahead)


class CATSDetectionResult(CATSResult):
    """The detector's result: `CATSResult` with the detection panels and the sliced traces of the events."""

    @classmethod
    def get_qc_keys(cls):
        return CATSDetector.get_qc_keys()

    def plot(self,
             ind: Tuple[int] = None,
             time_interval_sec: Tuple[float] = None,
             SNR_spectrograms: bool = False,
             show_cluster_ID: bool = False,
             show_aggregated: bool = False,
             show_denoised: bool = True,
             detrend_type: str = 'constant',
             aggr_func: callable = np.max,
             **kwargs):
        """Panels of `CATSResult.plot` (same arguments, including `frequency_scale`, `freq_range_Hz`,
        `bins_per_octave`, `decimate`, `shared_colorbars`) plus the likelihood with the detected intervals and, with
        `show_denoised`, the denoised trace."""

        fig, opts, inds_slices, time_interval_sec = super().plot(ind=ind,
                                                                 time_interval_sec=time_interval_sec,
                                                                 SNR_spectrograms=SNR_spectrograms,
                                                                 show_cluster_ID=show_cluster_ID,
                                                                 show_aggregated=show_aggregated,
                                                                 detrend_type=detrend_type,
                                                                 aggr_func=aggr_func,
                                                                 frequencies=self.frequencies,
                                                                 **kwargs)

        show_denoised = show_denoised and (self.signal_denoised is not None)
        t_dim, a_dim = fig[0].dimensions()  # get dim params (no matter what fig index)
        L_dim = hv.Dimension('Likelihood')
        t1, t2 = time_interval_sec
        ind, i_time, i_stft = inds_slices

        # the arrivals of the trace's catalog: the first and strong arrivals, else the peaks
        aggr_ind = make_default_index_if_outrange(ind, self.spectrogram_cluster_ID.shape[:-2], default_ind_value=0)
        cluster_catalogs = getattr(self, 'cluster_catalogs', None)
        catalog = index_cluster_catalog(cluster_catalogs, aggr_ind).copy() if (cluster_catalogs is not None) else None
        arrivals = ()
        if catalog is not None:
            vals = catalog.get(['Time_first_arrival_sec', 'Time_strong_arrival_sec'], None)
            vals = catalog.get('Time_peak_sec', None) if vals is None else vals
            if vals is not None:
                A = vals.to_numpy().flatten()
                arrivals = A[(t1 <= A) & (A <= t2)]

        intervals = intervals_intersection(self.detected_intervals[make_default_index_if_outrange(
            ind, self.detected_intervals.shape, default_ind_value=0)], (t1, t2))  # () for a 1-D record's 0-d array
        inds_stft = make_default_index_if_outrange(ind, self.likelihood.shape[:-1], default_ind_value=0) + (i_stft,)
        fig4, lmax = likelihood_panel(self.tf_time(time_interval_sec), self.likelihood[inds_stft], (t_dim, L_dim),
                                      intervals=intervals, arrivals=arrivals, label='4. ' + LIKELIHOOD_LABEL)
        lmax = 1.1 * lmax
        cylim = (-0.02 * lmax, lmax)
        xlabel = '' if show_denoised else None
        overlay_opts = hv.opts.Overlay(ylim=cylim, xlabel=xlabel, show_frame=True, backend='matplotlib')
        figs = fig + fig4.opts(opts[0]).opts(overlay_opts)

        if show_denoised:  # the same envelope decimation as the input trace
            fig5 = signal_curve(self.time(time_interval_sec), self.signal_denoised[ind + (i_time,)], (t_dim, None, a_dim),
                                detrend_type='', label=r'5. Denoised data: $\tilde{s}(t)$', width=TRACE_COLUMNS,
                                decimate=kwargs.get('decimate', True), opts=opts[:1])
            figs = figs + fig5

        return figs.opts(*opts).cols(1)  # the cluster-ID panel keeps its own options (its holoviews group)

    def plot_traces(self, ind: Tuple[int] = None, time_interval_sec: Tuple[float] = None, intervals: bool = True,
                    **kwargs):
        """`CATSResult.plot_traces` of the input traces, the detected intervals drawn by default."""
        return super().plot_traces(ind=ind, time_interval_sec=time_interval_sec, intervals=intervals, **kwargs)

    def filter_and_update_result(self, cluster_catalogs_filter):
        super().filter_and_update_result(cluster_catalogs_filter)
        # TODO:
        #   - update intervals

    def extend_detected_intervals(self, pre_time_sec=None, post_time_sec=None):
        extended_intervals = np.empty_like(self.detected_intervals)
        auto_pre = (pre_time_sec is None)
        auto_post = (post_time_sec is None)
        auto_extension = auto_pre or auto_post
        for ind, intvs in np.ndenumerate(self.detected_intervals):
            ext_intv = intvs.copy()
            if auto_extension:
                d_intv = np.diff(ext_intv, axis=-1).squeeze()
            else:
                d_intv = None
            pre_time_sec = d_intv if auto_pre else pre_time_sec
            post_time_sec = d_intv if auto_post else post_time_sec
            ext_intv[:, 0] -= pre_time_sec
            ext_intv[:, 1] += post_time_sec
            extended_intervals[ind] = np.clip(ext_intv, 0.0, (self.time_npts - 1) * self.dt_sec)
        return extended_intervals

    def slice_input_traces(self, reference_traces=None, pre_time_sec=None, post_time_sec=None):
        signal = self.signal if reference_traces is None else reference_traces
        extended_intervals = self.extend_detected_intervals(pre_time_sec, post_time_sec)
        shape = signal.shape[:-1]
        start_time_sec = np.empty(shape, dtype=object)
        sliced_traces = np.empty(shape, dtype=object)
        convert_ind = lambda intv: give_index_slice_by_limits(intv, self.dt_sec)
        for ind in np.ndindex(shape):
            intv_ind = make_default_index_if_outrange(ind, extended_intervals.shape, default_ind_value=0)
            sliced_traces[ind] = np.array([signal[ind][convert_ind(intv)]
                                           for intv in extended_intervals[intv_ind]], dtype=object)
            start_time_sec[ind] = extended_intervals[intv_ind][:, 0]
        return sliced_traces, start_time_sec

    def write_sliced_traces(self, sliced_traces, start_time_sec, folder=None, prefix_name=None,
                            reference_header=None, format="SAC"):
        folder = folder or "SlicedTraces"
        prefix_name = prefix_name or "Event"
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)

        total = np.prod(sliced_traces.shape)
        for ind, sliced_trace in tqdm(np.ndenumerate(sliced_traces), total=total):
            for tr, t0 in zip(sliced_trace, start_time_sec[ind]):
                if len(tr) > 0:

                    header = obspy.core.trace.Stats({"delta": self.dt_sec})  # default header
                    if self.stats is not None:
                        header.update(self.stats[ind])  # update header with available obspy.Stats for trace[ind]
                    if reference_header is not None:
                        header.update(reference_header)  # update header with given reference header

                    header.update({"starttime": header.starttime + datetime.timedelta(seconds=t0)})  # time shift
                    trace = obspy.core.trace.Trace(tr, header=header)

                    t0_str = str(header.starttime).replace('-', '')
                    t0_str = t0_str.replace(':', '_').replace('.', '_')
                    # t0_str = f"{t0:.3f}"
                    filename = [prefix_name, header.network, header.station, header.channel, *map(str, ind), t0_str]
                    filename = '_'.join([fn for fn in filename if len(fn) > 0])

                    trace.write((folder / f"{filename}.{format.casefold()}").as_posix(), format)

    def save_detected_events(self, pre_time_sec=None, post_time_sec=None, folder='DetectedEvents',
                             prefix_name="", reference_header=None, format="SAC"):
        """
            Saves via obspy.Trace.write()
        """
        sliced_traces, start_time_sec = self.slice_input_traces(pre_time_sec=pre_time_sec, post_time_sec=post_time_sec)
        self.write_sliced_traces(sliced_traces, start_time_sec, folder=folder, prefix_name=prefix_name,
                                 reference_header=reference_header, format=format)


CATSDetector.result_class = CATSDetectionResult
