"""
    API for Denoiser based on Cluster Analysis of Trimmed Spectrograms (CATS)
    Main operators:
        CATSDenoiser : Denoiser of seismic events based on CATS
        CATSDenoisingResult : keeps all the results and can plot sample trace with step-by-step visualization
"""


from typing import Union, Tuple, List, Literal, ClassVar

from cats.common.lazy_imports import hv
import numpy as np
from cats.common.lazy_imports import obspy

from cats.common.parameters import param
from cats.common.files import AHEAD
from cats.common.arrays import make_default_index_if_outrange, intervals_intersection
from cats.plotting.panels import (signal_curve, interval_boxes, arrival_lines, weighted_spectrogram,
                                  share_colours, TRACE_COLUMNS)
from cats.stages.clustering import index_cluster_catalog
from cats.io import convert_dict_to_stream
from cats.pipeline import CATS
from cats.results import CATSResult

# TODO:
#   - denoise to/on files: support `obspy.Stream`

# ------------------ CATS DENOISER API ------------------ #


class CATSDenoiser(CATS):
    """
        Denoiser of seismic events based on Cluster Analysis of Trimmed Spectrograms: `CATS` with
        `inverse_transform=True` (the kept coefficients inverted into the denoised signal).

        background_weight : float : weight of the background noise in the inverse STFT. If None, then 0.0
    """
    file_suffix: ClassVar[str] = "_denoising"
    inverse_transform: Literal[True] = param(True, stage="inverse", level="secondary", unit="bool",
                                             doc="the inverse STFT is always applied by the denoiser")

    def denoise(self, x: Union[np.ndarray, "obspy.Stream"],
                /,
                verbose: bool = False,
                full_info: Union[bool, str, List[str]] = False,
             core=None):
        """
            Performs denoising of a given dataset (`CATS.run`). If the data processing does not fit the
            available memory, the data are split into chunks.

            Arguments:
                x : np.ndarray (..., N) : input data with any number of dimensions, but the last axis `N` must be Time.
                verbose : bool : whether to print status and timing
                full_info : bool / str / List[str] : whether to save workflow stages for further quality control.
                        If `True`, then all stages are saved, if `False` then only the deliverables (the cluster
                        catalog and `signal_denoised`). If string "plot" or "plt" is given, then only stages
                        needed for plotting are saved. Available workflow stages: see `CATS.run`.
        """
        return self.run(x, verbose=verbose, full_info=full_info, core=core)

    def apply(self, x: Union[np.ndarray, "obspy.Stream"],
              /,
              verbose: bool = False,
              full_info: Union[bool, str, List[str]] = False):
        """ Alias of `.denoise`. For compatibility with CATS """
        return self.denoise(x, verbose=verbose, full_info=full_info)

    @staticmethod
    def basefunc_denoise_to_file(denoiser, x, /, path_destination, verbose=False, full_info=False, compress=False):
        """`denoiser.denoise` saved to files (`CATS.run_to_file`); the baselines call it with their own denoiser."""
        CATS.run_to_file(denoiser, denoiser.denoise, x, path_destination=path_destination, verbose=verbose,
                         full_info=full_info, compress=compress)

    def denoise_to_file(self, x, /, path_destination, verbose=False, full_info=False, compress=False):
        """
            Performs the denoising the same as `denoise` method, but also saves the results into files and
            more flexible with memory issues.

            Arguments:
                x : np.ndarray (..., N) : input data with any number of dimensions, but the last axis `N` must be Time.
                path_destination : str : path with filename to save in.
                verbose : bool : whether to print status and timing
                full_info : bool / str / dict[str, bool] : whether to save workflow stages for further quality control.
                        If `True`, then all stages are saved, if `False` then only the deliverables (the cluster
                        catalog and `signal_denoised`). If string "plot" or "plt" is given, then only stages
                        needed for plotting are saved. For available workflow stages in `full_info` see function `.denoise()`.
                compress : bool : whether to compress the saved data
        """
        self.basefunc_denoise_to_file(self, x, path_destination=path_destination, verbose=verbose,
                                      full_info=full_info, compress=compress)

    @staticmethod
    def basefunc_denoise_on_files(denoiser, data_folder, data_format, result_folder, verbose, full_info, compress,
                                  concurrency='auto', workers='auto', ahead=AHEAD):
        return CATS.run_on_files(denoiser.denoise_to_file, "_denoising", data_folder, data_format, result_folder,
                                 verbose, full_info, compress, concurrency=concurrency, workers=workers, ahead=ahead)

    def denoise_on_files(self, data_folder, data_format, result_folder=None,
                         verbose=False, full_info=False, compress=False,
                         concurrency='auto', workers='auto', ahead=AHEAD):
        """
            Performs the denoising the same as `denoise_to_file` method, but directly on folder with data.
            `concurrency`, `workers`, `ahead`: as in `CATSDetector.detect_on_files` (`common.files`).
        """
        return self.basefunc_denoise_on_files(self, data_folder=data_folder, data_format=data_format,
                                              result_folder=result_folder, verbose=verbose, full_info=full_info,
                                              compress=compress, concurrency=concurrency, workers=workers,
                                              ahead=ahead)


class CATSDenoisingResult(CATSResult):
    """The denoiser's result: `CATSResult` with the denoised-signal panels and the obspy stream of it."""

    @classmethod
    def get_qc_keys(cls):
        return CATSDenoiser.get_qc_keys()

    def _plot(self,
              weighted_coefficients,
              intervals,
              picks,
              fig,  # from CATSResult.plot()
              opts,  # from CATSResult.plot()
              inds_slices,  # from CATSResult.plot()
              time_interval_sec,  # from CATSResult.plot()
              shared_colorbars='auto'
              ):
        """The denoiser's panels on the layout of `CATSResult.plot`: the weighted spectrogram (3.2) when asked and
        the denoised trace (4) with the catalog's intervals and arrivals when asked."""
        t1, t2 = time_interval_sec
        t_dim, a_dim = fig[0].dimensions()  # get dim params (no matter what fig index)
        f_dim = fig[1].dimensions()[1]  # get Freq dim from spectrogram fig
        ind, i_time, i_stft = inds_slices
        trace_slice = ind + (i_time,)

        if weighted_coefficients:
            psd_fig = fig[1]  # original PSD
            # the weights come from the clustered spectrogram (panel 3), the mask the inverse transform uses,
            # not from the trimmed one (panel 2)
            clustered = fig[3]
            # None (the default) is no background, as in the inverse transform
            fig31 = weighted_spectrogram(psd_fig, clustered.data[clustered.vdims[0].name],
                                         self.main_params.get('background_weight') or 0.0, (t_dim, f_dim),
                                         label=r'3.2. Weighted amplitude spectrogram: $|X(t,f) \cdot W(t,f)|$',
                                         vdims=psd_fig.vdims[0])
            share_colours([[fig[i]] for i in (1, 2, 3)] + [[fig31]], shared_colorbars)
            fig = fig + fig31  # Append the weighted spectrogram

        # Denoised signal, the same envelope decimation as the input trace when the input was decimated
        time_full = self.time(time_interval_sec)
        denoised = self.signal_denoised[make_default_index_if_outrange(ind, self.signal_denoised.shape[:-1],
                                                                        default_ind_value=0) + (i_time,)]
        fig4 = signal_curve(time_full, denoised, (t_dim, f_dim, a_dim), detrend_type='', label='',
                            width=TRACE_COLUMNS, decimate=len(fig[0].data[t_dim.name]) < len(time_full),
                            opts=opts[:1])
        last_fig = [fig4]

        aggr_ind = make_default_index_if_outrange(ind, self.spectrogram_cluster_ID.shape[:-2], default_ind_value=0)
        cluster_catalogs = getattr(self, 'cluster_catalogs', None)
        catalog = index_cluster_catalog(cluster_catalogs, aggr_ind).copy() if (cluster_catalogs is not None) else None

        if (catalog is not None) and intervals:
            detected_intervals = catalog[['Time_start_sec', 'Time_end_sec']].to_numpy(copy=True)
            interv_height = np.max(abs(self.signal_denoised[trace_slice])) * 1.1
            last_fig.append(interval_boxes(intervals_intersection(detected_intervals, (t1, t2)), 0.0, interv_height,
                                           (t_dim, a_dim), alpha=0.15))

        if (catalog is not None) and picks:  # every arrival column, else the peaks
            arrival_cols = list(filter(lambda x: "arrival_sec" in x, self.cluster_catalogs.columns))
            vals = catalog.get(arrival_cols or 'Time_peak_sec', None)
            if vals is not None:
                A = vals.to_numpy().flatten()
                last_fig += arrival_lines(A[(t1 <= A) & (A <= t2)], (t_dim, a_dim))

        fig4 = hv.Overlay(last_fig, label=r'4. Denoised data: $\tilde{s}(t)$')
        return (fig + fig4).opts(*opts).cols(1)

    def plot(self,
             ind: Tuple[int] = None,
             time_interval_sec: Tuple[float] = None,
             SNR_spectrograms: bool = False,
             show_cluster_ID: bool = False,
             show_aggregated: bool = False,
             detrend_type: str = 'constant',
             weighted_coefficients: bool = False,
             intervals: bool = False,
             picks: bool = False,
             aggr_func: callable = np.max,
             shared_colorbars: Union[str, bool] = 'auto',
             **kwargs):
        """Panels of `CATSResult.plot` (same arguments, including `frequency_scale`, `freq_range_Hz`,
        `bins_per_octave`, `decimate`, `shared_colorbars`; `frequencies` for the rows' axis, the CWT result passes its
        scales) plus the weighted spectrogram and the denoised trace."""

        fig, opts, inds_slices, time_interval_sec = super().plot(ind=ind,
                                                                 time_interval_sec=time_interval_sec,
                                                                 SNR_spectrograms=SNR_spectrograms,
                                                                 show_cluster_ID=show_cluster_ID,
                                                                 show_aggregated=show_aggregated,
                                                                 detrend_type=detrend_type,
                                                                 aggr_func=aggr_func,
                                                                 shared_colorbars=shared_colorbars,
                                                                 frequencies=kwargs.pop('frequencies', self.frequencies),
                                                                 **kwargs)
        fig = self._plot(weighted_coefficients=weighted_coefficients,
                         intervals=intervals,
                         picks=picks,
                         fig=fig,
                         opts=opts,
                         inds_slices=inds_slices,
                         time_interval_sec=time_interval_sec,
                         shared_colorbars=shared_colorbars)

        return fig

    def plot_traces(self, show_denoised: bool = True, ind: Tuple[int] = None, time_interval_sec: Tuple[float] = None,
                    **kwargs):
        """`CATSResult.plot_traces` of the denoised traces (`show_denoised`) or of the input."""
        return super().plot_traces(ind=ind, time_interval_sec=time_interval_sec,
                                   signal=self.signal_denoised if show_denoised else self.signal, **kwargs)

    def filter_and_update_result(self, cluster_catalogs_filter):
        super().filter_and_update_result(cluster_catalogs_filter)
        # TODO:
        #   - inverse transform

    def get_denoised_obspy_stream(self):
        return convert_dict_to_stream({"data": self.signal_denoised,
                                       "stats": self.stats})

    def save_denoised_obspy_stream(self, filename, format):
        """
            Saves via `obspy.Stream.write`
        """
        stream = self.get_denoised_obspy_stream()
        stream.write(filename=filename, format=format)


CATSDenoiser.result_class = CATSDenoisingResult
