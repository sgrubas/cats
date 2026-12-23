"""Plotting of the CATS results (`ResultPlotting`, mixed into `CATSResult`): the spectrogram layouts of
`plot` and `plot_multi`, the trace panels, and the saving of every detected segment to files."""

from pathlib import Path
from typing import Tuple

import numpy as np

from cats.common.lazy_imports import hv
from cats.common.progress import tqdm
from cats.common.arrays import (format_interval_by_limits, give_index_slice_by_limits,
                                replace_int_by_slice, normalize_index,
                                make_default_index_if_outrange, make_default_index_on_axis,
                                aggregate_array_by_axis_and_func)
from cats.stages.clustering import index_cluster_catalog
from cats.stages.projection import generate_time_segments, ProjectCatalogs
from cats.plotting.elements import spectrogram_element, plotting_notice, cluster_id_options
from cats.plotting.figures import figure_from_layout, populate_index
from cats.plotting.panels import (plot_dimensions, window_indices, signal_curve, signal_options, cats_panel_options,
                                  share_colours, multi_grid, TRACE_COLUMNS)
from cats.plotting.traces import plot_traces
from cats.plotting.segments import save_windows_to_file


class ResultPlotting:
    """The plots the results share: the panels of `plot` and `figure`, `plot_multi`, `plot_traces` and the segment
    savers; the subclasses add their panels."""
    def plot(self,
             ind=None,
             time_interval_sec=None,
             SNR_spectrograms=True,
             show_cluster_ID=False,
             show_aggregated=False,
             detrend_type='constant',
             aggr_func=np.max,
             frequencies=None,
             frequency_scale='log',
             freq_range_Hz=None,
             bins_per_octave=None,
             decimate=True,
             shared_colorbars='auto'):
        """Input trace, spectrogram, trimmed and clustered spectrograms of one trace as a holoviews Layout.

        Arguments:
            ind : tuple : trace index (all trace dimensions)
            time_interval_sec : tuple : time window in seconds
            SNR_spectrograms : bool : SNR maps (True) or amplitude spectrograms in panels 2 and 3
            show_cluster_ID : bool : add the cluster-ID map as panel 3.1
            show_aggregated : bool : aggregate the clustered map over `aggr_clustering_axis` with `aggr_func`
            detrend_type : str : 'constant' or 'linear' detrending of the input trace, '' for none
            frequency_scale : str : 'log' (default) draws every spectrogram as an image regular in log2
                frequency with tick labels in Hz, lossless (every bin of the transform keeps its rows,
                `plotting.elements.log_frequency_grid`); 'linear' draws the native grid as an image,
                the fastest view; 'exact' draws the transform's cells as a QuadMesh on a log axis, exact
                cell edges but slow. A notice states this once per session.
            freq_range_Hz : tuple : frequencies shown; default the model's `freq_bandpass_Hz` when set,
                else the full positive range
            bins_per_octave : int : resolution of the log grid; None infers the lossless resolution from
                the frequency axis; a coarser value merges rows by their maximum (the only aggregation)
            decimate : bool : draw traces as their min/max envelope at two samples per pixel (the same
                line, a fraction of the points); False draws every sample
            shared_colorbars : str | bool : True gives the trimmed, clustered and weighted spectrograms the
                colour range of the spectrogram (panel 1), so that a colour means the same amplitude in all of
                them; False gives every panel the range of its own values; 'auto' (default) is True when the
                values of every panel cover at least half of the range, in decades, and else False.
                The SNR maps share the range of panel 2 in the same way
        Large views warn and name the faster ways (time_interval_sec, 'linear' with freq_range_Hz,
        a coarser bins_per_octave, decimate=True).

        Returns the Layout, its option sets (`plotting.panels.cats_panel_options`), the
        index and slices `(ind, i_time, i_tf)` of the window and the window itself; the results' `plot`
        methods add their panels to it.
        """
        self.check_qc_attributes()  # check whether necessary attributes were saved for plotting
        plotting_notice()
        t_dim, f_dim, a_dim, _ = plot_dimensions()

        if frequencies is None:
            frequencies = self.frequencies
        if freq_range_Hz is None:
            band = self.main_params.get('freq_bandpass_Hz')
            if band is not None and band[0] is not None and band[1] is not None and band[0] > 0:
                freq_range_Hz = (float(band[0]), float(band[1]))

        ind, time_interval_sec, i_time, i_tf = window_indices(self, ind, time_interval_sec)
        maps = self._window_maps(ind, i_time, i_tf)
        clustered = self._clustered_values(maps, i_tf, SNR_spectrograms, show_aggregated, aggr_func)
        Opts = hv.opts.QuadMesh if frequency_scale == 'exact' else hv.opts.Image  # element type of the spectrogram panels
        time = self.time(time_interval_sec)
        tf_time = self.tf_time(time_interval_sec)

        fig0 = signal_curve(time, maps['signal'], (t_dim, f_dim, a_dim), detrend_type, width=TRACE_COLUMNS,
                            decimate=decimate, opts=signal_options())
        grid = dict(frequency_scale=frequency_scale, freq_range_Hz=freq_range_Hz, bins_per_octave=bins_per_octave,
                    kdims=[t_dim, f_dim])
        panels, spectr_info = self._map_panels(maps, clustered, tf_time, frequencies, grid, Opts, SNR_spectrograms,
                                               show_cluster_ID, shared_colorbars)
        layout_title = str(self.stats[ind].starttime) if (self.stats is not None) else ''
        opts = cats_panel_options(Opts, xlim=time_interval_sec, ylim=spectr_info['ylim'],
                                  log_axis=frequency_scale == 'exact',  # the log-grid image has a linear axis in log2 units, ticks in Hz
                                  ticks=spectr_info['ticks'], layout_title=layout_title)
        figs = hv.Layout([fig0] + panels).opts(*opts)
        hv.output(backend='matplotlib', fig='png')
        return figs, opts, (ind, i_time, i_tf), time_interval_sec

    def _window_maps(self, ind, i_time, i_tf):
        """The window's slices of the trace `ind`: the signal, the spectrogram, the SNR map, the trimmed mask, the
        cluster-ID map and the clustered mask (the trimmed mask applied unless `full_aggregated_mask`), with the map
        index, the aggregated index and the largest cluster ID of the whole trace (the colours stay the same from
        window to window)."""
        map_ind = make_default_index_if_outrange(ind, self.spectrogram.shape[:-2], default_ind_value=0)  # (0,) for a 1-D record
        aggr_ind = make_default_index_if_outrange(ind, self.spectrogram_cluster_ID.shape[:-2], default_ind_value=0)
        inds_tf = map_ind + (slice(None), i_tf)
        T = self.spectrogram_trim_mask[inds_tf]
        CID = self.spectrogram_cluster_ID[aggr_ind + (slice(None), i_tf)]
        M = (CID > 0)
        if not self.main_params.get('full_aggregated_mask', False):
            M = M & T
        return dict(signal=self.signal[ind + (i_time,)], PSD=self.spectrogram[inds_tf], SNR=self.spectrogram_SNR[inds_tf],
                    T=T, CID=CID, M=M, map_ind=map_ind, aggr_ind=aggr_ind,
                    cid_max=int(np.max(self.spectrogram_cluster_ID[aggr_ind])))

    def _clustered_values(self, maps, i_tf, SNR_spectrograms, show_aggregated, aggr_func):
        """The values of panel 3: the SNR map or the spectrogram under the clustered mask, aggregated over
        `aggr_clustering_axis` with `aggr_func` when asked, else the map's own trace."""
        aggr_axis = self.main_params.get('aggr_clustering_axis')
        aggr_ind2 = replace_int_by_slice(maps['map_ind'], aggr_axis) + (slice(None), i_tf)
        Vals = (self.spectrogram_SNR if SNR_spectrograms else self.spectrogram)[aggr_ind2]
        if show_aggregated and (aggr_axis is not None):
            Vals = aggregate_array_by_axis_and_func(Vals, axis=0,  # aggr axis is 0 after indexing
                                                    func=aggr_func, min_last_dims=2)
        if Vals.ndim > 2:
            Vals = Vals[maps['map_ind'][aggr_axis]] if Vals.shape[0] > 1 else Vals[0]  # if not aggr func was applied
        return Vals * maps['M']

    @staticmethod
    def _map_panels(maps, clustered, tf_time, frequencies, grid, Opts, SNR_spectrograms, show_cluster_ID,
                    shared_colorbars='auto'):
        """Panels 1 to 3 (the spectrogram, the trimmed and the clustered map, SNR or amplitude) and 3.1 (the cluster
        IDs) on the frequency grid, with their colour limits (`share_colours`), and the grid's ticks and limits."""
        PSD, SNR, T = maps['PSD'], maps['SNR'], maps['T']
        PSD_vdim = hv.Dimension('Spectrogram')
        trim_mask = r'\cdot T(t,f)'
        cluster_mask = r'\cdot \tilde\mathcal{A}(t,f)'
        label_func = lambda name, var, mask: f'{name}spectrogram: $' f'|{var}(t,f)| {mask}$'
        if SNR_spectrograms:
            TS = SNR * T
            label_trimmed = label_func('SNR ', 'SNR', trim_mask)
            label_clustered = label_func('SNR ', 'SNR', cluster_mask)
            TS_vdim = hv.Dimension('SNR')
        else:
            TS = PSD * T
            label_trimmed = label_func('', 'X', trim_mask)
            label_clustered = label_func('', r'\tilde{S}', '')
            TS_vdim = PSD_vdim

        fig1, spectr_info = spectrogram_element(tf_time, frequencies, PSD, vdims=PSD_vdim,
                                                label='1. Amplitude spectrogram: $|X(t,f)|$', **grid)
        fig2, _ = spectrogram_element(tf_time, frequencies, TS, vdims=TS_vdim, label=f'2. Trimmed {label_trimmed}', **grid)
        fig3, _ = spectrogram_element(tf_time, frequencies, clustered, vdims=TS_vdim,
                                      label=f'3. Clustered {label_clustered}', **grid)
        panels = [fig1, fig2, fig3]
        share_colours([[fig] for fig in panels], shared_colorbars)
        if show_cluster_ID:
            label_CID = r'3.1. Cluster ID: $\tilde\mathcal{A}_{ID}(t,f)$'
            CID_opts = cluster_id_options(Opts, maps['cid_max'], title=label_CID)  # discrete categorical scale, integer ticks
            fig31, _ = spectrogram_element(tf_time, frequencies, maps['CID'], vdims=hv.Dimension("Cluster ID"),
                                           label=label_CID, ids=True, **grid)
            panels.append(fig31.opts(CID_opts))
        return panels, spectr_info

    def figure(self, dpi=100, fontsize=11, **plot_kwargs):
        """The panels of `plot(**plot_kwargs)` drawn straight into a matplotlib Figure (fast static path;
        `plotting.figures.figure_from_layout`), for saving or showing without holoviews' layout rendering.
        `fontsize`: every text of the figure, in points."""
        return figure_from_layout(self.plot(**plot_kwargs), dpi=dpi, fontsize=fontsize)

    def plot_multi(self,
                   inds,
                   share_time_labels=True,
                   share_vertical_axes=True,
                   share_spectrogram_cmaps=True,
                   hspace=None,
                   vspace=None,
                   **kwargs):

        """`plot` of several traces side by side, with shared time labels, vertical axes and colour maps
        (`plotting.panels.multi_grid`)."""
        figs = [self.plot(ind, **kwargs) for ind in inds]
        return multi_grid(figs, inds, share_time_labels, share_vertical_axes, share_spectrogram_cmaps, hspace, vspace,
                          shared_colorbars=kwargs.get('shared_colorbars', 'auto'))

    def get_intervals_picks(self, ind, catalog_picks):
        # Get proper dimensions associated with `ind`
        """The detected intervals and the picked onsets of the trace `ind`, projected from the catalog when the result
        holds none."""
        aggr_ax = self.main_params.get('aggr_clustering_axis')
        aggr_ind = make_default_index_on_axis(ind, aggr_ax, 0)

        shape = self.noise_std.shape[:-2]  # assume that noise_std is always present
        shape = (1,) if len(shape) == 0 else shape
        shape = make_default_index_on_axis(shape, aggr_ax, 1)  # to handle aggregation axis

        # Check attributes
        intv_none = (getattr(self, 'detected_intervals') is None)
        pick_none = (getattr(self, 'picked_features') is None)
        is_cluster_catalogs = (getattr(self, 'cluster_catalogs') is not None)

        if is_cluster_catalogs and (intv_none or pick_none):
            # If cluster catalogs are present, but intervals or picks are not, then calculate them
            detected_intervals, picked_features = ProjectCatalogs(shape,
                                                                  self.cluster_catalogs.copy(),  # sorted and extended
                                                                  dt_sec=self.tf_dt_sec,
                                                                  min_separation_sec=0,
                                                                  min_duration_sec=0,
                                                                  features_cols=catalog_picks)

            for i in np.ndindex(shape):
                picked_features[i] = picked_features[i].reshape(-1, 1)

            if intv_none:
                setattr(self, 'detected_intervals', detected_intervals)
            if pick_none:
                setattr(self, 'picked_features', picked_features)

        picked_onsets = np.empty(shape, dtype=object)
        for i in np.ndindex(shape):
            picked_onsets[i] = self.picked_features[i][:, 0]

        detected_intervals = self.detected_intervals[aggr_ind + (...,)]  # `(..., )` is to always keep `dtype=object`
        picked_onsets = picked_onsets[aggr_ind + (...,)]
        # Adjust if arrays are 0-dim
        zero_dim = detected_intervals.ndim == 0
        detected_intervals = detected_intervals.reshape(1) if zero_dim else detected_intervals
        picked_onsets = picked_onsets.reshape(1) if zero_dim else picked_onsets

        return detected_intervals, picked_onsets

    def plot_traces(self,
                    ind: Tuple[int] = None,
                    time_interval_sec: Tuple[float] = None,
                    intervals: bool = False,
                    picks: bool = False,
                    station_loc: np.ndarray = None,
                    gain: int = 1,
                    clip: bool = False,
                    detrend_type: str = 'constant',
                    each_station: int = 1,
                    amplitude_scale: float = None,
                    per_station_scale: bool = False,
                    component_labels: list[str] = None,
                    station_labels: list[str] = None,
                    signal: np.ndarray = None,
                    **kwargs):
        """The traces of `signal` (the result's input by default; the stations and components) over
        `time_interval_sec`, with the intervals and picks when asked (holoviews, `plotting.traces.plot_traces`)."""
        signal = self.signal if signal is None else signal
        ind = () if ind is None else ind
        ind = normalize_index(ind=ind, ndim=signal.ndim - 1, default_ind=0)
        time_interval_sec = format_interval_by_limits(time_interval_sec, (0, (self.time_npts - 1) * self.dt_sec))
        i_time = give_index_slice_by_limits(time_interval_sec, self.dt_sec)
        traces = signal[ind + (i_time, )]

        arrival_cols = list(filter(lambda x: "arrival_sec" in x, self.cluster_catalogs.columns))
        picks_cols = ['Time_peak_sec'] + arrival_cols

        detected_intervals, picked_onsets = self.get_intervals_picks(ind, catalog_picks=picks_cols)
        detected_intervals = detected_intervals if intervals else None
        picked_onsets = picked_onsets if picks else None

        fig = plot_traces(traces,
                          self.time(time_interval_sec),
                          intervals=detected_intervals,
                          picks=picked_onsets,
                          station_loc=station_loc,
                          time_interval_sec=time_interval_sec,
                          gain=gain,
                          detrend_type=detrend_type,
                          amplitude_scale=amplitude_scale,
                          per_station_scale=per_station_scale,
                          clip=clip,
                          each_station=each_station,
                          component_labels=component_labels,
                          station_labels=station_labels,
                          **kwargs)

        stats = self.stats[ind] if (self.stats is not None) else None
        stats = stats.flat[0] if isinstance(stats, np.ndarray) else stats
        layout_title = str(stats.starttime) if (stats is not None) else ''

        fig = fig.opts(title=layout_title)
        return fig

    def plot_traces_all_segments_to_file(self,
                                         folder_path,
                                         ind=None,
                                         segment_separation_sec=None,
                                         segment_extend_time_sec=None,
                                         window_interval_sec=None,
                                         filename=None,
                                         image_format='png',
                                         dpi=100,
                                         gc_every_iterations=5,
                                         figure_opts=None,
                                         **plot_traces_kwargs):

        """`plot_traces` of every detected segment of the traces `ind`, saved as images under `folder_path`."""
        if not isinstance(ind, list):
            ind = [ind]

        for ind_i in tqdm(ind, display=len(ind) > 1):
            save_all_segments_to_file(self,
                                      plot_function_name='plot_traces',
                                      ind=ind_i,
                                      folder_path=folder_path,
                                      segment_separation_sec=segment_separation_sec,
                                      segment_extend_time_sec=segment_extend_time_sec,
                                      window_interval_sec=window_interval_sec,
                                      filename=filename,
                                      image_format=image_format,
                                      dpi=dpi,
                                      gc_every_iterations=gc_every_iterations,
                                      figure_opts=figure_opts,
                                      **plot_traces_kwargs)

    def plot_all_segments_to_file(self,
                                  folder_path,
                                  ind=None,
                                  segment_separation_sec=None,
                                  segment_extend_time_sec=None,
                                  window_interval_sec=None,
                                  filename=None,
                                  image_format='png',
                                  dpi=100,
                                  gc_every_iterations=5,
                                  figure_opts=None,
                                  **plot_kwargs):

        """`plot` of every detected segment of the traces `ind`, saved as images under `folder_path`
        (`save_all_segments_to_file`)."""
        shape = self.noise_std.shape[:-2]
        ind = populate_index(ind, shape)

        for ind_i in tqdm(ind, display=len(ind) > 1):
            save_all_segments_to_file(self,
                                      plot_function_name='plot',
                                      ind=ind_i,
                                      folder_path=folder_path,
                                      segment_separation_sec=segment_separation_sec,
                                      segment_extend_time_sec=segment_extend_time_sec,
                                      window_interval_sec=window_interval_sec,
                                      filename=filename,
                                      image_format=image_format,
                                      dpi=dpi,
                                      gc_every_iterations=gc_every_iterations,
                                      figure_opts=figure_opts,
                                      **plot_kwargs)

    def plot_multi_all_segments_to_file(self,
                                        folder_path,
                                        multi_axis,
                                        ind=None,
                                        segment_separation_sec=None,
                                        segment_extend_time_sec=None,
                                        window_interval_sec=None,
                                        filename=None,
                                        image_format='png',
                                        dpi=100,
                                        gc_every_iterations=5,
                                        figure_opts=None,
                                        renderer='figure',
                                        fontsize=11,
                                        workers='auto',
                                        **plot_multi_kwargs):
        """`save_all_segments_to_file` with `plot_multi` for every index of `ind` along `multi_axis`
        (`renderer='figure'`: the reused direct matplotlib figure, the default; `'holoviews'`: `hv.save`;
        `workers`: `'auto'` starts a worker pool only when it is predicted to pay, see `save_all_segments_to_file`)."""

        shape = self.noise_std.shape[:-2]
        ind = populate_index(ind, shape, multi_axis)

        for ind_i in tqdm(ind, display=len(ind) > 1):
            save_all_segments_to_file(self,
                                      plot_function_name='plot_multi',
                                      ind=ind_i,
                                      folder_path=folder_path,
                                      segment_separation_sec=segment_separation_sec,
                                      segment_extend_time_sec=segment_extend_time_sec,
                                      window_interval_sec=window_interval_sec,
                                      filename=filename,
                                      image_format=image_format,
                                      dpi=dpi,
                                      gc_every_iterations=gc_every_iterations,
                                      figure_opts=figure_opts,
                                      renderer=renderer,
                                      fontsize=fontsize,
                                      workers=workers,
                                      **plot_multi_kwargs)


def save_all_segments_to_file(result,
                              plot_function_name,
                              ind,
                              folder_path,
                              segment_separation_sec=None,
                              segment_extend_time_sec=None,
                              window_interval_sec=None,
                              filename=None,
                              image_format='png',
                              dpi=100,
                              gc_every_iterations=5,
                              figure_opts=None,
                              renderer='figure',
                              fontsize=11,
                              workers='auto',
                              **plot_function_kwargs):
    """Saves one figure per detected time segment of the trace(s) `ind` with `result.<plot_function_name>`.

    `renderer='figure'` (default) draws `plot` and `plot_multi` layouts straight into a matplotlib figure
    reused between the segments (`FigureBuilder`; 0.6 s per window against 5 s through holoviews on the
    sample), with matplotlib's formats (png, pdf, svg, ...); `renderer='holoviews'` saves with
    `hv.save` (any holoviews format, e.g. html). `plot_traces` layouts always go through holoviews.
    `fontsize` applies to the direct figures.

    `workers`: `'auto'` draws the first window here, times it, and hands the remaining windows to a spawned
    pool of workers only when the pool is predicted to be faster than this process (`core.parallel`,
    calibrated on this machine); otherwise every window is drawn here, no process is started. An integer
    forces that many workers. Each worker unpickles the result once and reuses its own figure. Scripts need
    the `if __name__ == '__main__':` guard for the pool (spawned workers); notebooks do not.
    """
    filename = filename or result.main_params['name']
    if renderer not in ('figure', 'holoviews'):
        raise ValueError(f"renderer must be 'figure' or 'holoviews', got {renderer!r}")
    if workers != 'auto' and (not isinstance(workers, int) or workers < 1):
        raise ValueError(f"workers must be 'auto' or a positive integer, got {workers!r}")
    if 'trace' in plot_function_name or image_format.lower() == 'html':
        renderer = 'holoviews'

    ind, ind_name = _segment_index_and_name(result, plot_function_name, ind)
    time_segments = _time_segments(result, ind, segment_separation_sec, segment_extend_time_sec, window_interval_sec)
    rounding = abs(int(np.floor(np.log10(result.tf_dt_sec))))  # the decimals of the window times in the file names

    # the windows: the plot call of each and its file (the folder is created, as `run_to_file` does)
    Path(folder_path).mkdir(parents=True, exist_ok=True)
    windows = []
    for t1, t2 in time_segments:
        kwargs_i = dict(time_interval_sec=(t1, t2), **plot_function_kwargs)
        if 'multi' in plot_function_name:
            kwargs_i['inds'] = ind
        else:
            kwargs_i['ind'] = ind[0]
        filepath = Path(folder_path) / f"{filename}_{plot_function_name}_{round(t1, rounding)}_{round(t2, rounding)}_{ind_name}"
        windows.append((kwargs_i, filepath))

    save_windows_to_file(result, plot_function_name, windows, image_format=image_format, dpi=dpi,
                         gc_every_iterations=gc_every_iterations, figure_opts=figure_opts,
                         renderer=renderer, fontsize=fontsize, workers=workers)


def _segment_index_and_name(result, plot_function_name, ind):
    """The trace indices the plot takes, as a list (one index for `plot`, the normalised index for `plot_traces`,
    the list itself for `plot_multi`), and their string for the file names."""
    if 'trace' in plot_function_name:  # .plot_traces
        ind = () if ind is None else ind
        ind = [normalize_index(ind=ind, ndim=result.noise_std.ndim - 2, default_ind=0)]
    elif 'multi' in plot_function_name:  # .plot_multi
        if not (isinstance(ind, list)):
            raise TypeError("expected isinstance(ind, list)")
    else:
        if not (isinstance(ind, tuple)):
            raise TypeError("expected isinstance(ind, tuple)")
        ind = [ind]

    def convert_to_str(x):
        if isinstance(x, slice):
            name = f"{x.start}_{x.stop}_{x.step}"
            name = name.replace('None', '-')
        else:
            name = str(x)
        return name

    ind_names = ["(" + ", ".join(tuple(convert_to_str(i) for i in ind_i)) + ")" for ind_i in ind]
    return ind, "_".join(ind_names)


def _time_segments(result, ind, segment_separation_sec, segment_extend_time_sec, window_interval_sec):
    """The time segments of the detections of the traces `ind` (the catalog's rows when the result holds no
    intervals): merged closer than `segment_separation_sec` (the cluster distance by default), extended by
    `segment_extend_time_sec` (`generate_time_segments`), clipped to the record and kept when they reach into
    `window_interval_sec` (the whole record by default)."""
    window_interval_sec = format_interval_by_limits(window_interval_sec, (0, (result.time_npts - 1) * result.dt_sec))
    segment_separation_sec = segment_separation_sec or result.main_params['cluster_distance_t_sec']
    aggr_axis = result.main_params.get('aggr_clustering_axis')

    list_of_intervals = getattr(result, 'detected_intervals', None)
    if list_of_intervals is None:
        catalog = result.cluster_catalogs[['Time_start_sec', 'Time_end_sec']]
        list_of_intervals = [index_cluster_catalog(catalog, replace_int_by_slice(ind_i, aggr_axis)).to_numpy(copy=True)
                             for ind_i in ind]
    else:
        list_of_intervals = [list_of_intervals[replace_int_by_slice(ind_i, aggr_axis)] for ind_i in ind]

    time_segments = generate_time_segments(list_of_intervals, result.tf_time_npts, result.tf_dt_sec,
                                           segment_separation_sec, segment_extend_time_sec)
    t_1, t_2 = window_interval_sec
    time_segments = [format_interval_by_limits(intv_i, (0, (result.time_npts - 1) * result.dt_sec))
                     for intv_i in time_segments]  # fix interval bigger than time limits
    return [intv_i for intv_i in time_segments if (t_1 <= intv_i[1]) and (intv_i[0] <= t_2)]  # keep only 'inside' intervals
