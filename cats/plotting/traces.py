"""Trace panels (`plot_traces`): waveforms with their detected intervals and picks, min-max decimated to
the pixels of the panel."""

import warnings
from typing import Union

import numpy as np
from scipy.signal import detrend as detrend_func

from cats.common.lazy_imports import hv
from cats.common.arrays import (format_interval_by_limits, give_index_slice_by_limits, give_rectangles,
                                intervals_intersection)
from cats.plotting.elements import scale_funcs, decimate_minmax, LARGE_TRACE_SAMPLES

def plot_traces(data: np.ndarray,
                time: Union[float, np.ndarray] = None,
                intervals: np.ndarray = None,
                picks: np.ndarray = None,
                station_loc: Union[float, np.ndarray] = None,
                time_interval_sec: tuple[float, float] = None,
                gain: float = 1,
                detrend_type: str = 'constant',
                amplitude_scale: Union[float, np.ndarray] = None,
                per_station_scale: bool = False,
                scale_func: str = 'mean_max',
                clip: bool = False,
                clip_height: float = 0.95,
                each_station: int = 1,
                component_labels: list[str] = None,
                station_labels: list[str] = None,
                decimate: bool = True,
                **kwargs):
    """Traces of `data (..., stations, N)` stacked by station, with intervals and picks.

    `decimate=True` draws the min/max envelope of every trace at about two samples per pixel
    (`decimate_minmax`): the same line, a fraction of the points. `decimate=False` draws every sample.
    `kwargs`: `fig_size`, `color`, `linewidth`, `alpha` of the panel (`_trace_options`).
    """
    unknown = sorted(set(kwargs) - {'fig_size', 'color', 'linewidth', 'alpha'})
    if unknown:
        raise TypeError(f"plot_traces() got unexpected keyword arguments: {', '.join(unknown)}")

    # ---- Argument parsing ---- #
    if data.ndim == 1:
        data = data.reshape(1, -1)

    if not ((data.ndim == 2) or (data.ndim == 3)):
        raise ValueError("expected (data.ndim == 2) or (data.ndim == 3)")

    if not isinstance(time, np.ndarray):
        dt = 1 if time is None else time
        time = np.arange(data.shape[-1]) * dt

    if not isinstance(station_loc, np.ndarray):
        dx = 1 if station_loc is None else station_loc
        station_loc = np.arange(data.shape[-2], dtype=float) * dx

    # ---- Getting data interval ---- #
    t1, t2 = time_interval_sec = format_interval_by_limits(time_interval_sec, (time.min(), time.max()))
    i_t = give_index_slice_by_limits(time_interval_sec, dt=time[1] - time[0], t0=time[0])
    i_trace = slice(None, None, each_station)

    data_slice = data[(..., i_trace, i_t)]
    loc_slice = station_loc[i_trace]
    time_slice = time[i_t]

    if detrend_type:
        detrend_type = 'linear' if detrend_type == 'linear' else 'constant'
        data_slice = detrend_func(data_slice, axis=-1, type=detrend_type)

    num_comp = data_slice.shape[0] if data_slice.ndim == 3 else 1
    data_slice, dloc, clip_level = _scaled_traces(data_slice, loc_slice, gain, amplitude_scale, per_station_scale,
                                                  scale_func, clip, clip_height)

    # ---- Labels ---- #
    if component_labels is None:
        component_labels = ["E", "N", "Z"][:num_comp] if num_comp <= 3 else list(range(num_comp))  # the sample's order
    if station_labels is not None:
        station_labels = [(i, st) for i, st in zip(loc_slice, station_labels)]
    dims = (hv.Dimension("Time", unit='s'), hv.Dimension("Station"))

    # ---- Creating plotting objects ---- #
    traces = _trace_curves(data_slice, time_slice, loc_slice, component_labels, decimate, kwargs.get('fig_size', 400), dims)
    rects = _interval_rectangles(intervals, i_trace, loc_slice, (t1, t2), clip_level, dims)
    onsets = _pick_points(picks, i_trace, loc_slice, (t1, t2), dims)

    # ---- Parameters and options ---- #
    ylims = (np.nanmin(station_loc) - dloc, np.nanmax(station_loc) + dloc)
    options = _trace_options(kwargs, num_comp, ylims, time_interval_sec, station_labels)

    # ---- Finalizing figure object ---- #
    figure = hv.Overlay((traces.opts(options['traces']),
                         rects.opts(options['rectangles']),
                         onsets.opts(options['points'])))
    figure = figure.opts(options['overlay'])

    hv.output(backend='matplotlib', fig='png')
    return figure


def _scaled_traces(data_slice, loc_slice, gain, amplitude_scale, per_station_scale, scale_func, clip, clip_height):
    """The traces scaled to the station spacing (`gain` times the smallest spacing, over one amplitude scale or one
    per station: `amplitude_scale` given or `scale_funcs`) and clipped to `clip_height` of half the spacing when
    asked; returns the traces, the spacing and the clip level."""
    multi_comp = data_slice.ndim == 3
    dloc = np.nanmin(np.diff(loc_slice)) if len(loc_slice) > 1 else 1
    dloc = dloc if dloc > 0 else 1
    scale = gain * dloc

    if not per_station_scale:
        amax = amplitude_scale or scale_funcs(abs(data_slice), scale_func, per_station_scale=per_station_scale)
        amax = np.where(amax != 0, amax, 1.0)  # remove zero divisor
    else:
        if amplitude_scale is not None:
            amax = np.expand_dims(amplitude_scale, axis=-1)
            amax = amax if not multi_comp else np.expand_dims(amax, axis=0)
        else:
            amax = scale_funcs(abs(data_slice), scale_func, per_station_scale=per_station_scale)
            amax = np.where(amax != 0, amax, 1.0)  # remove zero divisor

    data_slice = (data_slice / amax * scale)
    clip_level = dloc / 2 * clip_height  # clip level, divided by 2 (1 for UP and 1 for DOWN)
    if clip:
        data_slice[-clip_level > data_slice] = -clip_level
        data_slice[clip_level < data_slice] = clip_level
    return data_slice, dloc, clip_level


def _trace_curves(data_slice, time_slice, loc_slice, component_labels, decimate, fig_size, dims):
    """One curve per station and component at the station's location, min/max decimated to the panel's pixels
    (about `2.2 * fig_size`) unless `decimate` is off."""
    t_dim, trace_dim = dims
    multi_comp = data_slice.ndim == 3
    num_stations = data_slice.shape[-2]
    num_comp = data_slice.shape[0] if multi_comp else 1
    n_pixels = int(fig_size * 2 * 1.1)
    if time_slice.shape[-1] > LARGE_TRACE_SAMPLES and not decimate:
        warnings.warn(f"{time_slice.shape[-1]} samples per trace without decimation: the plot will be slow. "
                      "Use decimate=True (min/max envelope, the same line) or time_interval_sec.")
    traces = []
    for i in range(num_stations):  # iter over traces
        for cj in range(num_comp):  # iter over components
            j_ind = cj if multi_comp else Ellipsis  # ellipsis is for absent component axis
            trace_curve = data_slice[j_ind, i, :] + loc_slice[i]
            t_curve, trace_curve = decimate_minmax(time_slice, trace_curve, n_pixels) if decimate else (time_slice, trace_curve)
            traces.append(hv.Curve((t_curve, trace_curve),
                                   kdims=[t_dim], vdims=[trace_dim],
                                   label=component_labels[cj] if num_comp > 1 else ''))
    return hv.Overlay(traces)


def _interval_rectangles(intervals, i_trace, loc_slice, window, clip_level, dims):
    """The detected intervals of the drawn stations as boxes of the clip height around each station's location,
    clipped to the window (an empty overlay without intervals)."""
    t_dim, trace_dim = dims
    rects = []
    if intervals is not None:
        object_dtype = (intervals.dtype == object)
        indexer = (..., i_trace) + (slice(None),) * (not object_dtype)
        shape_slice = slice(None, None if object_dtype else -2)
        intervals_slice = intervals[indexer]
        shape = intervals_slice.shape[shape_slice]

        sliced_intervals = []
        intv_locy = []
        for ind in np.ndindex(shape):
            intv_i = intervals_slice[ind]
            if intv_i is not None:
                sliced_intervals.append(intervals_intersection(intv_i, reference_interval=window))
                intv_locy.append(loc_slice[ind[-1]])

        rectangles = give_rectangles(sliced_intervals, intv_locy, clip_level)
        rects.append(hv.Rectangles(rectangles, kdims=[t_dim, trace_dim, 'x2', 'y2']))
    return hv.Overlay(rects)


def _pick_points(picks, i_trace, loc_slice, window, dims):
    """The picks of the drawn stations inside the window as points at each station's location."""
    t_dim, trace_dim = dims
    t1, t2 = window
    onset_picks = np.zeros((0, 2))
    if picks is not None:
        object_dtype = (picks.dtype == object)
        indexer = (..., i_trace) + (slice(None),) * (not object_dtype)
        shape_slice = slice(None, None if object_dtype else -1)
        picks_slice = picks[indexer]
        shape = picks_slice.shape[shape_slice]

        onset_picks = []
        for ind in np.ndindex(shape):
            pi = picks_slice[ind]
            if pi is not None:
                locy = loc_slice[ind[-1]]
                p_i = pi[(t1 <= pi) & (pi <= t2)]
                onset_picks.append(np.stack([p_i, np.full_like(p_i, locy)], axis=-1))
        onset_picks = np.concatenate(onset_picks, axis=0) if onset_picks else np.empty((0, 2))
    return hv.Overlay([hv.Points(onset_picks, kdims=[t_dim, trace_dim], label='Picks')])


def _trace_options(kwargs, num_comp, ylims, time_interval_sec, station_labels):
    """The options of the traces, the interval boxes, the pick points and the overlay, from
    `kwargs` (`fig_size` 400, `color` black, `linewidth` 1, `alpha` 0.15)."""
    aspect = 2
    trace_color = kwargs.get('color', 'black') if num_comp == 1 else hv.Cycle(['red', 'blue', 'green'][:num_comp])
    linewidth = kwargs.get('linewidth', 1)
    figsize = kwargs.get('fig_size', 400)
    alpha = kwargs.get('alpha', 0.15)
    fontsize = dict(labels=15, ticks=14, title=18, legend=12)
    backend = 'matplotlib'
    traces_opts = hv.opts.Curve(color=trace_color, show_legend=True, linewidth=linewidth, backend=backend)
    rect_opts = hv.opts.Rectangles(facecolor='blue', color='blue', show_legend=True, alpha=alpha, backend=backend)
    points_opts = hv.opts.Points(marker='|', edgecolors=None, linewidth=4, show_legend=True, s=1250,
                                 backend=backend)
    overlay_opts = hv.opts.Overlay(ylim=ylims, xlim=time_interval_sec, fig_size=figsize, aspect=aspect,
                                   fontsize=fontsize, legend_position='top_right', yticks=station_labels,
                                   backend=backend)

    return dict(traces=traces_opts, rectangles=rect_opts, points=points_opts, overlay=overlay_opts)
