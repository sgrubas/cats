"""Panel builders the result plots share: the window indices, the signal curve, the likelihood
panel with its intervals, peaks, threshold and arrivals, the interval boxes and arrival lines of the denoised
panels, the weighted spectrogram, the option sets and the grid of `plot_multi`. Every builder
returns holoviews elements with the options its callers set before the item, so the figures are unchanged."""

import itertools
import warnings

import numpy as np

from cats.common.lazy_imports import hv
from cats.common.arrays import (format_index_by_dimensions, format_interval_by_limits, give_index_slice_by_limits,
                                give_rectangles)
from cats.plotting.elements import (colour_limits, decimate_minmax, page_image_hook, frequency_label,
                                    minor_ticks_hook, LARGE_TRACE_SAMPLES, CLUSTER_ID_GROUP)
from cats.plotting.figures import get_axis_limits, PANEL_ASPECT, LOG_PANEL_ASPECT
from cats.plotting.traces import detrend_func

SIGNAL_LABEL = '0. Input data: $x(t)$'
TRACE_COLUMNS = 810  # a trace of `plot` is drawn as its min/max envelope over this many columns
LIKELIHOOD_LABEL = r'Likelihood and Detection: $\mathcal{L}(t)$ and $\tilde{\alpha}(t)$'


def plot_dimensions():
    """The dimensions of the panels: time in seconds, frequency in hertz, amplitude, likelihood."""
    return (hv.Dimension('Time', unit='s'), hv.Dimension('Frequency', unit='Hz'), hv.Dimension('Amplitude'),
            hv.Dimension('Likelihood'))


def window_indices(result, ind, time_interval_sec, tf_dt_sec=None):
    """The trace index of `result` (every trace dimension, 0 by default), the window clipped to the record, and
    the slices of the window over the samples and over the frames of `tf_dt_sec` (the result's own by default)."""
    if ind is None:
        ind = (0,) * (result.signal.ndim - 1)
    ind = format_index_by_dimensions(ind=ind, shape=result.signal.shape[:-1], slice_dims=0, default_ind=0)
    time_interval_sec = format_interval_by_limits(time_interval_sec, (0, (result.time_npts - 1) * result.dt_sec))
    i_time = give_index_slice_by_limits(time_interval_sec, result.dt_sec)
    i_tf = give_index_slice_by_limits(time_interval_sec, result.tf_dt_sec if tf_dt_sec is None else tf_dt_sec)
    return ind, time_interval_sec, i_time, i_tf


def signal_options():
    """The input curve's options of the CATS plots: no x label."""
    return (hv.opts.Curve(xlabel='', backend='matplotlib'),)


def signal_curve(time, signal, dims, detrend_type='constant', label=SIGNAL_LABEL, width=None, decimate=True, opts=()):
    """A trace as a curve: detrended (`'constant'`, `'linear'`, `''` for none) and, when `width` is given, min/max
    decimated to that many pixels (`decimate=False` draws every sample and warns above `LARGE_TRACE_SAMPLES`);
    `dims` are `(time, frequency, amplitude)`, `opts` the options applied."""
    t_dim, a_dim = dims[0], dims[2]
    if detrend_type:
        detrend_type = 'linear' if detrend_type == 'linear' else 'constant'
        signal = detrend_func(signal, axis=-1, type=detrend_type)
    if width is not None:
        if decimate:
            time, signal = decimate_minmax(time, signal, width)
        elif signal.shape[-1] > LARGE_TRACE_SAMPLES:
            warnings.warn(f"{signal.shape[-1]} samples in the trace panel without decimation: the plot will be "
                          "slow. Use decimate=True (min/max envelope, the same line) or time_interval_sec.")
    curve = hv.Curve((time, signal), kdims=[t_dim], vdims=a_dim, label=label)
    return curve.opts(*opts) if opts else curve


def interval_boxes(intervals, y0, height, dims, alpha):
    """The detected intervals as boxes from `y0` up to `y0 + height` over `dims = (time, value)`."""
    t_dim, y_dim = dims
    rectangles = give_rectangles([intervals], [y0], height)
    boxes = hv.Rectangles(rectangles, kdims=[t_dim, y_dim, 't2', 'l2'])
    return boxes.opts(hv.opts.Rectangles(alpha=alpha, color='blue', linewidth=0, backend='matplotlib'))


def arrival_lines(times, dims):
    """One vertical line per arrival time over `dims = (time, value)`."""
    t_dim, y_dim = dims
    opts = hv.opts.VLine(color='black', linewidth=2, backend='matplotlib')
    return [hv.VLine(float(t), kdims=[t_dim, y_dim]).opts(opts) for t in times]


def peak_marks(peaks, dims):
    """The picked peaks `(time, value)` as spikes with a red diamond at the value (the baselines' plots)."""
    t_dim, y_dim = dims
    spikes = hv.Spikes(peaks, kdims=t_dim, vdims=y_dim)
    return spikes * hv.Scatter(peaks, kdims=t_dim, vdims=y_dim).opts(marker='D', color='r')


def likelihood_panel(tf_time, likelihood, dims, intervals=None, peaks=None, threshold=None, arrivals=(),
                     label=LIKELIHOOD_LABEL):
    """The likelihood curve with the detected intervals as boxes at half height, the picked peaks, the threshold
    line and the arrival lines, as an Overlay, and the likelihood's maximum. With `peaks` or `threshold` (the
    baselines) the elements are drawn as intervals, threshold, curve, peaks; otherwise (the CATS detector) as
    curve, intervals, arrivals. `dims = (time, likelihood)`; infinities are clipped to 1e8."""
    t_dim, L_dim = dims
    likelihood = np.nan_to_num(likelihood, posinf=1e8, neginf=-1e8)
    curve = hv.Curve((tf_time, likelihood), kdims=[t_dim], vdims=L_dim)
    lmax = np.max(likelihood)
    boxes = None
    if intervals is not None:
        interv_height = (lmax / 2) * 1.1
        boxes = interval_boxes(intervals, interv_height, interv_height, dims, alpha=0.2)
    if peaks is not None or threshold is not None:
        elements = [] if boxes is None else [boxes]
        if threshold is not None:
            elements.append(hv.HLine(threshold, kdims=[t_dim, L_dim]).opts(color='k', linestyle='--', alpha=0.7))
        elements.append(curve)
        if peaks is not None:
            elements.append(peak_marks(peaks, dims))
    else:
        elements = [curve] + ([] if boxes is None else [boxes]) + arrival_lines(arrivals, dims)
    return hv.Overlay(elements, label=label), lmax


def weighted_spectrogram(psd_figure, mask_values, background_weight, dims, label, opts=None, vdims=None):
    """The spectrogram panel's values times the weights the inverse transform uses (1 inside the mask,
    `background_weight` outside) as an element of the panel's type; `opts` a dict of options."""
    t_dim, f_dim = dims
    weights = np.where(mask_values > 0, 1.0, background_weight)
    values = psd_figure.data[psd_figure.vdims[0].name] * weights
    kwargs = dict(kdims=[t_dim, f_dim], label=label)
    if vdims is not None:
        kwargs['vdims'] = vdims
    element = type(psd_figure)((psd_figure.data[t_dim.name], psd_figure.data[f_dim.name], values), **kwargs)
    return element.opts(**opts) if opts else element


def cats_panel_options(Opts, xlim, ylim, log_axis, ticks, layout_title):
    """The option sets `(curve, spectrogram, layout)` of the CATS layouts. `Opts` is the spectrogram panels' element
    options (Image, or QuadMesh for the exact scale); all panels have the aspect `PANEL_ASPECT`. `ticks` are the
    labelled frequencies (Hz) of the log-frequency grid, None on the other scales."""
    figsize = 225
    fontsize = dict(labels=15, title=16, ticks=14, legend=10, cticks=14)
    backend = 'matplotlib'
    hooks = [] if log_axis else [page_image_hook]  # the exact scale draws a mesh, not an image
    tick_options = {}
    if ticks is not None:
        hooks.append(minor_ticks_hook)
        tick_options['yticks'] = [(np.log2(f), frequency_label(f)) for f in ticks]
    curve_opts = hv.opts.Curve(aspect=PANEL_ASPECT, fig_size=figsize, fontsize=fontsize, xlim=xlim, ylim=(None, None),
                               show_frame=True, backend=backend)
    spectr_opts = Opts(cmap='viridis_r', colorbar=True, logy=log_axis, xlim=xlim, ylim=ylim,  # norm: per panel
                       xlabel='', clabel='', aspect=LOG_PANEL_ASPECT if log_axis else PANEL_ASPECT, fig_size=figsize,
                       fontsize=fontsize, clipping_colors={'min': 'transparent'}, cbar_width=0.02, backend=backend,
                       hooks=hooks, **tick_options)
    layout_opts = hv.opts.Layout(fig_size=figsize, shared_axes=True, vspace=0.35, title=layout_title,
                                 aspect_weight=0, sublabel_format='', backend=backend)
    return curve_opts, spectr_opts, layout_opts


def baseline_options(xlim, ylim=None, spectrograms=False):
    """The matplotlib options of the baselines' layouts (STA/LTA, deep detector, PSD detector and denoiser):
    `(layout, curve, spectrogram)`, the spectrogram options None unless asked."""
    fontsize = dict(labels=15, title=16, ticks=14)
    figsize = 250
    layout_opts = hv.opts.Layout(fig_size=figsize, shared_axes=True, vspace=0.35, aspect_weight=0, sublabel_format='')
    curve_opts = hv.opts.Curve(aspect=PANEL_ASPECT, fig_size=figsize, fontsize=fontsize, xlim=xlim, show_frame=True,
                               show_legend=False)
    spectr_opts = None
    if spectrograms:
        spectr_opts = hv.opts.Image(cmap='viridis', colorbar=True, logy=True, logz=True, xlim=xlim, ylim=ylim,
                                    cbar_width=0.02, xlabel='', clabel='', aspect=LOG_PANEL_ASPECT, fig_size=figsize,
                                    fontsize=fontsize)
    return layout_opts, curve_opts, spectr_opts


def share_colours(rows, shared_colorbars='auto'):
    """Sets the limits of the logarithmic colours of the spectrogram panels `rows` (the panels of a layout from top to
    bottom, each a sequence with one element per trace) as in `colour_limits`: one decision for all rows of the same
    quantity, since amplitude and SNR have no common range, and one range for all traces of a row."""
    from matplotlib.colors import LogNorm  # with limits: without them holoviews fails on an empty panel
    quantities = {}
    for row in rows:
        quantities.setdefault(row[0].vdims[0].name, []).append(row)
    for name, same in quantities.items():
        values = [np.concatenate([np.ravel(fig.data[name]) for fig in row]) for row in same]  # what the panels show
        for row, clim in zip(same, colour_limits(values, shared_colorbars)):
            for fig in row:
                fig.opts(clim=clim, norm=LogNorm(*clim), backend='matplotlib')


def multi_grid(figs, inds, share_time_labels=True, share_vertical_axes=True, share_spectrogram_cmaps=True,
               hspace=None, vspace=None, shared_colorbars='auto'):
    """The layouts `figs` of the traces `inds` side by side (one column per trace), with the time labels on the last
    row only, the vertical axes and their limits shared along the rows, the colour limits of the spectrogram rows
    shared (`share_colours` with `shared_colorbars`) with one colorbar on the last column, and the title naming the
    traces."""
    nrows = len(figs[0])
    ncols = len(figs)

    if share_time_labels:
        for i, figs_i in enumerate(zip(*figs)):
            if i < nrows - 1:
                for fi in figs_i:
                    fi.opts(xaxis='bare')

    spectrogram_types = (hv.QuadMesh, hv.Image)  # 'exact' draws QuadMesh, the image grids draw Image

    if share_vertical_axes:
        for i, fig_i in enumerate(figs):
            if i > 0:
                fig_i.opts(hv.opts.QuadMesh(yaxis='bare'),
                           hv.opts.Image(yaxis='bare'),
                           hv.opts.Curve(yaxis='bare'))

        for i, figs_i in enumerate(zip(*figs)):
            lim = get_axis_limits(figs_i, axis_keyword='ylim')
            for fi in figs_i:
                fi.opts(ylim=lim)

    if share_spectrogram_cmaps:
        rows = [figs_i for figs_i in zip(*figs) if isinstance(figs_i[0], spectrogram_types)]  # rows of multi plot
        has_norm = lambda figs_i: 'norm' in figs_i[0].opts.get('style').kwargs  # set by `share_colours`
        share_colours(filter(has_norm, rows), shared_colorbars)
        for figs_i in itertools.filterfalse(has_norm, rows):  # cluster IDs, panels of the baselines
            shared = dict(clim=get_axis_limits(figs_i, axis_keyword='clim'))
            if figs_i[0].group == CLUSTER_ID_GROUP:  # the colours and ticks of the trace with the most clusters
                widest = max(figs_i, key=lambda fi: fi.opts['clim'][1])
                shared.update(cmap=widest.opts['cmap'], cbar_ticks=widest.opts['cbar_ticks'])
            for fi in figs_i:
                fi.opts(**shared)

        for i, fig_i in enumerate(figs):  # columns of multi plot
            if i < ncols - 1:
                fig_i.opts(hv.opts.QuadMesh(colorbar=False), hv.opts.Image(colorbar=False))

    layout_kwargs = figs[0].opts.get().kwargs
    layout_kwargs['title'] = f"Traces:  {inds}".replace('[', '').replace(']', '')
    layout_kwargs['title'] = layout_kwargs['title'].replace('),', ') ')
    layout_kwargs['fontsize'] = dict(title=22)
    fig = hv.Layout(figs).cols(nrows).opts(**layout_kwargs)

    vspace = vspace or 0.05 + 0.02 * (not share_time_labels)
    hspace = hspace or 0.025 + 0.1 * sum([not share_vertical_axes, not share_spectrogram_cmaps])

    return fig.opts(shared_axes=share_vertical_axes, vspace=vspace, hspace=hspace, transpose=True)
