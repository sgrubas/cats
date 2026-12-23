"""Spectrogram and cluster-ID panels of the plots: the log-frequency grid, the min-max decimation of
traces, the holoviews elements and their colour options."""

import warnings

import numpy as np

from cats.common.lazy_imports import hv
from cats.common.arrays import give_nonzero_limits

def scale_funcs(x, spec, per_station_scale=False):
    funcs = {'median': np.nanmedian,
             'mean': np.nanmean,
             'max': np.nanmax,
             'min': np.nanmin}

    func_names = spec.split('_')

    if len(func_names) == 1:
        func1 = funcs[func_names[0]]
        axes = (0, 2) if x.ndim == 3 else (1,)
        axes = axes if per_station_scale else None
        return func1(x, axis=axes, keepdims=True)

    elif len(func_names) == 2:
        func1 = funcs[func_names[0]]
        func2 = funcs[func_names[1]]
        x2 = func2(x, axis=-1, keepdims=True)
        if x.ndim == 3:
            x1 = func1(x2, axis=0 if per_station_scale else None, keepdims=True)
        else:
            x1 = x2 if per_station_scale else func1(x2, axis=None, keepdims=True)
        return x1

    else:
        raise ValueError(f"Invalid scale function: {spec}, max 2 is allowed")


# ------------------------------------------------------------------ spectrogram grids
# Spectrogram panels are drawn as images: a raster is what is drawn fastest, and an image
# regular in log2(frequency) with tick labels in hertz is the logarithmic axis the events' bandwidth
# scaling calls for. Placing an image on a logarithmic axis instead would be wrong: its rows are
# spaced linearly on screen. The log grid keeps every bin of the transform (no merging) unless a
# coarser resolution is asked for; the resolution is inferred from the frequency axis (355 bins per
# octave for the sample STFT, the voices per octave for a CWT log grid). The figures take the maximum
# of the bins and frames behind every pixel while drawing (`pool_to_page`).

LARGE_IMAGE_PIXELS = 4_000_000    # a panel above this warns and names the faster ways
LARGE_TRACE_SAMPLES = 2_000_000   # a trace panel above this warns
MAX_IMAGE_PIXELS = 16_000_000     # above this the frames are max-pooled to the cap, with a warning
LEAST_COVER = 0.5                 # panels whose values cover less of a common colour range get their own
FREQUENCY_SCALES = ("log", "linear", "exact")
_NOTICE = ("Spectrograms are drawn as an image on a log-frequency grid that keeps every bin (frequency_scale='log'). "
           "frequency_scale='exact' draws the transform's cells as a QuadMesh (slower, exact cell edges); "
           "frequency_scale='linear' with freq_range_Hz is the fastest view. This notice is shown once.")
_notice_shown = [False]
# categorical colours of the cluster-ID panel (matplotlib's tab10 then the light tab20 half), cycled beyond 20
CLUSTER_COLOURS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22',
                   '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94', '#f7b6d2', '#c7c7c7',
                   '#dbdb8d', '#9edae5']


CLUSTER_ID_GROUP = "ClusterID"


def cluster_id_colours(n):
    """`n` categorical colours for cluster IDs 1..n."""
    return [CLUSTER_COLOURS[k % len(CLUSTER_COLOURS)] for k in range(int(n))]


def cluster_id_options(Opts, n_ids, title=""):
    """The options of the cluster-ID panel: a discrete categorical scale of `n_ids` levels
    (two at least, so a single cluster still gets one), integer colorbar ticks, no log colours; `Opts` is
    `hv.opts.Image` or `hv.opts.QuadMesh`; the spec targets the panel's group only."""
    n = max(int(n_ids), 2)
    ticks = list(range(1, n + 1, max(n // 10, 1)))
    title = title.replace('{', '{{').replace('}', '}}')  # holoviews formats `title` with str.format
    # `n` listed colours over (0.5, n + 0.5) map ID k to colour k exactly; holoviews' `color_levels`
    # is not used: with two levels it shifted the colours by one
    clim = (0.5, n + 0.5)
    # a `Normalize` instance with the limits: with `norm=None` holoviews drops `clim` and
    # autoscales to the data, and its QuadMesh keeps the colours of that first autoscaled draw
    from matplotlib.colors import Normalize
    return Opts(CLUSTER_ID_GROUP, cbar_ticks=ticks, clim=clim, norm=Normalize(*clim), cmap=cluster_id_colours(n),
                title=title, backend='matplotlib')


def colour_limits(panels, shared_colorbars='auto'):
    """The limits `(low, high)` of the logarithmic colours of every panel, from the values `panels` they show.

    `shared_colorbars=True` gives all panels the limits of the first one, so that a colour means the same value in all
    of them; `False` gives every panel the limits of its own positive values. `'auto'` is True when the values of all
    panels lie within the limits of the first one and cover at least `LEAST_COVER` of them in decades, and else False,
    as a panel would show a few of the colours only. A panel without positive values takes the limits of the first."""
    if shared_colorbars not in ('auto', True, False):
        raise ValueError(f"shared_colorbars must be 'auto', True or False, not {shared_colorbars!r}")
    first = give_nonzero_limits(panels[0])
    limits = [first] + [give_nonzero_limits(values, initials=first) for values in panels[1:]]
    if shared_colorbars == 'auto':
        shared_colorbars = all(low >= first[0] and high <= first[1]
                               and np.log(high / low) >= LEAST_COVER * np.log(first[1] / first[0])
                               for low, high in limits)
    return [first] * len(limits) if shared_colorbars else limits


def _ids_to_float(Z):
    """Cluster-ID map as float32 with NaN where there is no cluster (ID <= 0), drawn transparent."""
    out = np.asarray(Z).astype(np.float32)
    out[np.asarray(Z) <= 0] = np.nan
    return out


def plotting_notice():
    """Prints the choice of spectrogram drawings once per session."""
    if not _notice_shown[0]:
        print(_NOTICE)
        _notice_shown[0] = True


def log_frequency_grid(frequencies, bins_per_octave=None):
    """Grid regular in log2(frequency) that keeps every positive bin of `frequencies`.

    Arguments:
        frequencies : np.ndarray (Nf,) : bin centres in Hz, ascending or descending, zero allowed (dropped)
        bins_per_octave : int | None : resolution; None infers the finest relative spacing of the axis
            (`ceil(1 / min log2(f[k+1] / f[k])) + 1`), which makes every bin land on its own rows

    Returns:
        centres : np.ndarray (n_rows,) : log2 of the grid frequencies
        source_rows : np.ndarray (n_rows,) : row of `frequencies` nearest to every grid row
        bins_per_octave : int : the resolution used
        lossless : bool : True when every positive bin is represented (no merging)
    """
    f = np.asarray(frequencies, dtype=np.float64)
    positive = np.flatnonzero(f > 0)
    if len(positive) < 2:
        raise ValueError("a log-frequency grid needs at least two positive frequencies")
    order = positive[np.argsort(f[positive])]
    log_f = np.log2(f[order])
    spacing = np.diff(log_f)
    inferred = int(np.ceil(1.0 / spacing[spacing > 0].min() * (1 - 1e-9))) + 1  # tolerance: 1/16 is not exact in floats
    bins_per_octave = inferred if bins_per_octave is None else int(bins_per_octave)
    n_rows = int(np.ceil((log_f[-1] - log_f[0]) * bins_per_octave)) + 1
    centres = np.linspace(log_f[0], log_f[-1], n_rows)
    nearest = np.clip(np.searchsorted(log_f, centres), 1, len(log_f) - 1)
    left_is_nearer = (centres - log_f[nearest - 1]) <= (log_f[nearest] - centres)
    nearest = np.where(left_is_nearer, nearest - 1, nearest)
    source_rows = order[nearest]
    lossless = len(np.unique(source_rows)) == len(order)
    return centres, source_rows, bins_per_octave, lossless


def to_log_grid(Z, source_rows, ids=False):
    """`Z (..., Nf, Nt)` on the log grid: a gather of rows when the grid is lossless; when several rows of
    `Z` fall on one grid row (a coarser grid was requested) the row takes their maximum, for cluster-ID maps
    (`ids=True`) the largest ID."""
    gathered = Z[..., source_rows, :]
    if np.all(np.abs(np.diff(source_rows)) <= 1):
        return gathered  # no row of `Z` between two grid rows is left out
    before = np.concatenate([source_rows[:1], source_rows[:-1]])
    after = np.concatenate([source_rows[1:], source_rows[-1:]])
    below, above = (before, after) if source_rows[-1] >= source_rows[0] else (after, before)  # a descending axis
    first = np.minimum(source_rows, below + 1)  # the grid row takes all the rows between its neighbours' sources
    last = np.maximum(source_rows, above - 1)
    for k in np.flatnonzero(last > first):
        gathered[..., k, :] = np.max(Z[..., first[k]:last[k] + 1, :], axis=-2)
    return gathered


def pool_maximum(values, shape):
    """Maximum of `values (n_rows, n_columns)` over the blocks that divide it evenly into `shape`. An axis that is
    not longer than asked stays as it is; masked values and NaN are left out, a block of nothing else is NaN."""
    pooled = np.ma.filled(np.ma.asarray(values, dtype=np.result_type(values, np.float32)), -np.inf)
    for axis, n in enumerate(shape):
        size = pooled.shape[axis]
        if n < size:
            pooled = np.fmax.reduceat(pooled, np.arange(n) * size // n, axis=axis)
    return np.where(np.isneginf(pooled), np.nan, pooled)


def pool_to_page(image):
    """Makes the matplotlib image `image` (an `AxesImage` with `interpolation='nearest'`) show the maximum of the
    values behind every pixel of the page. matplotlib itself draws one of them and drops the others: a line of one
    frequency bin or an event of a few frames in a long record could be missing from the figure, and every drawing
    coloured the whole array. The data of `image` stay complete; another dpi or a zoom pools them anew."""
    from matplotlib.image import AxesImage
    if "make_image" in vars(image):  # done before: holoviews runs its hooks at every frame
        return
    draw_all, last = image.make_image, {}

    def make_image(renderer, magnification=1.0, unsampled=False):
        values, box = image.get_array(), image.get_window_extent()
        shape = tuple(min(n, max(int(abs(pixels) * magnification), 1))
                      for n, pixels in zip(values.shape, (box.height, box.width)))
        if unsampled or values.ndim != 2 or shape == values.shape or not image.get_transform().is_affine:
            return draw_all(renderer, magnification, unsampled)
        if last.get("values") is not values or last["shape"] != shape:
            last.update(values=values, shape=shape, pooled=pool_maximum(values, shape))
        page = AxesImage(image.axes, cmap=image.cmap, norm=image.norm, interpolation="nearest", origin=image.origin,
                         extent=image.get_extent())
        page.update_from(image)  # the transform, the clipping and the transparency
        page.set_data(last["pooled"])
        return page.make_image(renderer, magnification)

    image.make_image = make_image


def page_image_hook(plot, element):
    """`pool_to_page` as a holoviews hook of the matplotlib spectrogram panels."""
    pool_to_page(plot.handles["artist"])


def frequency_ticks(f_low, f_high):
    """The ticks of a logarithmic frequency axis over `[f_low, f_high]` Hz, as `(labelled, minor)` arrays in Hz.

    The powers of 10 are labelled and their multiples 2 to 9 are minor ticks. A band with fewer than two powers of 10
    is labelled at 1, 2, 5 per decade instead, then at every multiple, then at about four regular steps."""
    decades = 10.0 ** np.arange(np.floor(np.log10(f_low)), np.ceil(np.log10(f_high)) + 1)

    def inside(values):
        return values[(values >= f_low * (1 - 1e-9)) & (values <= f_high * (1 + 1e-9))]

    for multiples in ((1,), (1, 2, 5), range(1, 10)):
        labelled = inside(np.outer(decades, multiples).ravel())
        if len(labelled) > 1:
            break
    else:
        step = (f_high - f_low) / 4
        magnitude = 10.0 ** np.floor(np.log10(step))
        step = magnitude * next(m for m in (1, 2, 5, 10) if m * magnitude >= step)
        labelled = np.arange(np.ceil(f_low / step - 1e-9), np.floor(f_high / step + 1e-9) + 1) * step
    minor = inside(np.outer(decades, range(1, 10)).ravel())
    return labelled, minor[~np.isclose(minor[:, None], labelled).any(axis=1)]


def frequency_label(frequency):
    """`frequency` in Hz as a power of 10 in mathtext: 100 is 10^2 and 20 is 2 x 10^1."""
    exponent = int(np.floor(np.log10(frequency) + 1e-9))
    factor = f"{frequency / 10.0 ** exponent:.4g}"
    return f"$10^{{{exponent}}}$" if factor == "1" else f"${factor}\\times10^{{{exponent}}}$"


def set_minor_frequency_ticks(ax):
    """The minor ticks of `frequency_ticks` on the log2 vertical axis of a matplotlib panel, for its limits."""
    _, minor = frequency_ticks(*np.exp2(sorted(ax.get_ylim())))
    ax.set_yticks(np.log2(minor), minor=True)


def minor_ticks_hook(plot, element):
    """`set_minor_frequency_ticks` as a holoviews hook of the matplotlib spectrogram panels. It also hides the labels of
    the given frequency ticks under `yaxis='bare'`, which holoviews does for its own ticks only."""
    set_minor_frequency_ticks(plot.handles["axis"])
    if plot.yaxis == 'bare':
        plot.handles["axis"].tick_params(axis='y', labelleft=False)


def decimate_minmax(time, values, n_pixels):
    """Min/max envelope of `values (N,)` at about two samples per pixel: every pixel column keeps its true
    minimum and maximum in their time order, so the drawn line is the same; unchanged when `N <= 2 n_pixels`."""
    values = np.asarray(values)
    time = np.asarray(time)
    n = values.shape[-1]
    q = int(np.ceil(n / max(int(n_pixels), 1)))
    if q < 2:
        return time, values
    n_bins = int(np.ceil(n / q))
    pad = n_bins * q - n
    padded = np.concatenate([values, np.full(pad, np.nan, dtype=values.dtype)]) if pad else values
    blocks = padded.reshape(n_bins, q)
    lo = np.nanargmin(blocks, axis=1) + np.arange(n_bins) * q
    hi = np.nanargmax(blocks, axis=1) + np.arange(n_bins) * q
    idx = np.sort(np.concatenate([lo, hi]))
    return time[idx], values[idx]


def spectrogram_element(tf_time, frequencies, Z, frequency_scale="log", freq_range_Hz=None, bins_per_octave=None,
                        kdims=None, vdims=None, label="", ids=False):
    """One spectrogram panel as a holoviews element.

    `frequency_scale='log'`: `hv.Image` regular in log2(frequency) (see `log_frequency_grid`), ticks in Hz;
    `'linear'`: `hv.Image` on the native grid sliced to `freq_range_Hz`; `'exact'`: `hv.QuadMesh` of the
    transform's cells. Returns `(element, info)` with `info` holding `ticks` (Hz, to label), `ylim`, `scale`, `bins_per_octave`,
    `lossless`, `pooling` (the frame max-pooling factor above `MAX_IMAGE_PIXELS`, 1 otherwise).
    """
    if frequency_scale not in FREQUENCY_SCALES:
        raise ValueError(f"frequency_scale must be one of {FREQUENCY_SCALES}, got {frequency_scale!r}")
    f = np.asarray(frequencies, dtype=np.float64)
    tf_time = np.asarray(tf_time, dtype=np.float64)
    f_low, f_high = freq_range_Hz if freq_range_Hz is not None else (f[f > 0].min(), f.max())
    info = {"scale": frequency_scale, "bins_per_octave": None, "lossless": True, "pooling": 1, "ticks": None}
    # the cluster-ID panel has its own holoviews group so that its categorical options (see `cluster_id_options`)
    # survive the layout-wide spectrogram options (colormap, log colours) applied by the plot methods
    group = {"group": CLUSTER_ID_GROUP} if ids else {}
    if frequency_scale == "exact":
        keep = f > 0
        Zk = _ids_to_float(Z[keep]) if ids else Z[keep]
        element = hv.QuadMesh((tf_time, f[keep], Zk), kdims=kdims, vdims=vdims, label=label, **group)
        info["ylim"] = (max(f_low, f[keep].min()), f_high)
        return element, info
    if frequency_scale == "linear":
        keep = (f >= f_low) & (f <= f_high)
        y, Zs = f[keep], Z[keep]
        info["ylim"] = (f_low, f_high)
    else:
        centres, source_rows, bpo, lossless = log_frequency_grid(f, bins_per_octave)
        keep = (2.0 ** centres >= f_low) & (2.0 ** centres <= f_high)
        y, Zs = centres[keep], to_log_grid(Z, source_rows[keep], ids=ids)
        info.update(bins_per_octave=bpo, lossless=lossless, ticks=frequency_ticks(f_low, f_high)[0],
                    ylim=(float(y[0]), float(y[-1])))
    n_pixels = Zs.shape[-2] * Zs.shape[-1]
    if n_pixels > MAX_IMAGE_PIXELS:
        q = int(np.ceil(n_pixels / MAX_IMAGE_PIXELS))
        warnings.warn(f"the {Zs.shape[-2]} x {Zs.shape[-1]} panel exceeds {MAX_IMAGE_PIXELS:.0e} pixels; its frames "
                      f"are max-pooled by {q}. Use time_interval_sec, frequency_scale='linear' with freq_range_Hz, "
                      "or a coarser bins_per_octave for a lossless view.")
        n_frames = Zs.shape[-1] // q
        Zs = Zs[..., :n_frames * q].reshape(Zs.shape[:-1] + (n_frames, q)).max(axis=-1)
        tf_time = tf_time[:n_frames * q].reshape(n_frames, q).mean(axis=-1)
        info["pooling"] = q
    elif n_pixels > LARGE_IMAGE_PIXELS:
        warnings.warn(f"the {Zs.shape[-2]} x {Zs.shape[-1]} panel is large ({n_pixels:.1e} pixels): the plot will be "
                      "slow. Faster: time_interval_sec, frequency_scale='linear' with freq_range_Hz, or a coarser "
                      "bins_per_octave.")
    if ids:
        Zs = _ids_to_float(Zs)
    element = hv.Image((tf_time, y, Zs), kdims=kdims, vdims=vdims, label=label, **group)
    return element, info


