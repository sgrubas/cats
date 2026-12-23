"""Direct matplotlib rendering of a holoviews layout (`FigureBuilder`, `figure_from_layout`): the panels are
drawn into one figure whose axes are reused between figures of the same structure."""

from itertools import product

import numpy as np

from cats.common.lazy_imports import hv
from cats.plotting.elements import pool_to_page, set_minor_frequency_ticks

# ------------------------------------------------------------------ direct matplotlib figure
# holoviews' matplotlib layout draws the whole figure several times while placing the panels and the colorbars: about
# 2 s for the sample `plot()`. Drawing the same panels straight into one matplotlib figure takes 0.5 s, and saving many
# windows (`save_all_segments_to_file`) reuses the figure and its axes between windows of the same structure.

PANEL_ASPECT = 4  # width over height of every panel of the `plot` methods: one value gives equal widths and heights
# the same for a panel with a logarithmic vertical axis: holoviews measures such an axis in natural logarithms and
# matplotlib in decades, which divides the height by ln 10
LOG_PANEL_ASPECT = PANEL_ASPECT / np.log(10)


def _element_options(element, group):
    try:
        return dict(element.opts.get(group=group, backend='matplotlib').kwargs)
    except Exception:
        return {}


def _options(element):
    return {**_element_options(element, 'plot'), **_element_options(element, 'style')}


def _colour(options, default):
    """A matplotlib colour from the element's style options (holoviews' `Cycle` objects fall back to `default`)."""
    colour = options.get('color', default)
    return colour if isinstance(colour, (str, tuple)) else default


def _grid_arrays(element):
    """`x (Nx,)`, `y (Ny,)`, `Z (Ny, Nx)` of an `hv.Image` or `hv.QuadMesh`."""
    kdims, vdim = element.kdims, element.vdims[0]
    x = np.asarray(element.data[kdims[0].name]).ravel()
    y = np.asarray(element.data[kdims[1].name]).ravel()
    Z = np.asarray(element.data[vdim.name])
    if Z.shape != (len(y), len(x)):
        Z = Z.T
    return x, y, Z


def _edges(c):
    """Cell edges around the centres `c` for `pcolormesh`."""
    c = np.asarray(c, dtype=float)
    if len(c) == 1:
        return np.array([c[0] * 0.999, c[0] * 1.001])
    mid = 0.5 * (c[1:] + c[:-1])
    return np.concatenate([[2 * c[0] - mid[0]], mid, [2 * c[-1] - mid[-1]]])


def _extent(x, y):
    dx = x[1] - x[0] if len(x) > 1 else 1.0
    dy = y[1] - y[0] if len(y) > 1 else 1.0
    return (x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2)


def _image_colours(options):
    """Colormap, norm, `discrete` (categorical levels) and `log_colours` of a spectrogram element."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, Normalize
    clim = tuple(options.get('clim', (None, None)))
    cmap_option = options.get('cmap', 'viridis')
    discrete = isinstance(cmap_option, (list, tuple))  # a list of colours: categorical levels (cluster IDs)
    cmap = ListedColormap(list(cmap_option)) if discrete else plt.get_cmap(cmap_option)
    cmap = cmap.with_extremes(bad=(0, 0, 0, 0))  # NaN transparent, as in holoviews
    if options.get('clipping_colors', {}).get('min') == 'transparent':
        cmap = cmap.with_extremes(under=(0, 0, 0, 0))
    norm_option = options.get('norm')
    log_colours = (isinstance(norm_option, LogNorm) or norm_option == 'log' or options.get('logz', False)) \
        and not discrete
    if log_colours:
        clim = tuple(None if v is None else float(np.log10(v)) for v in clim)
    if discrete:
        levels = int(options.get('color_levels', cmap.N))
        norm = BoundaryNorm(np.linspace(clim[0], clim[1], levels + 1), cmap.N)
    else:
        norm = Normalize(*clim)
    return cmap, norm, discrete, log_colours


def _image_values(Z, log_colours):
    """The array an image or mesh shows: log10 of the values under log colours (a linear norm on log10 values
    instead of `LogNorm`: matplotlib applies a non-linear norm to the full-resolution array before resampling,
    1.5 s of the 2.2 s PNG save of the sample's log image, the linear one after), NaN masked."""
    if log_colours:
        with np.errstate(divide='ignore', invalid='ignore'):
            Z = np.log10(Z, dtype=np.float32)
    return np.ma.masked_invalid(Z)


def _colorbar_ticks(colorbar, mappable, options, discrete, log_colours):
    from matplotlib import ticker
    if log_colours:  # tick labels as powers of ten; plain values when the range is under two decades
        lo, hi = mappable.get_clim()
        wide = (hi - lo) >= 2
        colorbar.locator = ticker.MaxNLocator(nbins=6, integer=wide)
        colorbar.formatter = ticker.FuncFormatter(
            lambda v, _: f'$10^{{{int(round(v))}}}$' if wide else f'{10 ** v:.3g}')
        colorbar.update_ticks()
    elif discrete:  # integer ticks at the levels
        levels = mappable.cmap.N
        ticks = options.get('cbar_ticks') or list(range(1, levels + 1))
        colorbar.set_ticks([float(t) for t in ticks])
        colorbar.set_ticklabels([str(int(t)) for t in ticks])


def _draw_element(ax, fig, element, options, fontsize):
    """Draws one holoviews element of a `CATSResult.plot` panel onto `ax`; returns a record of its artists
    (`kind`, `artist`, `colorbar`) for `FigureBuilder` to update in place later."""
    from matplotlib.patches import Rectangle

    if isinstance(element, hv.Curve):
        x, y = element.dimension_values(0), element.dimension_values(1)
        line, = ax.plot(x, y, lw=options.get('linewidth', 1), color=_colour(options, 'k'))
        return dict(kind='curve', artist=line)
    if isinstance(element, (hv.Image, hv.QuadMesh)):
        x, y, Z = _grid_arrays(element)
        cmap, norm, discrete, log_colours = _image_colours(options)
        values = _image_values(Z, log_colours)
        if isinstance(element, hv.Image):
            mappable = ax.imshow(values, origin='lower', aspect='auto', interpolation='nearest', norm=norm, cmap=cmap,
                                 extent=_extent(x, y))
            pool_to_page(mappable)
            kind = 'image'
        else:
            mappable = ax.pcolormesh(_edges(x), _edges(y), values, norm=norm, cmap=cmap, shading='flat', rasterized=True)
            kind = 'mesh'
        colorbar = None
        if options.get('colorbar', False):
            cax = ax.inset_axes([1.01, 0.0, 0.015, 1.0])  # outside the axes, so every panel keeps the same width
            colorbar = fig.colorbar(mappable, cax=cax)
            _colorbar_ticks(colorbar, mappable, options, discrete, log_colours)
            cax.tick_params(labelsize=fontsize)
        return dict(kind=kind, artist=mappable, colorbar=colorbar)
    if isinstance(element, hv.Rectangles):
        rows = element.dimension_values(0), element.dimension_values(1), element.dimension_values(2), element.dimension_values(3)
        patches = [ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=_colour(options, 'blue'),
                                          alpha=options.get('alpha', 0.2), linewidth=0))
                   for x0, y0, x1, y1 in zip(*rows)]
        return dict(kind='rectangles', artist=patches)
    if isinstance(element, hv.VLine):
        return dict(kind='vline', artist=ax.axvline(element.x, color=_colour(options, 'k'), lw=options.get('linewidth', 2)))
    if isinstance(element, hv.Points):
        pts = element.dimension_values(0), element.dimension_values(1)
        return dict(kind='points', artist=ax.scatter(*pts, marker='|', s=400, color='k'))
    return dict(kind='none', artist=None)


def _update_element(ax, record, element, options):
    """Puts the data of `element` into the artists of `record` (same element type); False when the panel needs
    a rebuild (a categorical scale with another number of levels)."""
    from matplotlib.patches import Rectangle
    kind, artist = record['kind'], record['artist']
    if kind == 'curve':
        artist.set_data(element.dimension_values(0), element.dimension_values(1))
        return True
    if kind in ('image', 'mesh'):
        x, y, Z = _grid_arrays(element)
        cmap, norm, discrete, log_colours = _image_colours(options)
        if discrete and (artist.cmap.N != cmap.N or list(artist.cmap.colors) != list(cmap.colors)):
            return False
        values = _image_values(Z, log_colours)
        if kind == 'image':
            artist.set_data(values)
            artist.set_extent(_extent(x, y))
        else:  # a mesh's cell edges change with the window: a new mesh under the same colorbar
            artist.remove()
            artist = ax.pcolormesh(_edges(x), _edges(y), values, norm=artist.norm, cmap=artist.cmap, shading='flat',
                                   rasterized=True)
            record['artist'] = artist
        if not discrete:
            artist.set_clim(norm.vmin, norm.vmax)
        if record['colorbar'] is not None:
            record['colorbar'].update_normal(artist)  # after the limits: a colorbar does not follow a new mesh
            _colorbar_ticks(record['colorbar'], artist, options, discrete, log_colours)
        return True
    if kind == 'rectangles':
        for patch in artist:
            patch.remove()
        rows = element.dimension_values(0), element.dimension_values(1), element.dimension_values(2), element.dimension_values(3)
        record['artist'] = [ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=_colour(options, 'blue'),
                                                   alpha=options.get('alpha', 0.2), linewidth=0))
                            for x0, y0, x1, y1 in zip(*rows)]
        return True
    if kind == 'vline':
        artist.remove()
        record['artist'] = ax.axvline(element.x, color=_colour(options, 'k'), lw=options.get('linewidth', 2))
        return True
    if kind == 'points':
        artist.remove()
        pts = element.dimension_values(0), element.dimension_values(1)
        record['artist'] = ax.scatter(*pts, marker='|', s=400, color='k')
        return True
    return True


def _layout_cells(layout):
    """The panels of a `plot` or `plot_multi` layout on holoviews' grid: `(rows, cols)`, `[(row, col, panel)]`,
    the layout title. `plot_multi` lays the traces out trace-major with `cols(n_panels)` and `transpose=True`,
    so the traces become the columns and the panels the rows."""
    items = list(layout) if isinstance(layout, hv.Layout) else [layout]
    n = len(items)
    max_cols = getattr(layout, '_max_cols', None) or n
    cols = max(1, min(n, max_cols))
    rows = int(np.ceil(n / cols))
    layout_options = {}
    if isinstance(layout, hv.Layout):
        try:
            layout_options = dict(layout.opts.get(backend='matplotlib').kwargs)
        except Exception:
            layout_options = {}
    transpose = bool(layout_options.get('transpose', False))
    cells = []
    for k, item in enumerate(items):
        r, c = divmod(k, cols)
        cells.append((c, r, item) if transpose else (r, c, item))
    shape = (cols, rows) if transpose else (rows, cols)
    return shape, cells, layout_options.get('title', '') or ''


def _panel_elements(panel):
    return list(panel.values()) if isinstance(panel, hv.Overlay) else [panel]


def _is_annotation(element):
    """Interval boxes, pick lines and points: their number changes from window to window, so they are removed and
    drawn again on every update instead of being updated in place."""
    return isinstance(element, (hv.Rectangles, hv.VLine, hv.Points))


def _layout_signature(layout):
    """What must stay the same for a figure to be updated in place instead of rebuilt."""
    shape, cells, title = _layout_cells(layout)
    signature = [shape, bool(title)]
    for row, col, panel in cells:
        elements = _panel_elements(panel)
        options = _options(elements[0]) if elements else {}
        cmap = options.get('cmap')
        signature.append((row, col, tuple(type(el).__name__ for el in elements if not _is_annotation(el)), repr(cmap),
                          bool(options.get('colorbar', False)), bool(options.get('logy', False)),
                          options.get('xaxis'), options.get('yaxis'), options.get('yticks') is not None))
    return tuple(signature)


class FigureBuilder:
    """Draws `CATSResult.plot` and `plot_multi` layouts straight into one matplotlib figure, reusing the figure
    and its axes between layouts of the same structure (the windows of `save_all_segments_to_file`).

    One axes per panel on holoviews' grid (traces as columns for `plot_multi`), shared time axis, the image
    or mesh of every spectrogram with its colorbar and log colour scale (a discrete categorical scale for the
    cluster-ID panel), the curves, interval boxes and pick lines, hertz tick labels on the log grid, bare axes
    and shared colorbars as set by `plot_multi`; titles centred, every text at `fontsize` points.

    `draw(layout)` returns the figure: built on the first call, updated in place afterwards while the
    signature (grid, element types, colormaps, colorbars, axes) is unchanged, rebuilt otherwise.
    `close()` releases it.
    """

    def __init__(self, dpi=100, fontsize=11, width_in=12.0, panel_height_in=2.4):
        self.dpi, self.fontsize, self.width_in, self.panel_height_in = dpi, fontsize, width_in, panel_height_in
        self.fig = None
        self.signature = None
        self.panels = []  # per cell: dict(ax, records, elements_kind)

    def draw(self, layout):
        signature = _layout_signature(layout)
        if self.fig is not None and signature == self.signature and self._update(layout):
            return self.fig
        self.close()
        self._build(layout)
        self.signature = signature
        return self.fig

    def close(self):
        if self.fig is not None:
            import matplotlib.pyplot as plt
            plt.close(self.fig)
        self.fig, self.signature, self.panels = None, None, []

    # -- building
    def _build(self, layout):
        import matplotlib.pyplot as plt
        (rows, cols), cells, title = _layout_cells(layout)
        column_width = self.width_in if cols == 1 else max(5.0, self.width_in * 0.6)
        width = column_width * cols
        height = self.panel_height_in * rows + (0.5 if title else 0.0)
        fig, axes = plt.subplots(rows, cols, figsize=(width, height), dpi=self.dpi, sharex=True, squeeze=False)
        fig.subplots_adjust(left=0.9 / width, right=1 - 1.2 / width, bottom=0.6 / height,
                            top=1 - (0.3 + 0.45 * bool(title)) / height, hspace=0.4,
                            wspace=0.08)  # fixed margins: the constrained layout engine costs 0.4 s per save
        if title:
            fig.suptitle(title, fontsize=self.fontsize + 2)
        self.fig, self.panels = fig, []
        used = np.zeros((rows, cols), bool)
        for row, col, panel in cells:
            ax = axes[row, col]
            used[row, col] = True
            elements = _panel_elements(panel)
            records = [_draw_element(ax, fig, element, _options(element), self.fontsize)
                       for element in elements if not _is_annotation(element)]
            annotations = [_draw_element(ax, fig, element, _options(element), self.fontsize)
                           for element in elements if _is_annotation(element)]
            self.panels.append(dict(ax=ax, records=records, annotations=annotations, last_row=row == rows - 1))
            self._style_axes(ax, panel, elements, row == rows - 1)
        for ax in axes[~used]:
            ax.set_visible(False)

    def _style_axes(self, ax, panel, elements, last_row):
        options = next((o for o in (_options(el) for el in elements) if o), {})
        label = panel.label or (elements[0].label if elements else '')
        ax.set_title(label, fontsize=self.fontsize)
        if options.get('logy'):
            ax.set_yscale('log')
        self._limits(ax, options, elements)
        if options.get('yticks') is not None:
            positions, labels = zip(*options['yticks'])
            ax.set_yticks(positions)
            ax.set_yticklabels(labels)
            set_minor_frequency_ticks(ax)
        first = elements[0] if elements else None
        ylabel = (first.vdims[0].pprint_label if isinstance(first, hv.Curve) and first.vdims
                  else (first.kdims[1].pprint_label if first is not None and len(first.kdims) > 1 else ''))
        ax.set_ylabel(ylabel, fontsize=self.fontsize)
        ax.tick_params(labelsize=self.fontsize)
        ax.yaxis.get_offset_text().set_fontsize(self.fontsize)
        ax.grid(False)
        if options.get('yaxis') == 'bare':  # `plot_multi`: shared vertical axes, labels on the first column only
            ax.tick_params(labelleft=False)
            ax.set_ylabel('')
        if last_row and options.get('xaxis') != 'bare':
            ax.set_xlabel(panel.kdims[0].pprint_label if panel.kdims else 'Time (s)', fontsize=self.fontsize)
        else:
            ax.tick_params(labelbottom=False)

    @staticmethod
    def _limits(ax, options, elements):
        xlim = options.get('xlim')
        if xlim is not None and all(v is not None for v in xlim):
            ax.set_xlim(*xlim)
        ylim = options.get('ylim')
        if ylim is not None and all(v is not None for v in ylim):
            ax.set_ylim(*ylim)
        elif elements and isinstance(elements[0], hv.Curve):
            ax.relim()
            ax.autoscale_view(scalex=False)

    # -- updating in place
    def _update(self, layout):
        _, cells, _ = _layout_cells(layout)
        for entry, (row, col, panel) in zip(self.panels, cells):
            ax, elements = entry['ax'], _panel_elements(panel)
            core = [el for el in elements if not _is_annotation(el)]
            if len(core) != len(entry['records']):
                return False
            for record, element in zip(entry['records'], core):
                if not _update_element(ax, record, element, _options(element)):
                    return False
            for record in entry['annotations']:
                for artist in (record['artist'] if isinstance(record['artist'], list) else [record['artist']]):
                    if artist is not None:
                        artist.remove()
            entry['annotations'] = [_draw_element(ax, self.fig, element, _options(element), self.fontsize)
                                    for element in elements if _is_annotation(element)]
            self._style_axes(ax, panel, elements, entry['last_row'])
        return True


def figure_from_layout(layout, dpi=100, width_in=12.0, panel_height_in=2.4, fontsize=11):
    """A matplotlib Figure drawn directly from the panels of a `CATSResult.plot` or `plot_multi` layout
    (`FigureBuilder`, one figure, no reuse). Returns the figure; save it with `fig.savefig(...)`."""
    return FigureBuilder(dpi=dpi, fontsize=fontsize, width_in=width_in, panel_height_in=panel_height_in).draw(layout)


def populate_index(ind, shape, multi_axis=None):
    multi_plot = isinstance(multi_axis, (int, tuple))
    if multi_plot:
        multi_axis = (multi_axis,) if isinstance(multi_axis, int) else multi_axis

    if ind is None:
        ind = tuple(list(range(di)) for di in shape)

    if isinstance(ind, tuple):
        dims = []
        for i, (dim_j, di) in zip(ind, enumerate(shape)):
            if i is None:
                dim_iter = list(range(di))
            elif isinstance(i, int):
                dim_iter = [i]
            elif isinstance(i, slice):
                dim_iter = list(range(i.start or 0, i.stop or di, i.step or 1))
            elif isinstance(i, (list, tuple)):
                dim_iter = i
            else:
                raise ValueError(f"Unknown type of index identifier {i}")
            dims.append(dim_iter)

        if multi_plot:
            for m_i in multi_axis:
                dims[m_i] = [dims[m_i]]

        ind = [index for index in product(*dims)]

    if multi_plot:
        for i, ind_i in enumerate(ind):
            ind[i] = populate_index(ind_i, shape, None)
    else:
        if not (isinstance(ind, list) and ('int' in np.r_[ind].dtype.name)):
            raise TypeError("expected isinstance(ind, list) and ('int' in np.r_[ind].dtype.name)")

    return ind


def get_axis_limits(figures, axis_keyword='xlim'):
    lim_min, lim_max = [], []

    for fi in figures:
        cmin, cmax = fi.opts.get().kwargs.get(axis_keyword, (None, None))
        if (cmin is not None) and (not np.isnan(cmin)):
            lim_min.append(cmin)
        if (cmax is not None) and (not np.isnan(cmax)):
            lim_max.append(cmax)

    limits = (np.min(lim_min) if len(lim_min) > 0 else None,
              np.max(lim_max) if len(lim_max) > 0 else None)

    return limits
