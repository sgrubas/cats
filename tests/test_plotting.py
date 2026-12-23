"""Spectrogram grids and trace decimation of the plots, and the plot methods."""

import warnings

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")  # the core install has no plotting extras
matplotlib.use("Agg")  # the renders below must not open a window

import cats
from cats.core import plottingutils as pu
from tests.regression_utils import load_model

hv = pytest.importorskip("holoviews")


@pytest.fixture(scope="module")
def results():
    sample = cats.import_sample_data()
    x, dt = sample["data"][..., :30000], float(sample["dt"])
    detector = load_model("detector", dt)
    detection = detector.detect(x, verbose=False, full_info="plot")
    denoising = load_model("denoiser", dt).denoise(x, verbose=False, full_info="plot")
    return detection, denoising, detector


# ----------------------------------------------------------------------------- grids
def test_log_grid_is_lossless_for_the_stft_axis(results):
    f = results[0].frequencies
    centres, rows, bpo, lossless = pu.log_frequency_grid(f)
    assert lossless and bpo == int(np.ceil(1 / np.log2(f[-1] / f[-2]))) + 1  # the finest spacing is at the top
    assert set(rows) == set(np.flatnonzero(f > 0))  # every positive bin has rows, the zero bin none
    assert np.allclose(np.diff(centres), np.diff(centres)[0])  # regular in log2 f
    Z = np.random.default_rng(0).random((len(f), 7)).astype(np.float32)
    Zlog = pu.to_log_grid(Z, rows)
    assert Zlog.shape == (len(rows), 7) and np.array_equal(Zlog, Z[rows])  # a gather, no arithmetic


def test_log_grid_of_a_cwt_log_scale_is_native():
    nv = 16
    f = 100.0 * 2.0 ** (-np.arange(0, 5 * nv) / nv)  # descending, as CWT frequencies
    centres, rows, bpo, lossless = pu.log_frequency_grid(f)
    assert lossless and bpo == nv + 1 and len(centres) == int(np.ceil((5 - 1 / nv) * bpo)) + 1
    assert np.array_equal(np.sort(np.unique(rows)), np.arange(len(f)))


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("bins_per_octave, first_row", [(4, 0), (16, 0), (4, 20)])
def test_coarser_grid_merges_by_maximum(descending, bins_per_octave, first_row):
    f = np.linspace(1.0, 64.0, 64)[::-1 if descending else 1]
    centres, rows, bpo, lossless = pu.log_frequency_grid(f, bins_per_octave=bins_per_octave)
    assert not lossless and bpo == bins_per_octave
    rows = rows[first_row:]  # a range of the frequencies: from grid row 20 on, every row has a bin of its own
    lines = np.eye(64, dtype=np.float32)  # frame k: a line of one bin, k
    grid = pu.to_log_grid(lines, rows)
    inside = slice(rows.min(), rows.max() + 1)
    assert (grid.max(axis=0)[inside] == 1).all()  # no bin of the range is lost
    assert (grid >= lines[rows]).all() and ((grid == 0) | (grid == 1)).all()


def test_pool_maximum():
    values = np.ma.masked_invalid(np.array([[1.0, 2.0, np.nan, np.nan, 5.0], [0.0, 7.0, np.nan, np.nan, 3.0]]))
    pooled = pu.pool_maximum(values, (2, 3))  # blocks of 1, 2 and 2 columns
    assert np.array_equal(pooled, [[1.0, 2.0, 5.0], [0.0, 7.0, 3.0]], equal_nan=True)
    assert np.array_equal(pu.pool_maximum(values, (1, 5)), [[1.0, 7.0, np.nan, np.nan, 5.0]], equal_nan=True)
    assert np.array_equal(pu.pool_maximum(values, (9, 9)), values.filled(np.nan), equal_nan=True)  # never stretched


def bright_spot(fig, image):
    """Where the white pixels of `image` are on the page: their mean row and column as a share of the image."""
    fig.canvas.draw()
    red = np.asarray(fig.canvas.buffer_rgba())[::-1, :, 0]  # from the bottom, as the window extent counts
    place = image.get_window_extent()
    inside = red[int(place.y0) + 1:int(place.y1), int(place.x0) + 1:int(place.x1)]
    rows, columns = np.nonzero(inside == 255)
    assert len(rows) > 0, "the value is missing from the page"
    return rows.mean() / inside.shape[0], columns.mean() / inside.shape[1]


def test_every_value_reaches_the_page():
    """An image larger than its place on the page shows a single value wherever it is; its data stay complete."""
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(3, 2), dpi=60)
    ax.axis("off")
    image = ax.imshow(np.zeros((2500, 9000), dtype=np.float32), extent=(0, 9, 0, 5), aspect="auto", cmap="gray",
                      interpolation="nearest", clim=(0, 1), origin="lower")
    pu.pool_to_page(image)
    for row, column in zip(rng.integers(100, 2400, 15), rng.integers(300, 8700, 15)):
        values = np.zeros((2500, 9000), dtype=np.float32)
        values[row, column] = 1
        image.set_data(values)
        y, x = bright_spot(fig, image)
        assert abs(y - row / 2500) < 0.03 and abs(x - column / 9000) < 0.03
        assert np.array_equal(image.get_array(), values)
    plt.close(fig)


def test_a_small_image_is_drawn_as_before():
    """An image with fewer values than pixels is matplotlib's own, a zoom into a large one shows its values."""
    import matplotlib.pyplot as plt
    values = np.random.default_rng(0).random((400, 300)).astype(np.float32)
    pages = []
    for pooled in (False, True):
        fig, ax = plt.subplots(figsize=(3, 2), dpi=60)
        image = ax.imshow(values, extent=(0, 3, 0, 4), aspect="auto", interpolation="nearest")
        if pooled:
            pu.pool_to_page(image)
        ax.set(xlim=(1.0, 1.2), ylim=(2.0, 2.2))  # 20 values along each axis
        fig.canvas.draw()
        pages.append(np.asarray(fig.canvas.buffer_rgba()).copy())
        plt.close(fig)
    assert np.array_equal(*pages)


@pytest.mark.parametrize("path", ["plot", "figure"])
def test_static_plots_show_the_shortest_event(results, path):
    """Both static plots pool their spectrograms: `plot()` through holoviews' hook, `figure()` directly."""
    import matplotlib.pyplot as plt
    detection, _, _ = results
    fig = hv.render(detection.plot(ind=(0, 0)), backend="matplotlib") if path == "plot" else detection.figure(ind=(0, 0))
    images = [image for ax in fig.axes for image in ax.get_images() if image.get_array().shape[0] > 1000]
    assert len(images) == 3
    assert all("make_image" in vars(image) for image in images)
    plt.close(fig)


TICK_CASES = [((0.5, 250.0), ["$10^{0}$", "$10^{1}$", "$10^{2}$"]), ((0.07, 1.2), ["$10^{-1}$", "$10^{0}$"]),
              ((4.0, 40.0), [r"$5\times10^{0}$", "$10^{1}$", r"$2\times10^{1}$"]), ((31.0, 58.0), [r"$4\times10^{1}$", r"$5\times10^{1}$"]),
              ((31.0, 38.0), [rf"${m}\times10^{{1}}$" for m in (3.2, 3.4, 3.6, 3.8)])]


@pytest.mark.parametrize("band, expected", TICK_CASES)
def test_frequency_ticks_are_powers_of_ten(band, expected):
    """Powers of 10 are labelled, their multiples are minor ticks; a narrow band keeps at least two labels."""
    labelled, minor = pu.frequency_ticks(*band)
    assert [pu.frequency_label(f) for f in labelled] == expected
    ticks = np.concatenate([labelled, minor])
    assert (ticks >= band[0] * (1 - 1e-6)).all() and (ticks <= band[1] * (1 + 1e-6)).all()
    assert len(np.unique(ticks.round(9))) == len(ticks)
    multiples = [m * 10.0 ** e for e in range(-3, 4) for m in range(1, 10)]
    assert all(np.isclose(ticks, m).any() for m in multiples if band[0] <= m <= band[1])


def test_spectrogram_panels_show_powers_of_ten(results):
    """Both renderings of the log-frequency grid, `plot()` and `figure()`."""
    import matplotlib.pyplot as plt
    detection, _, _ = results
    static = hv.render(detection.plot(ind=(0, 0)), backend="matplotlib")
    direct = detection.figure(ind=(0, 0))
    for fig in (static, direct):
        fig.canvas.draw()
        panel = next(ax for ax in fig.axes if ax.get_title().startswith("1."))
        labels = [t.get_text() for t in panel.get_yticklabels()]
        assert "$10^{1}$" in labels and all(label.startswith("$10^") for label in labels)
        low, high = panel.get_ylim()
        minor = panel.get_yticks(minor=True)
        assert len(minor) > 8 and (minor >= low).all() and (minor <= high).all()
        assert not any(t.get_text() for t in panel.get_yticklabels(minor=True))
        plt.close(fig)


def test_decimate_minmax_keeps_envelope():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(70000)
    t = np.arange(x.size) * 0.002
    td, xd = pu.decimate_minmax(t, x, 800)
    assert xd.size <= 1600 and np.all(np.diff(td) >= 0)
    q = int(np.ceil(x.size / 800))
    for k in range(0, x.size, q):
        block = x[k:k + q]
        inside = (td >= t[k]) & (td <= t[min(k + q - 1, x.size - 1)])
        assert xd[inside].max() == block.max() and xd[inside].min() == block.min()
    t2, x2 = pu.decimate_minmax(t[:1000], x[:1000], 800)
    assert np.array_equal(x2, x[:1000]) and np.array_equal(t2, t[:1000])


def test_spectrogram_element_scales_and_warnings():
    f = np.linspace(0.0, 250.0, 513)
    t = np.arange(400) * 0.28
    Z = np.random.default_rng(3).random((513, 400)).astype(np.float32)
    log_el, info = pu.spectrogram_element(t, f, Z, "log", kdims=["t", "f"], vdims="z")
    assert isinstance(log_el, hv.Image) and info["lossless"] and len(info["ticks"]) > 1
    lin_el, info = pu.spectrogram_element(t, f, Z, "linear", freq_range_Hz=(5.0, 40.0), kdims=["t", "f"], vdims="z")
    assert isinstance(lin_el, hv.Image) and info["ylim"] == (5.0, 40.0)
    assert np.array(lin_el.data["f"]).min() >= 5.0 and np.array(lin_el.data["f"]).max() <= 40.0
    exact_el, info = pu.spectrogram_element(t, f, Z, "exact", kdims=["t", "f"], vdims="z")
    assert isinstance(exact_el, hv.QuadMesh) and info["ylim"][0] > 0
    with pytest.raises(ValueError):
        pu.spectrogram_element(t, f, Z, "quadratic", kdims=["t", "f"], vdims="z")
    big_t = np.arange(20000) * 0.28
    big_Z = np.zeros((513, 20000), np.float32)
    with pytest.warns(UserWarning, match="max-pooled"):
        el, info = pu.spectrogram_element(big_t, f, big_Z, "log", kdims=["t", "f"], vdims="z")
    assert info["pooling"] > 1 and np.array(el.data["z"]).size <= pu.MAX_IMAGE_PIXELS


# ----------------------------------------------------------------------------- plot methods
@pytest.mark.parametrize("frequency_scale, element", [("log", "Image"), ("linear", "Image"), ("exact", "QuadMesh")])
def test_plot_scales(results, frequency_scale, element):
    detection, denoising, detector = results
    element_type = getattr(hv, element)
    for result, extra in ((detection, {}), (denoising, {"weighted_coefficients": True})):
        layout = result.plot(ind=(0, 0), time_interval_sec=(5.0, 20.0), frequency_scale=frequency_scale,
                             show_cluster_ID=True, **extra)
        spectrograms = layout.traverse(lambda el: el, [hv.Image, hv.QuadMesh])
        assert len(spectrograms) >= 4 and all(isinstance(el, element_type) for el in spectrograms)
        hv.render(layout, backend="matplotlib")


def test_unknown_plot_arguments_raise(results):
    """An argument the plots do not have is an error, `interactive` of CATS 0.3 among them, not a silent no-op."""
    detection, denoising, _ = results
    for call in (detection.plot, denoising.plot, detection.figure, detection.plot_traces, denoising.plot_traces):
        with pytest.raises(TypeError, match="interactive"):
            call(ind=(0, 0), interactive=True)


@pytest.mark.parametrize("frequency_scale", ["log", "linear", "exact"])
def test_static_panels_have_one_size_and_close_rows(results, frequency_scale):
    """Every panel of the static `plot()` has the same width and height, and the gap between two rows holds the tick
    labels and the title, no more."""
    import matplotlib.pyplot as plt
    detection, denoising, _ = results
    for result, options in ((detection, {"show_cluster_ID": True}), (denoising, {})):
        layout = result.plot(ind=(0, 0), frequency_scale=frequency_scale, **options)
        fig = hv.render(layout, backend="matplotlib")
        fig.canvas.draw()
        boxes = np.array([ax.get_window_extent().bounds for ax in fig.axes if ax.get_title()])  # not the colorbars
        assert len(boxes) == len(layout)
        left, bottom, width, height = boxes[np.argsort(-boxes[:, 1])].T
        for values in (left, width, height):
            assert np.ptp(values) < 0.01 * width[0]
        gaps = bottom[:-1] - (bottom[1:] + height[1:])
        assert (gaps > 0).all() and (gaps < 0.5 * height[0]).all()
        plt.close(fig)


def test_linear_scale_defaults_to_the_bandpass(results):
    detection, _, detector = results
    layout = detection.plot(ind=(0, 0), time_interval_sec=(5.0, 20.0), frequency_scale="linear")
    image = next(el for el in layout if isinstance(el, hv.Image))
    band = detector.freq_bandpass_Hz
    f_shown = np.asarray(image.data["Frequency"])
    assert f_shown.min() >= min(band) - 1e-9 and f_shown.max() <= max(band) + 1e-9


def test_traces_are_decimated_by_default(results):
    detection, _, _ = results
    layout_dec = detection.plot(ind=(0, 0), time_interval_sec=(0.0, 50.0))
    layout_full = detection.plot(ind=(0, 0), time_interval_sec=(0.0, 50.0), decimate=False)
    assert len(layout_dec[0].data["Time"]) < len(layout_full[0].data["Time"])
    assert layout_dec[0].data["Amplitude"].max() == layout_full[0].data["Amplitude"].max()


def test_notice_once_and_large_view_warning(results, capsys):
    detection, _, _ = results
    pu._notice_shown[0] = False
    detection.plot(ind=(0, 0), time_interval_sec=(5.0, 20.0))
    detection.plot(ind=(0, 0), time_interval_sec=(5.0, 20.0))
    assert capsys.readouterr().out.count("frequency_scale='exact'") == 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        detection.plot(ind=(0, 0), time_interval_sec=(5.0, 20.0), bins_per_octave=100000)
    assert any("frequency_scale='linear'" in str(w.message) for w in caught)


# ----------------------------------------------------------------------------- direct matplotlib figure
def test_figure_draws_the_same_panels(results):
    """`figure()` draws the panels of `plot()` straight into matplotlib: one axes per panel, images with
    their colorbars, the interval boxes, without holoviews' layout rendering."""
    import matplotlib.pyplot as plt
    detection, denoising, _ = results
    for result, extra in ((detection, {"show_cluster_ID": True}), (denoising, {"weighted_coefficients": True})):
        for scale in ("log", "exact"):
            layout = result.plot(ind=(0, 0), time_interval_sec=(5.0, 20.0), frequency_scale=scale, **extra)
            fig = result.figure(ind=(0, 0), time_interval_sec=(5.0, 20.0), frequency_scale=scale, **extra)
            panels = [ax for ax in fig.axes if ax.get_subplotspec() is not None]  # colorbars are inset axes
            assert len(panels) == len(layout)
            images = [ax for ax in panels if ax.images or ax.collections]
            assert len(images) == len(layout.traverse(lambda el: el, [hv.Image, hv.QuadMesh]))
            assert panels[0].get_title().startswith("0.")  # centred titles
            assert not any("  " in ax.get_title() for ax in panels)
            if scale == "log":
                labels = [t.get_text() for t in panels[1].get_yticklabels()]
                assert "$10^{1}$" in labels  # powers of 10 on the log2 grid
            plt.close(fig)


def test_cluster_id_panel_is_discrete_and_transparent_outside_clusters(results):
    """The cluster-ID panel: NaN (transparent) where there is no cluster, a categorical list of colours with one
    level per ID and integer colorbar ticks, no log colours, on both element types; the
    options survive the layout-wide spectrogram options of the subclasses."""
    import matplotlib.pyplot as plt
    detection, denoising, _ = results
    for result, extra in ((detection, {}), (denoising, {"weighted_coefficients": True})):
        for scale in ("log", "exact"):
            layout = result.plot(ind=(0, 0), time_interval_sec=(5.0, 20.0), frequency_scale=scale,
                                 show_cluster_ID=True, **extra)
            panel = next(el for el in layout.traverse(lambda el: el, [hv.Image, hv.QuadMesh])
                         if el.vdims[0].name == "Cluster ID")
            Z = np.asarray(panel.data["Cluster ID"])
            assert np.isnan(Z).any() and np.nanmin(Z) >= 1
            mpl = {**panel.opts.get(group="plot", backend="matplotlib").kwargs,
                   **panel.opts.get(group="style", backend="matplotlib").kwargs}
            from matplotlib.colors import LogNorm, Normalize
            assert isinstance(mpl["cmap"], list) and mpl["clim"][0] == 0.5
            assert isinstance(mpl["norm"], Normalize) and not isinstance(mpl["norm"], LogNorm)  # linear, with limits
            assert mpl["clim"][1] == len(mpl["cmap"]) + 0.5 and all(float(t).is_integer() for t in mpl["cbar_ticks"])
            fig = result.figure(ind=(0, 0), time_interval_sec=(5.0, 20.0), frequency_scale=scale,
                                show_cluster_ID=True, fontsize=9, **extra)
            panels = [ax for ax in fig.axes if ax.get_subplotspec() is not None]
            id_axis = next(ax for ax in panels if ax.get_title().startswith("3.1"))
            id_colorbar = id_axis.child_axes[0]  # the inset colorbar
            labels = [t.get_text() for t in id_colorbar.get_yticklabels()]
            assert labels and all(label.isdigit() for label in labels)
            for ax in panels:  # one font size everywhere, titles centred
                assert ax.title.get_fontsize() == 9 and ax.title.get_position()[0] == 0.5
                assert ax.yaxis.label.get_fontsize() == 9
                assert all(t.get_fontsize() == 9 for t in ax.get_yticklabels())
            plt.close(fig)


def test_colour_limits():
    """True gives all panels the limits of the first, False their own; `'auto'` is one of the two for all panels: True
    when every panel lies within the limits of the first and covers half of their decades."""
    first, half, narrow, wide = (np.array(v) for v in ([1e-4, 1e4], [0.0, 1e-4, 1.0], [0.0, 1.0, 10.0], [1e-4, 1e5]))
    shared, empty = (1e-4, 1e4), np.zeros(3)
    assert pu.colour_limits([first, half, empty]) == [shared] * 3  # 4 of 8 decades
    assert pu.colour_limits([first, half, narrow]) == [shared, (1e-4, 1.0), (1.0, 10.0)]  # one is enough to separate all
    assert pu.colour_limits([first, wide]) == [shared, (1e-4, 1e5)]  # not cut at the maximum of the first
    assert pu.colour_limits([first, half, narrow, empty], True) == [shared] * 4
    assert pu.colour_limits([first, half, narrow, empty], False) == [shared, (1e-4, 1.0), (1.0, 10.0), shared]
    assert pu.colour_limits([narrow]) == [(1.0, 10.0)] and pu.colour_limits([empty]) == [(0.1, 10.0)]
    with pytest.raises(ValueError, match="shared_colorbars"):
        pu.colour_limits([first, half], "yes")


def noisy_sample():
    """The sample data with pink noise, that leaves the strong part of the events in the trimmed spectrograms."""
    from cats.common.noise import powerlaw_psd_gaussian
    sample = cats.import_sample_data()
    x = sample["data"][..., :30000]
    noise = powerlaw_psd_gaussian(1.0, x.shape, rng=np.random.default_rng(0)).astype(np.float32)
    return x + noise * (0.02 * np.abs(x).max() / noise.std()), float(sample["dt"])


def test_masked_panels_use_the_colours(results):
    """The trimmed, clustered and weighted panels share the colours of the spectrogram on clean data, where they
    cover its range, and have their own limits in noise; no value is outside of its panel's limits."""
    x, dt = noisy_sample()
    noisy = load_model("denoiser", dt).denoise(x, verbose=False, full_info="plot")
    for result, same in ((results[1], True), (noisy, False)):
        for SNR in (False, True):
            layout = result.plot(ind=(2, 5), SNR_spectrograms=SNR, weighted_coefficients=True)
            panels = layout.traverse(lambda el: el, [hv.Image])
            limits = [tuple(panel.opts["clim"]) for panel in panels]
            for panel, (low, high) in zip(panels, limits):
                values = panel.data[panel.vdims[0].name]
                assert values[values > 0].min() >= low and values.max() <= high
                assert (panel.opts["norm"].vmin, panel.opts["norm"].vmax) == (low, high)
            assert SNR or (limits[1] == limits[0]) == same
            assert (limits[3] == limits[0]) == same
            assert SNR or limits[3] == limits[2]  # without a background weight the weighted panel is the clustered one


def test_shared_colorbars_option(results):
    """True: one range for the amplitude panels, and one for the two SNR maps; False: every panel its own values'
    range; 'auto': exactly one of the two, for all panels; through `plot`, `figure` and `plot_multi`, of the detector,
    the denoiser and the CWT denoiser."""
    import matplotlib.pyplot as plt
    x, dt = noisy_sample()
    cwt = cats.CATSDenoiserCWT(dt_sec=dt).denoise(x[2, 5, :10000], verbose=False, full_info="plot")
    cases = [(load_model("detector", dt).detect(x, verbose=False, full_info="plot"), (2, 5), {}),
             (load_model("denoiser", dt).denoise(x, verbose=False, full_info="plot"), (2, 5), {"weighted_coefficients": True}),
             (cwt, (0,), {"weighted_coefficients": True})]
    for result, ind, extra in cases:
        def panels(**options):
            layout = result.plot(ind=ind, **options, **extra)
            return [(tuple(p.opts["clim"]), p.data[p.vdims[0].name]) for p in layout.traverse(lambda el: el, [hv.Image])]
        limits = [limit for limit, _ in panels(shared_colorbars=True)]
        assert len(limits) == 3 + bool(extra) and len(set(limits)) == 1
        limits = [limit for limit, _ in panels(shared_colorbars=True, SNR_spectrograms=True)]
        assert limits[1] == limits[2] != limits[0] and limits[3:] in ([], [limits[0]])
        for limit, values in panels(shared_colorbars=False) + panels(shared_colorbars=False, freq_range_Hz=(5.0, 40.0)):
            assert limit == (values[values > 0].min(), values.max())
        for SNR in (False, True):
            auto, true, false = ([limit for limit, _ in panels(shared_colorbars=option, SNR_spectrograms=SNR)]
                                 for option in ("auto", True, False))
            assert auto[:3] in (true[:3], false[:3]) and auto[3:] in (true[3:], false[3:])
            assert SNR or auto in (true, false)
    result = cases[0][0]
    fig = result.figure(ind=(2, 5), shared_colorbars=True)
    assert len({image.get_clim() for ax in fig.axes for image in ax.get_images()[:1] if image.get_array().shape[0] > 1000}) == 1
    plt.close(fig)
    grids = [[tuple(p.opts["clim"]) for p in result.plot_multi([(0, 0), (2, 5)], shared_colorbars=option).traverse(
        lambda el: el, [hv.Image])] for option in ("auto", True, False)]
    assert len(set(grids[1])) == 1 < len(set(grids[2])) and grids[0] in grids[1:]
    with pytest.raises(ValueError, match="shared_colorbars"):
        result.plot(ind=(0, 0), shared_colorbars="yes")


@pytest.mark.parametrize("path", ["plot", "figure"])
def test_plot_multi_shares_the_colours(path):
    """The traces side by side have one colour range in every row, the one of the only colorbar."""
    import matplotlib.pyplot as plt
    from cats.plotting.figures import figure_from_layout
    x, dt = noisy_sample()
    result = load_model("detector", dt).detect(x, verbose=False, full_info="plot")
    layout = result.plot_multi([(0, 0), (2, 5)], show_cluster_ID=True)
    fig = hv.render(layout, backend="matplotlib") if path == "plot" else figure_from_layout(layout)
    images = [ax.get_images()[0] for ax in fig.axes if ax.get_images() and ax.get_images()[0].get_array().shape[0] > 1000]
    assert len(images) == 8
    places = [image.axes.get_window_extent().y0 for image in images]
    for row in np.unique(np.round(places)):
        left, right = (image for image, place in zip(images, places) if round(place) == row)
        assert left.get_clim() == right.get_clim() and left.cmap.N == right.cmap.N
    fig.canvas.draw()
    for image in images:  # the frequencies are written at the first trace only
        labelled = any(tick.label1.get_visible() and tick.label1.get_text() for tick in image.axes.yaxis.get_major_ticks())
        assert labelled == (image.axes.get_window_extent().x0 < fig.bbox.width / 3)
    plt.close(fig)


def test_plot_multi_with_a_trace_without_clusters():
    """A trace without clusters does not widen the colour range of the clustered panels beside it."""
    x, dt = noisy_sample()
    result = load_model("detector", dt).detect(x, verbose=False, full_info="plot")
    window = (8.0, 14.0)  # the first event, missed on some of the traces
    frames = slice(*(int(limit / result.tf_dt_sec) for limit in window))
    clusters = (result.spectrogram_cluster_ID[..., frames] > 0).any(axis=(-2, -1))
    empty, some = (tuple(int(i) for i in np.argwhere(clusters == found)[0]) for found in (False, True))
    limits = [[tuple(p.opts["clim"]) for p in result.plot_multi(inds, time_interval_sec=window, shared_colorbars=False).traverse(
        lambda el: el, [hv.Image])][2] for inds in ([some, some], [empty, some], [some, empty])]
    assert limits[0] == limits[1] == limits[2]


def test_picks_of_the_denoiser_plot(results):
    """`picks=True` draws the arrivals of the catalog, or the peaks when it has none."""
    result = results[1]
    layout = result.plot(ind=(0, 0), picks=True)
    lines = [line.x for line in layout.traverse(lambda el: el, [hv.VLine])]
    peaks = result.cluster_catalogs.loc[(0, 0)]["Time_peak_sec"].to_numpy().ravel()
    assert not any("arrival_sec" in column for column in result.cluster_catalogs.columns)
    assert len(lines) > 0 and np.allclose(np.sort(lines), np.sort(peaks))


def test_quiet_window_renders_through_holoviews(results):
    """A window with nothing detected has all-zero trimmed and clustered panels; holoviews' matplotlib backend
    draws them (the norm carries its limits) and the cluster-ID panel is all NaN."""
    detection, _, _ = results
    for scale in ("log", "exact"):
        layout = detection.plot(ind=(0, 0), time_interval_sec=(0.0, 8.0), frequency_scale=scale, show_cluster_ID=True)
        clustered = layout.traverse(lambda el: el, [hv.Image, hv.QuadMesh])[2]
        assert not (np.asarray(clustered.data[clustered.vdims[0].name]) > 0).any()
        hv.render(layout, backend="matplotlib")


def test_weighted_spectrogram_uses_the_clustered_mask():
    """The weighted panel is the amplitude spectrogram times 1 inside the clusters and `background_weight`
    outside; the clusters, not the trimming, define the mask (pink noise makes them differ)."""
    from cats.common.noise import powerlaw_psd_gaussian
    sample = cats.import_sample_data()
    x, dt = sample["data"][..., :30000], float(sample["dt"])
    noise = powerlaw_psd_gaussian(1.0, x.shape, rng=np.random.default_rng(0)).astype(np.float32)
    x = x + noise * (np.abs(x[0, 5]).max() / (10 * noise[0, 5].std()))
    denoiser = load_model("denoiser", dt)
    result = denoiser.denoise(x, verbose=False, full_info="plot")
    layout = result.plot(ind=(0, 5), weighted_coefficients=True)
    panels = layout.traverse(lambda el: el, [hv.Image, hv.QuadMesh])
    psd, trimmed, clustered, weighted = (np.asarray(p.data[p.vdims[0].name]) for p in panels[:4])
    assert ((trimmed > 0) & (clustered == 0)).any()  # trimmed pixels the clustering removed
    expected = psd * np.where(clustered > 0, 1.0, denoiser.background_weight)
    assert np.allclose(weighted, expected, rtol=1e-6)


# ----------------------------------------------------------------------------- inputs left alone
def test_plotting_leaves_the_catalog_untouched(results):
    detection = results[0]
    before = detection.cluster_catalogs.copy()
    detection.figure(ind=(0, 0), time_interval_sec=(0, 20))  # the likelihood panel projects the catalog
    import pandas as pd
    pd.testing.assert_frame_equal(detection.cluster_catalogs, before)  # sorted and extended in place before


@pytest.mark.parametrize("kind", ["detector", "denoiser", "cwt"])
def test_a_one_dimensional_record_plots(kind):
    """A `(N,)` record is one trace: every array of the result carries a trace axis of one, and `figure` and
    `plot_traces` work."""
    sample = cats.import_sample_data()
    x, dt = np.asarray(sample["data"])[0, 0, :30000].astype(np.float32), float(sample["dt"])
    if kind == "detector":
        result = cats.CATSDetector(dt_sec=dt).detect(x, verbose=False, full_info="plot")
    else:
        model = cats.CATSDenoiser(dt_sec=dt) if kind == "denoiser" else cats.CATSDenoiserCWT(dt_sec=dt)
        result = model.denoise(x, verbose=False, full_info="plot")
        assert result.signal_denoised.shape == (1,) + x.shape  # one trace: every array carries the trace axis
    assert len(result.cluster_catalogs) > 0
    result.figure(time_interval_sec=(0, 20), show_cluster_ID=True)
    result.plot_traces()


def test_panel_builders(results):
    """The shared panel builders (`plotting.panels`) give the elements the result plots draw, and
    `plot_traces` without `signal` draws the input."""
    from cats.plotting import panels
    detection, _, _ = results
    dims = panels.plot_dimensions()
    t = np.arange(50) * 0.1
    curve = panels.signal_curve(t, np.sin(t), dims, width=10, opts=panels.signal_options())
    assert isinstance(curve, hv.Curve) and len(curve.data) < 50 and curve.label == panels.SIGNAL_LABEL  # decimated
    assert len(panels.signal_curve(t, np.sin(t), dims).data) == 50
    likelihood = np.abs(np.sin(t))
    panel, lmax = panels.likelihood_panel(t, likelihood, (dims[0], dims[3]), intervals=np.array([[1.0, 2.0]]),
                                          peaks=np.array([[1.5, 0.9]]), threshold=0.5, label="1. x")
    assert [type(el).__name__ for el in panel.values()] == ["Rectangles", "HLine", "Curve", "Spikes", "Scatter"]
    assert lmax == likelihood.max() and panel.label == "1. x"
    panel, _ = panels.likelihood_panel(t, likelihood, (dims[0], dims[3]), intervals=np.array([[1.0, 2.0]]),
                                       arrivals=[1.2, 1.7])
    assert [type(el).__name__ for el in panel.values()] == ["Curve", "Rectangles", "VLine", "VLine"]
    assert panels.arrival_lines([0.5], (dims[0], dims[2]))[0].x == 0.5
    box = panels.interval_boxes(np.array([[1.0, 2.0]]), 0.0, 3.0, (dims[0], dims[2]), alpha=0.15)
    assert isinstance(box, hv.Rectangles) and box.opts.get(backend="matplotlib").kwargs["alpha"] == 0.15
    curves = lambda fig: fig.traverse(lambda el: el.dimension_values(1), [hv.Curve])
    plain = curves(detection.plot_traces(time_interval_sec=(0, 10)))
    given = curves(detection.plot_traces(time_interval_sec=(0, 10), signal=detection.signal))
    assert len(plain) == len(given) > 0
    for a, b in zip(plain, given):
        np.testing.assert_array_equal(a, b)


def test_default_component_labels_follow_the_sample(results):
    """The default labels E, N, Z are the order of the sample data: at the station above the third event the direct
    P wave (122.68 s) is on the vertical component, the last one, and vanishes on the first; N is empty."""
    sample = cats.import_sample_data()
    x, dt = sample["data"], float(sample["dt"])
    onset = round(122.6 / dt)
    p_wave = np.abs(x[:, 7, onset:onset + round(0.5 / dt)]).max(axis=-1)
    assert p_wave[2] > 0.9 and p_wave[0] < 0.03 and not x[1].any()
    figure = cats.plot_traces(x[..., :5000], dt)
    labels = {curve.label for curve in figure.traverse(lambda e: e, [hv.Curve])}
    assert labels == {"E", "N", "Z"}
    first = next(curve for curve in figure.traverse(lambda e: e, [hv.Curve]) if curve.label)
    assert first.label == "E"
