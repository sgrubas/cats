"""Segment saving (`save_all_segments_to_file`, `plot_multi_all_segments_to_file`) through the reused direct
figure and through holoviews, the multi-trace grid, and the figure reuse of `FigureBuilder`."""

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")  # the core install has no plotting extras
matplotlib.use("Agg")

import cats
from cats.core import plottingutils as pu
from cats.common.noise import powerlaw_psd_gaussian
from tests.regression_utils import load_model

hv = pytest.importorskip("holoviews")


@pytest.fixture(scope="module")
def noisy():
    """The sample plus pink noise (peak over noise RMS 10): a record with a background and two detected segments."""
    sample = cats.import_sample_data()
    x, dt = sample["data"], float(sample["dt"])
    noise = powerlaw_psd_gaussian(1.0, x.shape, rng=np.random.default_rng(0)).astype(np.float32)
    x = x + noise * (np.abs(x[0, 5]).max() / (10 * noise[0, 5].std()))
    detection = load_model("detector", dt).detect(x, verbose=False, full_info="plot")
    denoising = load_model("denoiser", dt).denoise(x, verbose=False, full_info="plot")
    return detection, denoising


def png_files(folder):
    return sorted(p.name for p in folder.glob("*.png"))


def rgba(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def same_drawing(fig_a, fig_b):
    """Pixel-identical figures, colorbars and their labels included."""
    return np.array_equal(rgba(fig_a), rgba(fig_b))


def test_segments_saved_by_both_renderers(noisy, tmp_path):
    detection, denoising = noisy
    names = {}
    for renderer in ("figure", "holoviews"):
        folder = tmp_path / renderer
        folder.mkdir()
        pu.save_all_segments_to_file(detection, "plot", (0, 5), str(folder), segment_extend_time_sec=5,
                                     show_cluster_ID=True, renderer=renderer)
        pu.save_all_segments_to_file(denoising, "plot", (0, 5), str(folder), segment_extend_time_sec=5,
                                     weighted_coefficients=True, renderer=renderer)
        names[renderer] = png_files(folder)
        assert names[renderer] and all((folder / n).stat().st_size > 10_000 for n in names[renderer])
    assert names["figure"] == names["holoviews"]  # the same segments, the same file names


def test_multi_component_segments_use_the_grid(noisy, tmp_path):
    detection, _ = noisy
    detection.plot_multi_all_segments_to_file(str(tmp_path), multi_axis=0, ind=(slice(None), 5),
                                              segment_extend_time_sec=5)
    files = png_files(tmp_path)
    assert files and all("plot_multi" in name and "(0, 5)_(1, 5)_(2, 5)" in name for name in files)
    image = matplotlib.image.imread(tmp_path / files[0])
    assert image.shape[1] > image.shape[0]  # three columns of panels


def test_multi_grid_figure(noisy):
    detection, denoising = noisy
    for result, extra in ((detection, {"show_cluster_ID": True}), (denoising, {"weighted_coefficients": True})):
        inds = [(0, 5), (1, 5), (2, 5)]
        layout = result.plot_multi(inds, time_interval_sec=(12, 23), **extra)
        n_panels = len(result.plot(inds[0], time_interval_sec=(12, 23), **extra))
        fig = pu.figure_from_layout(layout)
        panels = [ax for ax in fig.axes if ax.get_subplotspec() is not None and ax.get_visible()]
        assert len(panels) == 3 * n_panels and fig._suptitle.get_text().startswith("Traces")
        columns = sorted({ax.get_subplotspec().colspan.start for ax in panels})
        assert columns == [0, 1, 2]
        with_colorbar = {ax.get_subplotspec().colspan.start for ax in panels if ax.child_axes}
        assert with_colorbar == {2}  # shared colorbars on the last column only, as plot_multi sets
        matplotlib.pyplot.close(fig)


def test_builder_reuses_the_figure_and_matches_a_fresh_one(noisy):
    detection, denoising = noisy
    for result, extra in ((detection, {"show_cluster_ID": True}), (denoising, {"weighted_coefficients": True})):
        for scale in ("log", "exact"):
            builder = pu.FigureBuilder(dpi=60)
            first = builder.draw(result.plot(ind=(0, 5), time_interval_sec=(12, 23), frequency_scale=scale, **extra))
            second = builder.draw(result.plot(ind=(0, 5), time_interval_sec=(44, 58), frequency_scale=scale, **extra))
            assert second is first  # updated in place
            fresh = pu.figure_from_layout(result.plot(ind=(0, 5), time_interval_sec=(44, 58), frequency_scale=scale,
                                                      **extra), dpi=60)
            assert same_drawing(second, fresh)
            matplotlib.pyplot.close(fresh)
            other = builder.draw(result.plot(ind=(0, 5), time_interval_sec=(44, 58), frequency_scale=scale))
            assert other is not first  # another structure: rebuilt
            builder.close()
    # the multi grid is reused too
    builder = pu.FigureBuilder(dpi=60)
    inds = [(0, 5), (1, 5), (2, 5)]
    first = builder.draw(detection.plot_multi(inds, time_interval_sec=(12, 23)))
    second = builder.draw(detection.plot_multi(inds, time_interval_sec=(44, 58)))
    fresh = pu.figure_from_layout(detection.plot_multi(inds, time_interval_sec=(44, 58)), dpi=60)
    assert second is first and same_drawing(second, fresh)
    matplotlib.pyplot.close(fresh)
    builder.close()


def test_plot_multi_images_take_the_trace_aspect_in_holoviews(noisy):
    detection, _ = noisy
    layout = detection.plot_multi([(0, 5), (1, 5)], time_interval_sec=(12, 23))
    images = layout.traverse(lambda el: el, [hv.Image])
    assert images and all(el.opts.get(group="plot", backend="matplotlib").kwargs["aspect"] == pu.PANEL_ASPECT
                          for el in images)
    hv.render(layout, backend="matplotlib")


# ----------------------------------------------------------------------------- worker pool
@pytest.fixture
def isolated_calibration(tmp_path, monkeypatch):
    from cats.common import parallel
    monkeypatch.setenv(parallel.CALIBRATION_DIR_ENV, str(tmp_path / "calibration"))
    monkeypatch.setattr(parallel, "calibration", parallel.Calibration())
    return parallel


def test_two_windows_never_start_a_pool(noisy, tmp_path, isolated_calibration, monkeypatch):
    """`workers='auto'` on the sample: the estimator keeps the drawing here; a pool would be a bug."""
    from cats.common import parallel
    detection, _ = noisy

    def forbidden(*args, **kwargs):
        raise AssertionError("a process pool was started for two windows")

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", forbidden)
    monkeypatch.setattr(pu, "run_pool", forbidden)
    pu.save_all_segments_to_file(detection, "plot", (0, 5), str(tmp_path), segment_extend_time_sec=5, workers="auto")
    assert png_files(tmp_path)


def test_worker_pool_writes_the_same_figures(tmp_path, isolated_calibration):
    """A synthetic detection with several windows: two workers write the same files as the loop, pixel for
    pixel, and the run calibrates the pool's start-up on this machine."""
    from cats.common import parallel
    sys_path = __import__("sys").path
    sys_path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "benchmarks"))
    from synthetic_stream import synthetic_stream
    data, dt, _ = synthetic_stream(n_traces=3, duration_sec=300.0, fs=500.0, n_events=10, seed=1)
    detection = load_model("detector", dt).detect(data[None], verbose=False, full_info="plot")
    folders = {}
    for workers in (1, 2):
        folders[workers] = tmp_path / f"w{workers}"
        folders[workers].mkdir()
        pu.save_all_segments_to_file(detection, "plot", (0, 0), str(folders[workers]), segment_extend_time_sec=3,
                                     show_cluster_ID=True, workers=workers, dpi=60)
    names = png_files(folders[1])
    assert len(names) >= 4 and names == png_files(folders[2])
    for name in names:
        a, b = matplotlib.image.imread(folders[1] / name), matplotlib.image.imread(folders[2] / name)
        assert a.shape == b.shape and np.array_equal(a, b)
    assert parallel.calibration.startup.get("figures:2", 0) > 0  # calibrated for figure pools
