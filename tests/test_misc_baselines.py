"""The baseline detectors and denoisers of `cats.misc` run end to end on a short synthetic record.

They share the memory planning and the result containers of the CATS pipelines; this keeps an API
change in the base class from breaking them unnoticed.
"""

import numpy as np
import pytest

from cats.common.noise import powerlaw_psd_gaussian

misc = pytest.importorskip("cats.misc")


@pytest.fixture(scope="module")
def record():
    rng = np.random.default_rng(0)
    fs, n_traces, seconds = 200.0, 3, 60.0
    x = powerlaw_psd_gaussian(1.0, (n_traces, int(fs * seconds)), rng=rng).astype(np.float32)
    t = np.arange(0.0, 1.0, 1.0 / fs)
    wavelet = (np.sin(2 * np.pi * 12.0 * t) * np.hanning(len(t))).astype(np.float32)
    for onset in (15.0, 35.0):
        i0 = int(onset * fs)
        x[:, i0:i0 + len(t)] += 12.0 * x.std() * wavelet
    return x, 1.0 / fs


def test_stalta_detector(record):
    x, dt = record
    model = misc.STALTADetector(dt_sec=dt, short_window_sec=0.5, long_window_sec=10.0, threshold=3.0,
                                min_duration_sec=0.2, min_separation_sec=1.0)
    result = model.detect(x, verbose=False, full_info=False)
    assert result.detected_intervals.shape == (3,)
    assert all(len(np.asarray(iv).reshape(-1, 2)) >= 1 for iv in result.detected_intervals)
    assert model.split_data_by_memory(x, full_info=False, to_file=False) == 1


def test_psd_detector_and_denoiser(record):
    x, dt = record
    noise_intervals = [(1.0, 12.0), (20.0, 32.0)]
    detector = misc.PSDDetector(dt_sec=dt, threshold=0.065, min_duration_sec=0.2, min_separation_sec=1.0, stft_window_sec=0.5)
    detector.set_noise_model_by_intervals(x, noise_intervals)
    result = detector.detect(x, verbose=False, full_info=False)
    assert result.detected_intervals.shape == (3,)
    denoiser = misc.PSDDenoiser(dt_sec=dt, threshold=0.065, min_duration_sec=0.2, min_separation_sec=1.0, stft_window_sec=0.5)
    denoiser.set_noise_model_by_intervals(x, noise_intervals)
    denoised = denoiser.denoise(x, verbose=False).signal_denoised
    assert denoised.shape == x.shape and np.isfinite(denoised).all()


def test_static_panels_have_one_size(record):
    """The traces and the spectrograms on their logarithmic frequency axis have the same width and height."""
    hv = pytest.importorskip("holoviews")
    import matplotlib.pyplot as plt
    x, dt = record
    denoiser = misc.PSDDenoiser(dt_sec=dt, threshold=0.065, min_duration_sec=0.2, min_separation_sec=1.0, stft_window_sec=0.5)
    denoiser.set_noise_model_by_intervals(x, [(1.0, 12.0), (20.0, 32.0)])
    layout = denoiser.denoise(x, verbose=False, full_info="plot").plot()
    fig = hv.render(layout, backend="matplotlib")
    fig.canvas.draw()
    sizes = np.array([ax.get_window_extent().size for ax in fig.axes if ax.get_title()])
    assert len(sizes) == len(layout) and (np.ptp(sizes, axis=0) < 0.01 * sizes[0, 0]).all()
    plt.close(fig)


def test_bandpass_denoiser(record):
    x, dt = record
    denoised = misc.BandpassDenoiser(dt_sec=dt, f1_Hz=2.0, f2_Hz=40.0).denoise(x, verbose=False).signal_denoised
    assert denoised.shape == x.shape and np.isfinite(denoised).all()


def test_stalta_short_record_and_thread_count():
    """The kernel splits a record into as many parts as there are threads when it is called, never below one frame
    per part."""
    import numba as nb
    from cats.baselines.stalta import STALTADetector
    x = np.random.default_rng(1).standard_normal((2, 300)).astype(np.float32)
    detector = STALTADetector(dt_sec=0.01, long_window_sec=1.0, short_window_sec=0.1, min_duration_sec=0.1,
                              min_separation_sec=0.1, threshold=2.0)
    many = detector.detect(x, verbose=False, full_info=True).likelihood
    threads = nb.get_num_threads()
    nb.set_num_threads(1)
    try:
        one = detector.detect(x, verbose=False, full_info=True).likelihood
    finally:
        nb.set_num_threads(threads)
    assert many.shape == (2, 300)
    np.testing.assert_allclose(many, one, rtol=1e-5)  # the parts' running sums differ in the last bits


def test_bandpass_needs_dt_and_a_band_below_nyquist():
    """`BandpassDenoiser` needs `dt_sec`, and a band below the Nyquist frequency."""
    import pydantic
    with pytest.raises(pydantic.ValidationError):
        misc.BandpassDenoiser()
    with pytest.raises(ValueError, match="Nyquist"):
        misc.BandpassDenoiser(dt_sec=0.1, f1_Hz=1.0, f2_Hz=25.0)
    assert misc.BandpassDenoiser(dt_sec=0.01, f1_Hz=2.0, f2_Hz=40.0).fs == 100.0


def test_component_labels_and_lazy_seisbench():
    import importlib.util
    from cats.baselines import deep_models
    assert deep_models.DeepModel.model_fields["comp_labels"].default == ["E", "N", "Z"]
    if importlib.util.find_spec("seisbench") is None:
        with pytest.raises(ImportError, match="pip install seisbench"):
            deep_models._seisbench_models()
    else:
        assert deep_models._seisbench_models() is not None


def test_baseline_plots(record):
    """The baselines' plots build their panels. One layout per model, `plot_multi` of two traces, the deep detector's result built
    from arrays."""
    pytest.importorskip("matplotlib")
    hv = pytest.importorskip("holoviews")
    from cats.baselines.deep_models import DeepDetectorResult
    x, dt = record
    stalta = misc.STALTADetector(dt_sec=dt, short_window_sec=0.5, long_window_sec=10.0, threshold=3.0,
                                 min_duration_sec=0.2, min_separation_sec=1.0).detect(x, verbose=False, full_info=True)
    noise_intervals = [(1.0, 12.0), (20.0, 32.0)]
    detector = misc.PSDDetector(dt_sec=dt, threshold=0.065, min_duration_sec=0.2, min_separation_sec=1.0,
                                stft_window_sec=0.5)
    detector.set_noise_model_by_intervals(x, noise_intervals)
    psd_det = detector.detect(x, verbose=False, full_info=True)
    denoiser = misc.PSDDenoiser(dt_sec=dt, threshold=0.065, min_duration_sec=0.2, min_separation_sec=1.0,
                                stft_window_sec=0.5, background_weight=0.1)
    denoiser.set_noise_model_by_intervals(x, noise_intervals)
    psd_den = denoiser.denoise(x, verbose=False, full_info=True)
    bandpass = misc.BandpassDenoiser(dt_sec=dt, f1_Hz=2.0, f2_Hz=40.0).denoise(x, verbose=False)
    deep = DeepDetectorResult(signal=x, likelihood=stalta.likelihood, threshold=3.0, dt_sec=dt, time_npts=x.shape[-1],
                              new_dt_sec=stalta.stalta_dt_sec, new_npts=stalta.stalta_npts,
                              detected_intervals=stalta.detected_intervals, picked_features=stalta.picked_features)
    window = (10, 40)
    for result, n_panels in ((stalta, 2), (deep, 2), (psd_det, 4), (psd_den, 4), (bandpass, 2)):
        layout = result.plot(ind=(1,), time_interval_sec=window)
        assert isinstance(layout, hv.Layout) and len(layout) == n_panels
    assert [panel.label[:2] for panel in psd_det.plot(ind=(1,), time_interval_sec=window)] == ["0.", "1.", "2.", "3."]
    full = psd_den.plot(ind=(1,), time_interval_sec=window, SNR_spectrograms=True, weighted_coefficients=True,
                        intervals=True, picks=True)
    assert len(full) == 5 and len(list(full)[-1]) == 4  # the denoised panel: the curve, the peaks (two), the boxes
    for result in (stalta, deep, psd_det, psd_den):
        grid = result.plot_multi([(0,), (1,)], time_interval_sec=window)
        assert len(grid) == 2 * len(result.plot(ind=(0,), time_interval_sec=window))
