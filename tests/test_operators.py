"""The `TimeFrequencyOperator` interface : the operators expose the same facts, axes,
bandpass and memory methods."""

import numpy as np
import pytest

from cats.tf.modwt import MODWTOperator, edge_samples
from cats.tf.operators import CWTOperator, STFTOperator, TimeFrequencyOperator

DT = 0.002
N = 4000


@pytest.fixture(scope="module")
def stft():
    return STFTOperator(window_specs=("hann", 0.5), overlap=0.75, dt_sec=DT, nfft=-1)


@pytest.fixture(scope="module")
def cwt():
    return CWTOperator(dt_sec=DT, wavelet=("morlet", {"mu": 5}), scales="log", nv=16)


@pytest.fixture(scope="module")
def modwt():
    return MODWTOperator(dt_sec=DT, wavelet="db4", levels=6, analytic=True)


@pytest.mark.parametrize("name", ["stft", "cwt", "modwt"])
def test_the_operators_implement_the_protocol(name, request):
    operator = request.getfixturevalue(name)
    assert isinstance(operator, TimeFrequencyOperator)
    for attribute in ("name", "fixed_grid", "fft_base", "octave_grid", "rows_per_octave", "trimming_dim", "itemsize",
                      "tf_dt_sec", "time_edge", "inverse_itemsize", "min_chunk_samples"):
        assert hasattr(operator, attribute), attribute
    assert operator.trimming_dim in (1, 2) and operator.itemsize in (4, 8)
    frequencies = operator.frequencies(N)
    assert len(frequencies) == operator.n_frequencies(N) > 0
    time = operator.forward_time_axis(N)
    assert time[0] == 0.0 and np.isclose(time[1] - time[0], operator.tf_dt_sec)
    assert operator.inverse_time_samples(len(time)) >= N
    grid = operator.resolve_grid(N, band_Hz=(5.0, 40.0))
    band, kept = grid.band_Hz, grid.kept
    assert len(band) == 2 and isinstance(kept, slice) and 0 < (kept.stop - (kept.start or 0)) < len(frequencies)
    assert len(grid.frequencies) == len(frequencies) and grid.n_samples == N
    assert isinstance(operator.restricted(grid), TimeFrequencyOperator)
    assert operator.forward_work_bytes(3, len(frequencies), len(time)) > 0
    assert operator.inverse_work_bytes(len(frequencies), len(time), N) > 0
    operator.check_invertible()


def test_stft_facts_match_the_grid(stft):
    assert stft.name == "STFT" and stft.fixed_grid and stft.fft_base and not stft.octave_grid
    assert stft.tf_dt_sec == stft.hop * DT and stft.time_edge == int(stft.nperseg // 2 / stft.hop)
    assert stft.scale_grid(N) is None and stft.frequencies(N) is stft.f
    assert stft.min_chunk_samples == 2 * stft.nperseg and stft.inverse_itemsize == 8
    grid = stft.resolve_grid(N)
    assert grid.band_Hz == (stft.f[0], stft.f[-1]) and grid.kept == slice(0, len(stft.f), None)
    assert grid.scales is None and grid.frequencies is stft.f
    grid = stft.resolve_grid(N, band_Hz=(10.0, 20.0))
    assert grid.band_Hz == (10.0, 20.0) and stft.f[grid.kept.start] <= 10.0 < stft.f[grid.kept.start + 1]
    assert stft.restricted(grid) is stft  # every bin is computed anyway
    # the per-trace work of before, times the traces
    assert stft.forward_work_bytes(4, len(stft.f), 100) == 4 * np.dtype(stft.dtype).itemsize * 100 * stft.nfft


def test_stft_nola_check(stft):
    weak = STFTOperator(window_specs=("hann", 0.5), overlap=0.0, dt_sec=DT)
    with pytest.raises(ValueError, match="NOLA"):
        weak.check_invertible()
    stft.check_invertible()


def test_cwt_facts_grid_and_restriction():
    cwt = CWTOperator(dt_sec=DT, wavelet=("morlet", {"mu": 5}), scales="log", nv=16)
    assert cwt.name == "CWT" and not cwt.fixed_grid and not cwt.fft_base and cwt.octave_grid
    assert cwt.tf_dt_sec == DT and cwt.time_edge == 2 and cwt.min_chunk_samples is None
    assert cwt.inverse_itemsize == np.dtype(cwt.dtype).itemsize
    scales = cwt.scale_grid(N)
    assert np.array_equal(cwt.frequencies(N), cwt.get_freqs_from_scales(scales, N))
    # a band in Hz keeps the rows from the scale nearest its high end to the scale nearest its low end
    grid = cwt.resolve_grid(N, band_Hz=(5.0, 40.0))
    voice = 2 ** (1 / cwt.nv)
    kept = grid.frequencies[grid.kept]
    assert grid.kept.start > 0 and grid.kept.stop < len(scales)
    assert 5.0 / voice <= kept.min() <= 5.0 * voice and 40.0 / voice <= kept.max() <= 40.0 * voice
    assert grid.band_Hz == (kept.min(), kept.max())
    assert grid.band_scales == (scales[grid.kept.start], scales[grid.kept.stop - 1])
    # a band of scales with open ends keeps the grid's ends
    grid = cwt.resolve_grid(N, band_scales=(None, 8.0))
    assert grid.band_scales[0] == 0 and grid.kept.start == 0
    # the restricted operator computes the kept scales only; the operator itself is left as it is
    grid = cwt.resolve_grid(N, band_Hz=(5.0, 40.0))
    narrow = cwt.restricted(grid)
    n_kept = grid.kept.stop - grid.kept.start
    assert narrow is not cwt and cwt.scales == "log" and len(cwt.scale_grid(N)) == len(scales)
    assert len(narrow.scale_grid(N)) == n_kept
    assert narrow.forward(np.random.default_rng(0).standard_normal(N)).shape == (n_kept, N)


@pytest.mark.parametrize("n_samples", [20000, 65537, 262144])
def test_cwt_band_is_within_a_voice_for_any_record_length(cwt, n_samples):
    """The band was honoured to a quarter octave only, and drifted with the record length
    (2 to 40 Hz asked, 1.49 to 29.57 Hz kept on 262144 samples)."""
    grid = cwt.resolve_grid(n_samples, band_Hz=(2.0, 40.0))
    voice = 2 ** (1 / cwt.nv)
    kept = grid.frequencies[grid.kept]
    assert 2.0 / voice <= kept.min() <= 2.0 * voice and 40.0 / voice <= kept.max() <= 40.0 * voice


@pytest.mark.parametrize("spec", [("morlet", {"mu": 5}), ("morlet", {"mu": 13.4}), "gmw", "cmhat"])
@pytest.mark.parametrize("n_samples", [2 ** 12, 2 ** 14, 2 ** 16])
def test_peak_bins_equal_the_evaluated_argmax(spec, n_samples):
    """The closed-form peak bin against the argmax over the evaluated `(n_scales, padded N)` grid: equal
    within the float32 plateau of the peak (about 1e-4 of the padded length) and equal where the argmax clamps at DC or Nyquist."""
    from cats.tf import cwt as cwt_module
    wavelet = cwt_module.Wavelet(spec)
    scales = cwt_module.make_scales(n_samples, wavelet, nv=16)
    n_padded = cwt_module.p2up(n_samples)[0]
    evaluated = np.argmax(wavelet(scales, n_padded), axis=-1)
    clamped = (evaluated >= n_padded // 2) | (evaluated == 0)
    evaluated = np.clip(evaluated, 1, n_padded // 2)
    closed = cwt_module.peak_bins(wavelet, scales, n_padded)
    assert np.array_equal(closed[clamped], evaluated[clamped])
    assert np.abs(closed - evaluated)[~clamped].max() <= max(1, round(1e-4 * n_padded))


def test_scale_to_freq_is_cheap_on_long_records(cwt):
    """The peak frequencies come without the `(n_scales, padded N)` responses: 5.1 GB and 7.6 s for 2^20 samples."""
    import time
    import tracemalloc
    n_samples = 2 ** 20
    scales = cwt.scale_grid(n_samples)
    cwt.get_freqs_from_scales(scales[:2], n_samples)  # the wavelet's peak is found once, outside the timing
    tracemalloc.start()
    t0 = time.perf_counter()
    cwt.get_freqs_from_scales(scales, n_samples)
    seconds = time.perf_counter() - t0
    print(f"scale_to_freq on 2^20 samples: {seconds * 1e3:.2f} ms")  # informative only, shown with -s
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1e6, f"{peak / 1e6:.1f} MB allocated"  # the timing is not asserted: machine dependent (measured 0.18 ms)


def test_modwt_facts_grid_and_restriction(modwt):
    """The MODWT on the interface: one level per octave, the analytic coefficients whose
    magnitude is the envelope, the boundary of the coarsest level as the time edge, the levels whose octave band
    overlaps the band asked for."""
    assert modwt.name == "MODWT" and modwt.fixed_grid and not modwt.fft_base and modwt.octave_grid
    assert modwt.rows_per_octave == 1 and modwt.trimming_dim == 2 and modwt.tf_dt_sec == DT and modwt.itemsize == 4
    x = np.sin(2 * np.pi * 12.0 * np.arange(N) * DT).astype(np.float32)  # 96 periods: periodic on the record
    plain = MODWTOperator(dt_sec=DT, wavelet="db4", levels=6)
    real, analytic = plain.forward(x), modwt.forward(x)
    assert plain.trimming_dim == 1 and real.dtype == np.float32 and analytic.dtype == np.complex64
    np.testing.assert_allclose(analytic.real, real, atol=1e-6)
    envelope = np.abs(analytic[4, 500:-500])  # level 5 (7.8 to 15.6 Hz) holds the sine: a flat envelope
    assert envelope.min() > 0.8 * envelope.max() and np.abs(real[4, 500:-500]).min() < 0.05 * envelope.max()
    np.testing.assert_allclose(modwt.inverse(analytic), x, atol=1e-5)
    assert modwt.time_edge == edge_samples(6, modwt.filter_length) and modwt.min_chunk_samples == 2 * modwt.time_edge
    frequencies = modwt.frequencies(N)
    assert len(frequencies) == modwt.n_frequencies(N) == 7 and np.all(np.diff(frequencies) < 0)
    assert len(modwt.scale_grid(N)) == 7
    grid = modwt.resolve_grid(N, band_Hz=(5.0, 40.0))
    assert grid.kept == slice(2, 6, None)  # levels 3 to 6 overlap 5 to 40 Hz: 31.25 to 62.5 ... 3.9 to 7.8 Hz
    assert grid.band_Hz == (pytest.approx(500 / 2 ** 7), pytest.approx(500 / 2 ** 3))
    assert grid.band_scales == (pytest.approx(4 * DT), pytest.approx(32 * DT)) and modwt.restricted(grid) is modwt
    grid = modwt.resolve_grid(N, band_scales=(None, 4 * DT))  # the three finest levels: scales dt, 2 dt, 4 dt
    assert grid.kept == slice(0, 3, None)
    with pytest.raises(ValueError, match="keeps no level"):
        modwt.resolve_grid(N, band_Hz=(300.0, 400.0))
    assert modwt.forward_work_bytes(3, 7, N) > 0 and modwt.inverse_work_bytes(7, N, N) > 0
    free = MODWTOperator(dt_sec=DT, wavelet="db4", levels=None)
    assert not free.fixed_grid and free.n_frequencies(N) == free.levels_for(N) + 1
    free.resolve_grid(N)
    assert free.time_edge == edge_samples(free.levels_for(N), free.filter_length)
    aligned = MODWTOperator(dt_sec=DT, wavelet="db4", levels=6, analytic=True, align=True)
    shifts = aligned.shifts(6)
    lengths = [edge_samples(j, 8) for j in range(1, 7)] + [edge_samples(6, 8)]
    assert aligned.time_edge == max(max(l - 1 - s, s) for l, s in zip(lengths, shifts)) < edge_samples(6, 8)
    assert isinstance(aligned, TimeFrequencyOperator) and aligned.min_chunk_samples == 2 * aligned.time_edge


def test_context_samples_of_the_three_operators(stft, cwt, modwt):
    """The transient a chunk needs from its neighbours."""
    assert stft.context_samples() == stft.nperseg and not stft.circular
    scales = cwt.scale_grid(N)
    assert cwt.context_samples(scales) == int(np.ceil(4 * scales.max())) and not cwt.circular
    with pytest.raises(ValueError, match="scales"):
        cwt.context_samples()
    assert modwt.context_samples() == modwt.time_edge and modwt.circular
