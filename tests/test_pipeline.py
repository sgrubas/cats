"""One pipeline behind the presets: `CATS` with both switches gives the detector's
intervals and the denoiser's signal in one run, a chunked denoising equals the unchunked one (the double
concatenation of `signal_denoised` in CATS 0.3), the CWT preset accepts its older parameter names, and
the presets are the switches they claim."""

import warnings

import numpy as np
import pytest

import cats
from cats.pipeline import CATS

DT = 0.002


@pytest.fixture(scope="module")
def traces():
    rng = np.random.default_rng(3)
    n = 20000
    x = rng.standard_normal((2, n)).astype(np.float32)
    t = np.arange(n) * DT
    for k, t0 in enumerate((8.0, 24.0)):
        burst = np.exp(-((t - t0) / 0.6) ** 2) * np.sin(2 * np.pi * 12.0 * (t - t0))
        x += 12.0 * burst[None, :]
    return x


@pytest.fixture(scope="module")
def parameters():
    return dict(dt_sec=DT, minSNR=6.0, stft_window_sec=0.5, cluster_size_t_sec=0.3, cluster_size_f_Hz=10.0,
                freq_bandpass_Hz=(2.0, 60.0))


def test_presets_are_the_switches(parameters):
    detector = cats.CATSDetector(**parameters)
    denoiser = cats.CATSDenoiser(**parameters)
    cwt = cats.CATSDenoiserCWT(dt_sec=DT)
    assert isinstance(detector, CATS) and isinstance(denoiser, CATS) and isinstance(cwt, CATS)
    assert (detector.projection, detector.inverse_transform, detector.transform) == (True, False, "stft")
    assert (denoiser.projection, denoiser.inverse_transform, denoiser.transform) == (False, True, "stft")
    assert (cwt.projection, cwt.inverse_transform, cwt.transform) == (False, True, "cwt")
    assert detector.operator.name == "STFT" and cwt.operator.name == "CWT" and cwt.CWT is cwt.operator
    assert detector.result_class is cats.CATSDetectionResult and cwt.result_class is cats.CATSDenoisingCWTResult
    assert "signal_denoised" not in cats.CATSDetector.get_default_keys()
    assert "detected_intervals" not in cats.CATSDenoiser.get_default_keys()


def test_one_run_gives_intervals_and_the_denoised_signal(traces, parameters):
    both = CATS(projection=True, inverse_transform=True, **parameters).run(traces)
    detection = cats.CATSDetector(**parameters).detect(traces)
    denoising = cats.CATSDenoiser(**parameters).denoise(traces)
    assert type(both) is cats.CATSResult
    for ind in np.ndindex(detection.detected_intervals.shape):
        np.testing.assert_array_equal(both.detected_intervals[ind], detection.detected_intervals[ind])
        np.testing.assert_array_equal(both.picked_features[ind], detection.picked_features[ind])
    np.testing.assert_array_equal(both.signal_denoised, denoising.signal_denoised)
    assert len(both.cluster_catalogs) == len(detection.cluster_catalogs) == len(denoising.cluster_catalogs)
    assert both.memory_info["stage_peaks"].keys() >= {"STFT", "Projecting intervals", "Inverse STFT"}


def _rows_touching(catalog, cuts_sec, margin):
    """The catalog rows whose span contains a cut (a cluster the chunked run splits in two)."""
    touching = np.zeros(len(catalog), dtype=bool)
    for cut in cuts_sec:
        touching |= (catalog["Time_start_sec"] - margin <= cut) & (cut <= catalog["Time_end_sec"] + margin)
    return touching


def _run_chunked(model, traces, keys, n_chunks, monkeypatch):
    monkeypatch.setattr(type(model), "split_data_by_memory", lambda self, x, /, full_info, to_file: n_chunks)
    return model.apply(traces, full_info=keys)


@pytest.mark.parametrize("kind", ["detector", "denoiser", "cwt", "modwt"])
@pytest.mark.parametrize("batch", [(0,), (2, 0)])
def test_a_batch_without_traces(traces, parameters, kind, batch, tmp_path):
    """No traces in, no traces out: the arrays and the catalog of a run on data, without entries."""
    model = {"detector": lambda: cats.CATSDetector(**parameters), "denoiser": lambda: cats.CATSDenoiser(**parameters),
             "cwt": lambda: cats.CATSDenoiserCWT(dt_sec=DT), "modwt": lambda: cats.CATSDenoiserMODWT(dt_sec=DT)}[kind]()
    n = 8000
    data = np.broadcast_to(traces[:1, :n], (1,) * len(batch) + (n,))
    expected = model.run(data, full_info=True)
    result = model.run(np.zeros(batch + (n,), traces.dtype), full_info=True)
    for name in model.get_all_keys():
        array, reference = getattr(result, name, None), getattr(expected, name, None)
        if isinstance(reference, np.ndarray) and reference.shape[:len(batch)] == (1,) * len(batch) and \
                name not in ("frequencies", "time_frames", "scales", "noise_threshold_conversion"):
            assert array.shape == batch + reference.shape[len(batch):] and array.dtype == reference.dtype, name
    assert len(result.cluster_catalogs) == 0
    assert list(result.cluster_catalogs.columns) == list(expected.cluster_catalogs.columns)
    result.save(tmp_path / "empty.npz")
    loaded = type(result).load(tmp_path / "empty.npz").cluster_catalogs
    assert (loaded.dtypes == result.cluster_catalogs.dtypes).all()

    with pytest.raises(ValueError, match="no samples"):
        model.run(np.zeros((2, 0)))


@pytest.mark.parametrize("kind", ["detector", "denoiser", "cwt", "modwt"])
def test_chunked_equals_unchunked(traces, parameters, kind, monkeypatch):
    """The default `chunk_context_sec='frames'`: the cores are whole B-E-DATE frames of the record
    and the context whole neighbouring frames (a circular transform's from the record's other end), so the maps,
    the noise levels, the masks, the likelihood and the denoised signal of three chunks equal the whole run's:
    bit for bit on the STFT (frame-wise FFTs), to float32 rounding on the CWT and the MODWT (the FFT lengths and
    the Hilbert transform's tails). The catalog differs only by the clusters that cross a cut, two rows each."""
    if kind == "cwt":
        model = cats.CATSDenoiserCWT(dt_sec=DT, minSNR=6.0, cluster_size_t_sec=0.3, cluster_size_f_octaves=0.5,
                                     freq_bandpass_Hz=(2.0, 60.0))
    elif kind == "modwt":
        model = cats.CATSDenoiserMODWT(dt_sec=DT, minSNR=6.0, freq_bandpass_Hz=(2.0, 60.0))
    else:
        model = cats.CATSDenoiser(**parameters) if kind == "denoiser" else cats.CATSDetector(**parameters)
    keys = ["spectrogram_SNR", "spectrogram_trim_mask", "noise_std", "spectrogram_cluster_ID", "likelihood"]
    whole = model.apply(traces, full_info=keys)
    chunked = _run_chunked(model, traces, keys, 3, monkeypatch)
    info = chunked.memory_info["chunk_context"]
    assert chunked.memory_info["n_chunks"] == 3 and info["mode"] == "frames" and len(info["cores"]) == 3
    assert chunked.time_npts == whole.time_npts and chunked.spectrogram_SNR.shape == whole.spectrogram_SNR.shape
    np.testing.assert_array_equal(chunked.frequencies, whole.frequencies)
    np.testing.assert_allclose(chunked.time_frames, whole.time_frames, atol=1e-9)  # the record's frames
    exact = kind in ("detector", "denoiser")
    for name in ("spectrogram_SNR", "noise_std"):
        a, b = getattr(whole, name), getattr(chunked, name)
        if exact:
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6 * np.abs(a).max())
    np.testing.assert_array_equal(chunked.spectrogram_trim_mask, whole.spectrogram_trim_mask)
    np.testing.assert_array_equal(chunked.spectrogram_cluster_ID > 0, whole.spectrogram_cluster_ID > 0)
    if getattr(whole, "likelihood", None) is not None:
        np.testing.assert_allclose(chunked.likelihood, whole.likelihood, rtol=1e-5, atol=1e-6 * whole.likelihood.max())
    if kind != "detector":
        assert chunked.signal_denoised.shape == whole.signal_denoised.shape == traces.shape
        scale = np.abs(whole.signal_denoised).max()
        np.testing.assert_allclose(chunked.signal_denoised, whole.signal_denoised, rtol=0, atol=(0 if exact else 1e-4) * scale)
    cuts = [core[0] * DT for core in info["cores"][1:]]
    margin = 2 * model.tf_dt_sec
    whole_rows, chunked_rows = whole.cluster_catalogs, chunked.cluster_catalogs
    crossing = _rows_touching(whole_rows, cuts, margin)
    assert len(chunked_rows) == len(whole_rows) + crossing.sum()  # every crossing cluster: two pieces
    kept = whole_rows[~crossing]
    for trace, row in kept.iterrows():  # every other row is reproduced as it is, on its trace
        of_trace = chunked_rows.loc[[trace]]
        same = (np.abs(of_trace["Time_start_sec"] - row["Time_start_sec"]) <= 1e-9) & \
               (np.abs(of_trace["Time_end_sec"] - row["Time_end_sec"]) <= 1e-9)
        assert same.sum() == 1, row[["Time_start_sec", "Time_end_sec"]]
        twin = of_trace[same].iloc[0]
        assert abs(twin["Time_SNR_peak_sec"] - row["Time_SNR_peak_sec"]) <= 1e-9
    for _, row in whole_rows[crossing].iterrows():  # the pieces of a crossing cluster cover its span
        pieces = chunked_rows[(chunked_rows["Time_start_sec"] >= row["Time_start_sec"] - margin) &
                              (chunked_rows["Time_end_sec"] <= row["Time_end_sec"] + margin)]
        assert len(pieces) >= 2 and abs(pieces["Time_start_sec"].min() - row["Time_start_sec"]) <= margin
        assert abs(pieces["Time_end_sec"].max() - row["Time_end_sec"]) <= margin


@pytest.fixture(scope="module")
def traces_3c():
    """Three components of four traces, (components, traces, samples): noise and the two 12 Hz bursts of `traces`
    with fixed Z, N, E amplitudes (linear particle motion)."""
    rng = np.random.default_rng(5)
    n = 20000
    x = rng.standard_normal((3, 4, n)).astype(np.float32)
    t = np.arange(n) * DT
    direction = np.array([1.0, 0.6, 0.3], dtype=np.float32)[:, None, None]
    for t0 in (8.0, 24.0):
        burst = np.exp(-((t - t0) / 0.6) ** 2) * np.sin(2 * np.pi * 12.0 * (t - t0))
        x += 12.0 * direction * burst[None, None, :].astype(np.float32)
    return x


@pytest.mark.parametrize("mode", [None, 1.5])
def test_chunk_context_modes(traces, parameters, mode, monkeypatch):
    """The other settings of `chunk_context_sec`: None cuts and runs the chunks as records (the behaviour of
    CATS 0.3: the denoised signal equals the whole run's away from the cuts and the record's ends only); a duration
    pads sample cuts, so the samples at the cuts are not zeroed and the denoised signal there is the whole
    run's within the noise frames' difference."""
    model = cats.CATSDenoiser(chunk_context_sec=mode, **parameters)
    whole = model.apply(traces)
    chunked = _run_chunked(model, traces, False, 3, monkeypatch)
    info = chunked.memory_info["chunk_context"]
    assert info["mode"] == ("none" if mode is None else "duration") and len(info["cores"]) == 3
    n = traces.shape[-1]
    inside = np.ones(n, dtype=bool)
    inside[:2000] = inside[-2000:] = False
    for a, _ in info["cores"][1:]:
        inside[a - 1500:a + 1500] = False
    np.testing.assert_allclose(chunked.signal_denoised[:, inside], whole.signal_denoised[:, inside], atol=0.5)
    if mode is not None:
        assert info["context_samples"] >= round(mode / DT) and info["context_samples"] % model.stft_hop_len == 0
        for a, _ in info["cores"][1:]:  # nothing zeroed at the cuts: the context covers the window
            near = slice(a - 300, a + 300)
            np.testing.assert_allclose(chunked.signal_denoised[:, near], whole.signal_denoised[:, near], atol=0.5)


def test_chunk_plan_and_context(parameters):
    """The plan of the default mode: the cores are contiguous cuts at frame boundaries whose union is the record;
    a padded chunk holds whole rows of the record's frame table, every row its core overlaps and at least `whole`
    rows beyond on each side; the planning context is at least the transform's transient and the clustering
    neighbourhood; a circular transform's end chunks take their context from the record's other end."""
    from cats.common.arrays import get_interval_division
    n = 120000  # 240 s: several stationary frames
    for model in (cats.CATSDenoiser(**parameters), cats.CATSDenoiserMODWT(dt_sec=DT, freq_bandpass_Hz=(2.0, 60.0))):
        grid = model.resolve_run_grid(n)
        hop = model._samples_per_frame(grid)
        context, context_frames, whole = model.chunk_context(grid)
        frame_samples = model.resolved.stationary_frame_len * hop
        assert whole >= 1 and context == (whole + 1) * frame_samples  # a partial frame and the whole ones
        assert context >= grid.context_samples and context_frames >= model.resolved.cluster_size_t_len
        table = get_interval_division(len(grid.operator.forward_time_axis(n)), model.resolved.stationary_frame_len)
        starts = {int(row[0]) * hop for row in table}
        ends = {min((int(row[1]) + 1) * hop, n) for row in table}
        plan = model.chunk_plan(n, 4, grid)
        assert plan[0].core[0] == 0 and plan[-1].core[1] == n and all(c.core[0] % hop == 0 for c in plan)
        assert all(a.core[1] == b.core[0] for a, b in zip(plan, plan[1:]))
        for c in plan:
            assert all(s0 in starts and s1 in ends for s0, s1 in c.pieces)  # whole rows of the record's table
            inner = 0 < c.core[0] and c.core[1] < n
            assert c.n_padded == sum(s1 - s0 for s0, s1 in c.pieces) >= c.core[1] - c.core[0] + 2 * whole * frame_samples * inner
            assert c.frames[0, 0] == 0 and c.core_frames[1] - c.core_frames[0] == len(grid.operator.forward_time_axis(c.core[1] - c.core[0]))
        circular = grid.operator.circular
        assert (len(plan[0].pieces) == 2) == circular and (plan[0].pieces[0][1] == n) == circular
        assert (plan[-1].pieces[-1][0] == 0) == circular
    # a duration and None
    for value, mode in ((2.0, "duration"), (None, "none")):
        model = cats.CATSDenoiser(chunk_context_sec=value, **parameters)
        plan = model.chunk_plan(n, 3, model.resolve_run_grid(n))
        assert all(c.mode == mode for c in plan) and plan[0].core[0] == 0 and plan[-1].core[1] == n
        assert all(a.core[1] == b.core[0] for a, b in zip(plan, plan[1:]))


def test_chunks_are_not_shorter_than_a_stationary_frame(parameters):
    """Close to the smallest budget that holds the context the planner stops at one stationary frame per chunk: shorter
    cores read the same frames, so they save no memory and repeat the work (152 chunks on a record of 11 frames)."""
    model = cats.CATSDenoiser(**{**parameters, "stationary_frame_sec": 20.0})
    n = 200000
    x = np.zeros((2, n), dtype=np.float32)
    grid = model.resolve_run_grid(n)
    frame = model.resolved.stationary_frame_len * model._samples_per_frame(grid)
    info = model.memory_usage_estimate(x, full_info=False)
    room = info["variable"] * (2 * model.chunk_context(grid)[0] + 500) / n  # the context and a core of 500 samples
    cats.set_max_memory_for_cats(int((info["fixed"] + room) / model.CHUNK_BUDGET_SHARE))
    try:
        n_chunks = model.split_data_by_memory(x, full_info=False, to_file=False)
    finally:
        cats.set_max_memory_for_cats(-1)
    plan = model.chunk_plan(n, n_chunks, grid)
    assert n_chunks == int(np.ceil(n / frame)) and plan[0].mode == "frames"
    assert max(c.n_padded for c in plan) == max(c.n_padded for c in model.chunk_plan(n, 4 * n_chunks, grid))


def test_chunk_result_does_not_keep_the_padded_arrays(traces, parameters):
    """The arrays of a chunk's result own their data (the signal is a view of the input): a view of the padded
    array would keep the context of every chunk in memory until the concatenation."""
    model = cats.CATSDenoiser(**parameters)
    n = traces.shape[-1]
    grid = model.resolve_run_grid(n)
    for x in (traces, traces[:1]):  # of a single trace a slice is contiguous too
        chunk = model.chunk_plan(n, 3, grid)[1]
        result = model._run(x[..., slice(*chunk.pieces[0])], grid, full_info=True, chunk=chunk)
        for name in type(result).model_fields:
            value = vars(result).get(name)
            if name != "signal" and isinstance(value, np.ndarray) and value.dtype != object:
                owner = value
                while isinstance(owner.base, np.ndarray):
                    owner = owner.base
                assert owner.nbytes <= value.nbytes, name


def test_memory_chunks_with_context():
    """The planner counts the context's share of every chunk and names the frame when even one frame with its
    context does not fit."""
    info = {"available_for_cats": 1e9, "required_by_info": 0.0, "kept": 0.0, "fixed": 1e8, "variable": 8e8,
            "stage_peaks": {}, "min_required": 0.0}
    n = 1_000_000
    without = cats.CATS.memory_chunks(info, False, n, 1, 0)
    with_context = cats.CATS.memory_chunks(info, False, n, 1, 300_000)
    assert with_context > without >= 1
    with pytest.raises(MemoryError, match="stationary_frame_sec"):
        cats.CATS.memory_chunks(info, False, n, 1, 600_000)


def test_one_chunk_carries_no_context():
    """The planner must not charge the context before knowing whether the record has to be
    cut: a record that fits in one chunk would raise MemoryError when the transform's context exceeds the record (the
    CWT preset on three traces of 30000 samples with `full_info='plot'`: 81387 samples of context). The record
    here is one trace of 12000 samples (40694 samples of context, 0.5 GB with the plot payload): the budget the
    test sets is capped by the machine's free memory, and the three-trace record's 3.9 GB did not fit the CI
    runner, which sent the planner into chunking and the context error this test guards against."""
    info = {"available_for_cats": 1e9, "required_by_info": 0.0, "kept": 0.0, "fixed": 1e8, "variable": 5e8,
            "stage_peaks": {}, "min_required": 0.0}
    assert cats.CATS.memory_chunks(info, False, 30_000, 1, 600_000) == 1  # 1e8 + 5e8 fits the planned 8e8
    sample = cats.import_sample_data()
    x, dt = sample["data"][:, :1, :12000], float(sample["dt"])
    model = cats.CATSDenoiserCWT(dt_sec=dt)
    estimate = model.memory_usage_estimate(x, full_info="plot")
    assert model.resolve_run_grid(x.shape[-1]).context_samples > x.shape[-1]
    try:
        cats.set_max_memory_for_cats(int(1.2 * (estimate["fixed"] + estimate["variable"]) / cats.CATS.CHUNK_BUDGET_SHARE))
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no fallback warning either
            assert model.split_data_by_memory(x, full_info="plot", to_file=False) == 1
    finally:
        cats.set_max_memory_for_cats(-1)


def test_cwt_preset_accepts_its_older_names():
    older = cats.CATSDenoiserCWT(dt_sec=DT, cluster_size_scale_octaves=0.75, cluster_distance_scale_octaves=0.5,
                                 bedate_scale_grouping_octaves=0.25)
    newer = cats.CATSDenoiserCWT(dt_sec=DT, cluster_size_f_octaves=0.75, cluster_distance_f_octaves=0.5,
                                 bedate_freq_grouping_octaves=0.25)
    assert older.main_params == newer.main_params
    assert older.cluster_size_f_len == round(0.75 * older.nvoices) and older.freq_group_step == round(0.25 * 16)
    assert "cluster_size_scale_octaves" not in older.main_params
    infos = {i.name: i for i in older.parameter_infos()}
    assert infos["cluster_size_f_octaves"].owner == "CATSDenoiserCWT" and any(i.owner == "CWT" for i in infos.values())
    with pytest.raises(cats.UnknownParameterError):
        cats.CATSDenoiserCWT(dt_sec=DT, cluster_size_scale_octave=1.0)


def test_cwt_run_records_its_grid(traces):
    model = cats.CATSDenoiserCWT(dt_sec=DT, minSNR=5.0, freq_bandpass_Hz=(4.0, 40.0), nvoices=8)
    result = model.denoise(traces[:1], full_info=["scales", "scales_groups_indexes"])
    assert type(result) is cats.CATSDenoisingCWTResult
    assert result.scales is not None and len(result.frequencies) == len(result.scales)
    assert result.tf_dt_sec == DT and result.tf_time_npts == traces.shape[-1]
    assert result.signal_denoised.shape == traces[:1].shape
    assert result.main_params["bandpass_scale_octaves"][0] < result.main_params["bandpass_scale_octaves"][1]


def test_stage_names_follow_the_transform(traces):
    stft = cats.CATSDenoiser(dt_sec=DT).memory_usage_estimate(traces)
    cwt = cats.CATSDenoiserCWT(dt_sec=DT).memory_usage_estimate(traces)
    assert {"STFT", "STFT magnitude", "Inverse STFT"} <= set(stft["stage_peaks"])
    assert {"CWT", "CWT magnitude", "Inverse CWT"} <= set(cwt["stage_peaks"])
    assert "stft_work" in stft["detailed_memory_usage"] and "icwt_work" in cwt["detailed_memory_usage"]


def test_cwt_runs_do_not_alter_the_model(traces):
    """Restricting the scales must not touch the operator, or every run would narrow what the
    next one sees (74 scales at 1.73 to 41 Hz became 66 at 1.97 to 33 Hz after a chunked run)."""
    model = cats.CATSDenoiserCWT(dt_sec=DT, minSNR=6.0, freq_bandpass_Hz=(2.0, 40.0))
    short, long = traces[:, :8000], traces
    first = model.denoise(short)
    model.denoise(long)
    again = model.denoise(short)
    assert model.operator.scales == "log" and model.CWT is model.operator
    np.testing.assert_array_equal(first.frequencies, again.frequencies)
    np.testing.assert_array_equal(first.signal_denoised, again.signal_denoised)
    assert first.main_params["bandpass_scale_octaves"] == again.main_params["bandpass_scale_octaves"]
    assert first.main_params["freq_bandpass_Hz"] == again.main_params["freq_bandpass_Hz"]


@pytest.mark.parametrize("kind", ["detector", "cwt"])
def test_chunked_catalog_times_are_absolute(traces, parameters, kind, monkeypatch):
    """The peak, centroid, arrival and interval times of every chunk but the first stayed
    chunk-relative while `Time_start_sec` was shifted. Every absolute-time column of a cluster found in a chunked
    run equals the whole run's within two frames."""
    from cats.stages.attributes import absolute_time_columns
    if kind == "cwt":
        model = cats.CATSDenoiserCWT(dt_sec=DT, minSNR=6.0, cluster_size_t_sec=0.3, cluster_size_f_octaves=0.5,
                                     freq_bandpass_Hz=(2.0, 60.0))
    else:
        model = cats.CATSDetector(**parameters)
    whole = model.apply(traces).cluster_catalogs
    monkeypatch.setattr(type(model), "split_data_by_memory", lambda self, x, /, full_info, to_file: 3)
    chunked = model.apply(traces).cluster_catalogs
    times = absolute_time_columns(chunked.columns)
    assert {"Time_start_sec", "Time_SNR_peak_sec", "Time_SNR_centroid_sec", "Time_peak_sec", "Onset_peak_freq_0_sec",
            "Arrival_peak_freq_0_sec"} <= set(times)
    if kind == "detector":
        assert {"Interval_start_sec", "Interval_end_sec"} <= set(times)
    tolerance = max(2 * model.tf_dt_sec, 0.05)  # chunk-edge effects move a CWT peak by a few samples, never by a chunk
    later_chunks = chunked[chunked["Time_start_sec"] > traces.shape[-1] * DT / 3]
    assert len(later_chunks) > 0
    for _, row in later_chunks.iterrows():
        twins = whole[np.abs(whole["Time_start_sec"] - row["Time_start_sec"]) <= tolerance]
        assert len(twins) >= 1, row["Time_start_sec"]
        assert (np.abs(twins[times] - row[times]).min(axis=0) <= tolerance).all(), row[times]


def test_a_run_leaves_main_params_alone(traces, parameters):
    """`_run` added `update_cluster_ID` to the user's `cluster_catalogs_opts` dict."""
    model = cats.CATSDetector(cluster_catalogs_opts={}, **parameters)
    before = repr(model.main_params)
    model.detect(traces)
    assert repr(model.main_params) == before and model.main_params["cluster_catalogs_opts"] == {}


def test_cwt_preset_noise_frame_default():
    """The CWT preset estimates the noise in frames of 30 s, like the MODWT preset (its grid is not decimated, so a
    frame given in samples would be short); the pretuned model keeps its own 50 s."""
    model = cats.CATSDenoiserCWT(dt_sec=0.002)
    assert model.stationary_frame_sec == 30.0 and model.resolved.stationary_frame_len == 15000
    assert cats.load_pretuned_CATS("denoiser", time_frequency_base="CWT").stationary_frame_sec == 50.0


def test_file_chunks_carry_their_context(traces, parameters, tmp_path, monkeypatch):
    """`run_to_file`: every saved file chunk is a core run with its context, so the chunks loaded
    and concatenated equal the whole run as the memory chunks do."""
    model = cats.CATSDenoiser(**parameters)
    keys = ["spectrogram_trim_mask", "noise_std"]
    whole = model.denoise(traces, full_info=keys)
    monkeypatch.setattr(type(model), "split_data_by_memory", lambda self, x, /, full_info, to_file: 3)
    model.denoise_to_file(traces, tmp_path / "chunked", full_info=keys)
    files = sorted(tmp_path.glob("chunked_chunk_*.npz"))
    assert len(files) == 3
    parts = [cats.CATSDenoisingResult.load(f) for f in files]
    assert all(p.memory_info["chunk_context"]["mode"] == "frames" for p in parts)
    joined = cats.CATSDenoisingResult.concatenate(*parts)
    assert joined.time_npts == whole.time_npts
    np.testing.assert_array_equal(joined.spectrogram_trim_mask, whole.spectrogram_trim_mask)
    np.testing.assert_array_equal(joined.signal_denoised, whole.signal_denoised)


def test_run_of_a_core_equals_the_whole_runs_span(traces, parameters):
    """`run(x, core=(a, b))`: the record outside the core is context
    only, and the result equals the whole run's span exactly on the STFT."""
    model = cats.CATSDenoiser(**parameters)
    keys = ["spectrogram_SNR", "spectrogram_trim_mask", "noise_std"]
    whole = model.denoise(traces, full_info=keys)
    hop = model.stft_hop_len
    a, b = 40 * hop, 110 * hop
    part = model.denoise(traces, full_info=keys, core=(a, b))
    ja, jb = a // hop, a // hop + len(model.operator.forward_time_axis(b - a))
    assert part.time_npts == b - a and part.memory_info["chunk_context"]["span"] == (a, b)
    np.testing.assert_array_equal(part.spectrogram_SNR, whole.spectrogram_SNR[..., ja:jb])
    np.testing.assert_array_equal(part.spectrogram_trim_mask, whole.spectrogram_trim_mask[..., ja:jb])
    np.testing.assert_array_equal(part.signal_denoised, whole.signal_denoised[..., a:b])
    assert part.noise_std.shape[-1] == len(part.time_frames) >= 1
