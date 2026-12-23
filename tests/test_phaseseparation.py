"""Phase separation: every separator numbers the phases of a trace uniquely,
so that phases of different clusters never share a catalog row, and runs with its defaults."""

import numpy as np
import pytest

import cats
from cats.stages.phaseseparation import (NewMapFromClusters, PhaseSeparator, SplinePhaseSeparator,
                                         TopoPhaseSeparator1D, TopoPhaseSeparator2D, _min_prominence, _tomato)

NF, NT = 20, 200


def two_clusters_two_bumps():
    """One map with two clusters in time, each with two energy bumps: two phases each."""
    CID = np.zeros((1, NF, NT), np.int32)
    Z = np.zeros((1, NF, NT), np.float32)
    t = np.arange(NT)
    for cid, (t0, t1) in enumerate(((20, 80), (110, 170)), start=1):
        CID[0, 5:15, t0:t1] = cid
        bumps = np.exp(-((t - t0 - 15) / 6.0) ** 2) + np.exp(-((t - t1 + 15) / 6.0) ** 2)
        Z[0, 5:15, :] += 10 * bumps[None, :] * (CID[0, 5:15, :] == cid)
    return CID, Z, t.astype(float)


@pytest.mark.parametrize("separator_class", [TopoPhaseSeparator2D, TopoPhaseSeparator1D, SplinePhaseSeparator])
def test_phase_ids_are_unique_within_a_trace(separator_class):
    """Two clusters of two phases each give four IDs: none is shared between the clusters."""
    CID, Z, time = two_clusters_two_bumps()
    separator = separator_class(dt_sec=1.0, on_distribution_name="spectrogram_SNR")  # the defaults otherwise
    (phases,) = NewMapFromClusters({"spectrogram_SNR": Z}, CID, np.arange(NF, dtype=float), time, [separator],
                                   out_dtypes=[np.int32], out_is_aggr=[True])
    of_first = set(phases[0][CID[0] == 1]) - {0}
    of_second = set(phases[0][CID[0] == 2]) - {0}
    assert of_first and of_second and not (of_first & of_second), (of_first, of_second)
    labels = sorted(set(phases[0][CID[0] > 0]) - {0})
    assert labels == list(range(1, len(labels) + 1))  # contiguous over the trace
    assert not phases[0][CID[0] == 0].any()  # nothing outside the clusters


def test_2d_separator_finds_both_phases_and_keeps_the_event():
    CID, Z, time = two_clusters_two_bumps()
    separator = TopoPhaseSeparator2D(dt_sec=1.0, on_distribution_name="spectrogram_SNR", min_prominence=1.0,
                                     time_dist_len=3)
    (phases,) = NewMapFromClusters({"spectrogram_SNR": Z}, CID, np.arange(NF, dtype=float), time, [separator],
                                   out_dtypes=[np.int32], out_is_aggr=[True])
    assert len(set(phases[0][CID[0] == 1]) - {0}) == 2 and len(set(phases[0][CID[0] == 2]) - {0}) == 2
    assert separator.counter == 5


def test_pipeline_phases_stay_inside_their_cluster():
    """Through the detector on the sample: every phase's span lies inside one cluster's span of the run
    without separation (a merged row would span two clusters), and phases of a cluster share its Event_ID."""
    x = cats.import_sample_data()
    data = np.asarray(x["data"])[0, :1, :60000].astype(np.float32)
    plain = cats.CATSDetector(dt_sec=x["dt"]).detect(data).cluster_catalogs
    separator = TopoPhaseSeparator2D(dt_sec=x["dt"], on_distribution_name="spectrogram_SNR",
                                     infer_params_from_cats=True)
    separated = cats.CATSDetector(dt_sec=x["dt"], phase_separation=separator).detect(data).cluster_catalogs
    assert len(separated) >= len(plain) > 0
    assert separated["Cluster_ID"].is_unique
    frame = cats.CATSDetector(dt_sec=x["dt"]).tf_dt_sec
    for _, row in separated.iterrows():
        inside = ((plain["Time_start_sec"] <= row["Time_start_sec"] + frame)
                  & (plain["Time_end_sec"] >= row["Time_end_sec"] - frame))
        assert inside.any(), row[["Event_ID", "Cluster_ID", "Time_start_sec", "Time_end_sec"]]
    for _, phases in separated.groupby("Event_ID"):
        assert phases["Cluster_ID"].is_unique


# ----------------------------------------------------------------------------- the ToMATo kernel
def test_tomato_two_bumps_births_death_and_basins():
    """Two Gaussian bumps on one row: the births are the peaks, the lower bump dies at the saddle, and the
    labels are the two basins split at the saddle."""
    t = np.arange(200, dtype=float)
    curve = 10 * np.exp(-((t - 60) / 12.0) ** 2) + 7 * np.exp(-((t - 140) / 12.0) ** 2)
    labels, peaks, births, deaths = _tomato(curve[None, :], 0, 1, 0.0, 1.0, 0.0)  # both bumps prominent
    assert list(peaks) == [60, 140] and np.allclose(births, [10.0, 7.0]) and list(deaths) == [0.0, 0.0]
    assert labels.max() == 2  # two live phases: the basins, split at the valley
    valley = 60 + curve[60:140].argmin()
    assert set(labels[0, :valley - 1]) == {1} and set(labels[0, valley + 1:]) == {2}
    labels, peaks, births, deaths = _tomato(curve[None, :], 0, 1, 0.0, 20.0, 0.0)  # the lower bump dies
    assert deaths[0] == 0.0 and np.isclose(deaths[1], curve[valley]) and labels.max() == 1


def test_tomato_merges_every_sub_threshold_cluster_at_a_pixel():
    """Three clusters meet at one pixel: the pixel joins B (its highest neighbour), B dies into A (the lower
    root), and C must die too (prominence 2 below the threshold 8.5). Merging must not
    stop once B has died."""
    Z = np.zeros((3, 5))
    Z[2, 4] = 10.0  # A's peak
    Z[0, 0] = 9.0   # B's peak
    Z[0, 1] = 6.0   # in B: the pixel's highest neighbour
    Z[2, 3] = 5.0   # in A
    Z[2, 1] = 3.0   # C's peak
    Z[1, 2] = 1.0   # the pixel where the three meet
    labels, peaks, births, deaths = _tomato(Z, 1, 1, 0.0, 8.5, -np.inf)
    assert list(births) == [10.0, 9.0, 3.0] and list(deaths) == [-np.inf, 1.0, 1.0]
    assert labels.max() == 1 and labels[Z > 0].min() == 1


def test_tomato_does_not_depend_on_the_scan_order():
    """The transposed map gives the transposed labels (no ties: continuous densities)."""
    rng = np.random.default_rng(1)
    Z = rng.random((30, 40))
    Z = np.exp(-((np.arange(30)[:, None] - 12) / 8.0) ** 2 - ((np.arange(40)[None, :] - 25) / 10.0) ** 2) + 0.3 * Z
    labels, peaks, births, deaths = _tomato(Z, 1, 1, 0.0, 0.2, -np.inf)
    labels_t, peaks_t, births_t, deaths_t = _tomato(np.ascontiguousarray(Z.T), 1, 1, 0.0, 0.2, -np.inf)
    assert np.array_equal(labels_t.T, labels) and np.array_equal(births, births_t) and np.array_equal(deaths, deaths_t)
    assert labels.max() >= 1 and (labels > 0).all()
    assert np.all(births[np.isinf(deaths)] - 0.2 >= 0)  # a live cluster's peak is above the threshold


def test_min_prominence_matches_the_python_estimate():
    rng = np.random.default_rng(0)
    for max_k in (None, 3):
        for _ in range(50):
            p = np.sort(rng.random(rng.integers(1, 12)) * 10)
            old = PhaseSeparator.estimate_min_prominence(p, max_k=max_k, min_k=1)
            assert np.isclose(_min_prominence(p, -1 if max_k is None else max_k, 1), old)
    assert _min_prominence(np.zeros(0), -1, 1) == 0.0


def test_1d_separator_on_the_one_row_kernel_splits_at_the_valley():
    """The 1D separator's phases are the basins of the projection's prominent peaks: the two bumps of a
    cluster give two phases split at the valley, and the prominence inferred from the persistence diagram
    keeps both."""
    CID, Z, time = two_clusters_two_bumps()
    separator = TopoPhaseSeparator1D(dt_sec=1.0, on_distribution_name="spectrogram_SNR", time_dist_len=3)
    (phases,) = NewMapFromClusters({"spectrogram_SNR": Z}, CID, np.arange(NF, dtype=float), time, [separator],
                                   out_dtypes=[np.int32], out_is_aggr=[True])
    first = phases[0][10, 20:80]
    changes = np.flatnonzero(np.diff(first))
    assert set(first) == {1, 2} and len(changes) == 1  # two phases (numbered in creation order: equal peaks)
    assert abs(changes[0] + 20 - 50) <= 3  # split near the valley between the bumps at 35 and 65


# ----------------------------------------------------------------------------- the fused driver
class _PerCluster2D(TopoPhaseSeparator2D):
    """The per-cluster path (kept for callables), forced."""
    def separate_groups(self, *args):
        return None


class _PerCluster1D(TopoPhaseSeparator1D):
    def separate_groups(self, *args):
        return None


FUSED_CASES = [
    ("2D inferred", TopoPhaseSeparator2D, _PerCluster2D, dict(infer_params_from_cats=True)),
    ("2D persistence gap", TopoPhaseSeparator2D, _PerCluster2D, dict(time_dist_len=2)),
    ("2D smoothed, octaves", TopoPhaseSeparator2D, _PerCluster2D,
     dict(infer_params_from_cats=True, density_estimator=True, freq_dist_octaves=0.5)),
    ("1D rel_mean inferred", TopoPhaseSeparator1D, _PerCluster1D, dict(infer_params_from_cats=True)),
    ("1D max, three phases, period from time", TopoPhaseSeparator1D, _PerCluster1D,
     dict(density_estimator="max", max_num_phases=3, period_estimator="time")),
]


def _phase_map(separator, result, model, aggr=None):
    separator.update_params(model)
    separator.reset()
    (phases,) = NewMapFromClusters({"spectrogram_SNR": result.spectrogram_SNR}, result.spectrogram_cluster_ID,
                                   np.asarray(result.frequencies, float),
                                   np.arange(result.spectrogram_cluster_ID.shape[-1]) * model.tf_dt_sec, [separator],
                                   out_dtypes=[np.int32], out_is_aggr=[True], aggr_clustering_axis=aggr)
    return phases, separator.counter


@pytest.mark.parametrize("name, fast_class, slow_class, kwargs", FUSED_CASES, ids=[c[0] for c in FUSED_CASES])
def test_fused_driver_equals_the_per_cluster_path(name, fast_class, slow_class, kwargs):
    """`separate_groups` (every cluster of every trace in one numba call) gives the phase map and the counter of
    the per-cluster path, on the sample's first two traces and with an aggregated clustering (components)."""
    x = cats.import_sample_data()
    for data, aggr in ((np.asarray(x["data"])[0, :2, :40000].astype(np.float32), None),
                       (np.asarray(x["data"])[:2, :3, :40000].astype(np.float32), 1)):
        model = cats.CATSDetector(dt_sec=x["dt"]) if aggr is None else cats.CATSDetector(dt_sec=x["dt"], aggr_clustering_axis=aggr)
        result = model.detect(data, full_info=["spectrogram_SNR", "spectrogram_cluster_ID"])
        assert len(result.cluster_catalogs) > 0
        fast = fast_class(dt_sec=x["dt"], on_distribution_name="spectrogram_SNR", **kwargs)
        slow = slow_class(dt_sec=x["dt"], on_distribution_name="spectrogram_SNR", **kwargs)
        assert fast.separate_groups.__func__ is not slow.separate_groups.__func__
        phases_fast, counter_fast = _phase_map(fast, result, model, aggr)
        phases_slow, counter_slow = _phase_map(slow, result, model, aggr)
        assert phases_fast.max() > 0 and counter_fast == counter_slow
        np.testing.assert_array_equal(phases_fast, phases_slow)


def test_a_callable_projection_takes_the_per_cluster_path():
    CID, Z, time = two_clusters_two_bumps()
    separator = TopoPhaseSeparator1D(dt_sec=1.0, on_distribution_name="spectrogram_SNR", time_dist_len=3,
                                     density_estimator=lambda t, f, d: np.bincount(t, weights=d)[t.min():])
    assert separator.separate_groups(None, None, None, None) is None
    (phases,) = NewMapFromClusters({"spectrogram_SNR": Z}, CID, np.arange(NF, dtype=float), time, [separator],
                                   out_dtypes=[np.int32], out_is_aggr=[True])
    assert set(phases[0][CID[0] > 0]) == {1, 2, 3, 4} and separator.counter == 5


# ----------------------------------------------------------------------------- the inferred prominence
def two_separated_peaks():
    """One cluster of 10 rows x 80 frames on a trimmed level of SNR 6 with two peaks in time, SNR 36 at frame
    40 and 26 at frame 80: the lower peak rises 20 above the saddle, above the `minSNR` 8 of the tests."""
    CID = np.zeros((1, NF, 120), np.int32)
    Z = np.zeros((1, NF, 120), np.float32)
    t = np.arange(120)
    CID[0, 5:15, 20:100] = 1
    curve = 6 + 30 * np.exp(-((t - 40) / 5.0) ** 2) + 20 * np.exp(-((t - 80) / 5.0) ** 2)
    Z[0, 5:15] = curve[None, :] * (CID[0, 5:15] == 1)
    return CID, Z


@pytest.mark.parametrize("separator_class", [TopoPhaseSeparator1D, _PerCluster1D])
def test_1d_separator_with_inferred_params_splits_two_separated_peaks(separator_class):
    """With `infer_params_from_cats=True` the prominence is the model's `minSNR` and the projection stays in
    SNR units: divided by its maximum, no peak would rise `minSNR` above a saddle and every cluster would
    stay one phase."""
    CID, Z = two_separated_peaks()
    model = cats.CATSDetector(dt_sec=0.01, minSNR=8.0)
    separator = separator_class(dt_sec=model.tf_dt_sec, on_distribution_name="spectrogram_SNR",
                                infer_params_from_cats=True)
    separator.update_params(model)
    assert separator.norm_func is None and separator.min_prominence == 8.0
    (phases,) = NewMapFromClusters({"spectrogram_SNR": Z}, CID, np.linspace(1.0, 50.0, NF),
                                   np.arange(CID.shape[-1]) * model.tf_dt_sec, [separator],
                                   out_dtypes=[np.int32], out_is_aggr=[True])
    row = phases[0][10, 20:100]
    changes = np.flatnonzero(np.diff(row))
    assert set(row) == {1, 2} and len(changes) == 1
    assert abs(changes[0] + 20 - 60) <= 3  # split near the saddle between the peaks at 40 and 80


def test_spline_separator_inferred_prominence_in_snr_units():
    """The spline separator shares the rule: the inferred `minSNR` is compared with a projection in SNR units
    (the 'rel_mean' curve, peak 36), not with one divided by its maximum."""
    CID, Z = two_separated_peaks()
    model = cats.CATSDetector(dt_sec=0.01, minSNR=8.0)
    separator = SplinePhaseSeparator(dt_sec=model.tf_dt_sec, on_distribution_name="spectrogram_SNR",
                                     infer_params_from_cats=True)
    separator.update_params(model)
    assert separator.norm_func is None and separator.min_prominence == 8.0
    freq_inds, time_inds = np.nonzero(CID[0])
    curve = separator.time_projector(time_inds, freq_inds, Z[0][freq_inds, time_inds].astype(np.float64))
    assert np.isclose(curve.max(), 36.0, rtol=1e-6)


def test_explicit_norm_func_with_inferred_prominence():
    """An inferred prominence is in SNR units: a normalising `norm_func` is refused, `np.max` (the former
    default, what saved models carry) is replaced by None, and the separator survives the JSON round trip
    (`cls(**model_dump())`)."""
    kwargs = dict(dt_sec=1.0, on_distribution_name="spectrogram_SNR", infer_params_from_cats=True)
    for separator_class in (TopoPhaseSeparator1D, TopoPhaseSeparator2D, SplinePhaseSeparator):
        with pytest.raises(ValueError, match="norm_func"):
            separator_class(norm_func=np.sum, **kwargs)
        separator = separator_class(norm_func=np.max, **kwargs)
        assert separator.norm_func is None
        assert type(separator)(**separator.model_dump()).norm_func is None
    # an explicit prominence keeps the normalisation
    assert TopoPhaseSeparator1D(dt_sec=1.0, on_distribution_name="spectrogram_SNR").norm_func is np.max


@pytest.mark.parametrize("kwargs", [dict(infer_params_from_cats=True), dict(min_prominence=0.3)],
                         ids=["inferred", "explicit on the normalised curve"])
def test_spline_separator_splits_two_separated_peaks(kwargs):
    """A first peak without a spline minimum before it rises from the cluster's first frame: its prominence is
    30 (0.83 normalised), not 0, with which any positive `min_prominence` would merge the second phase
    into the first."""
    CID, Z = two_separated_peaks()
    model = cats.CATSDetector(dt_sec=0.01, minSNR=8.0)
    separator = SplinePhaseSeparator(dt_sec=model.tf_dt_sec, on_distribution_name="spectrogram_SNR", **kwargs)
    separator.update_params(model)
    (phases,) = NewMapFromClusters({"spectrogram_SNR": Z}, CID, np.linspace(1.0, 50.0, NF),
                                   np.arange(CID.shape[-1]) * model.tf_dt_sec, [separator],
                                   out_dtypes=[np.int32], out_is_aggr=[True])
    row = phases[0][10, 20:100]
    changes = np.flatnonzero(np.diff(row))
    assert set(row) == {1, 2} and len(changes) == 1
    assert abs(changes[0] + 20 - 60) <= 3  # split at the spline minimum between the peaks at 40 and 80
