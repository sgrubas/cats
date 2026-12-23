"""Batched cluster attributes (`cats.stages.attributes`) against the legacy per-cluster path.

The legacy functions (`calculate_cluster_features`, `default_attributes`, the per-cluster loops of
`NewMapFromClusters` and `update_cluster_ID_by_catalog`) are the reference; they are evaluated in
float64 so the comparison isolates the algorithms from the float32 artefacts of the old pipeline.
"""

from collections import defaultdict
from functools import partial

import numpy as np
import pandas as pd
import pytest

from cats.stages import attributes as attr
from cats.core.clustering import (ClusterCatalogs, apply_units, bbox_peaks, calculate_cluster_features,
                                  calculate_moments, default_attributes, sort_feature_names,
                                  update_cluster_ID_by_catalog)
from cats.core.phaseseparation import NewMapFromClusters, event_id_recorder
from cats.core.utils import give_trace_dim_names, replace_int_by_slice
from tests.regression_utils import RTOL, column_tier

NF, NT = 40, 60


# ----------------------------------------------------------------------------- legacy references
def legacy_catalog(values_dict, CID, freq, time, funcs, aggr, mask=None):
    """The catalog as `ClusterCatalogs` built it before the batched kernels (per-trace, per-cluster loops)."""
    if mask is not None:
        values_dict = {n: (v * mask if v.shape == mask.shape else v) for n, v in values_dict.items()}
    trace_shape = CID.shape[:-2]
    names = give_trace_dim_names(len(trace_shape), aggr, None)
    catalogs = defaultdict(list)
    for ind in np.ndindex(*trace_shape):
        val_ind = replace_int_by_slice(ind, aggr)
        catalog = calculate_cluster_features({n: v[val_ind] for n, v in values_dict.items()}, CID[ind], funcs,
                                             freq, time, "Cluster_ID")
        for name, data in catalog.items():
            catalogs[name].extend(data)
        if (cids := catalog.get("Cluster_ID")) is not None:
            for name, i in zip(names, ind):
                catalogs[name].extend([i] * len(cids))
    catalog = pd.DataFrame(catalogs)
    if len(catalog) > 0:
        catalog.set_index(names, inplace=True)
        apply_units(catalog)
        catalog = catalog[sort_feature_names(catalog.columns)]
    return catalog


def legacy_new_map(values_dict, CID, freq, time, map_funcs, out_dtypes, out_is_aggr, aggr):
    shape_raw = list(values_dict.values())[0].shape
    output_maps = [np.zeros(CID.shape if is_aggr else shape_raw, dtype=dtype) for is_aggr, dtype in zip(out_is_aggr, out_dtypes)]
    for ind in np.ndindex(*CID.shape[:-2]):
        val_ind = replace_int_by_slice(ind, aggr)
        values_ind = {n: v[val_ind] for n, v in values_dict.items()}
        labels = CID[ind]
        for mf in map_funcs:
            if hasattr(mf, "reset"):
                mf.reset()
        for cid in range(1, labels.max() + 1):
            sep_inds = np.nonzero(labels == cid)
            if len(sep_inds[0]) == 0:
                continue
            slices = {}
            for n, v in values_ind.items():
                if v.ndim > 2:
                    new = np.zeros(v.shape[:-2] + (len(sep_inds[0]),), dtype=v.dtype)
                    for i in np.ndindex(*v.shape[:-2]):
                        new[i] = v[i][sep_inds]
                    slices[n] = new
                else:
                    slices[n] = v[sep_inds]
            results = [f(freq[sep_inds[0]], time[sep_inds[1]], slices, sep_inds) for f in map_funcs]
            for out, res in zip(output_maps, results):
                if res.ndim > 1:
                    for i in np.ndindex(*res.shape[:-1]):
                        out[val_ind][i][sep_inds] = res[i]
                else:
                    out[ind][sep_inds] = res
    return output_maps


def legacy_update_cluster_id(cluster_ID, catalog, keep_rows):
    for row in catalog[~keep_rows].itertuples():
        CID = cluster_ID[row.Index]
        CID[CID == row.Cluster_ID] = 0


# ----------------------------------------------------------------------------- synthetic inputs
def random_maps(rng, trace_shape, n_clusters=6):
    """Cluster-ID maps with rectangular clusters, including clusters of 1 to 4 pixels, one empty map
    and one cluster ID without pixels (a gap)."""
    CID = np.zeros(trace_shape + (NF, NT), np.int32)
    maps = list(np.ndindex(*trace_shape)) if trace_shape else [()]
    for k, ind in enumerate(maps):
        if k == 1 and len(maps) > 1:
            continue  # empty map
        for cid in range(1, n_clusters + 1):
            if cid == n_clusters and k == 0:
                continue  # gap: this ID has no pixels
            f0, t0 = rng.integers(0, NF - 6), rng.integers(0, NT - 8)
            if cid <= 4 and k == 0:
                CID[ind + (f0, slice(t0, t0 + cid))] = cid  # 1, 2, 3, 4 pixels in one row
            else:
                CID[ind + (slice(f0, f0 + rng.integers(2, 6)), slice(t0, t0 + rng.integers(2, 8)))] = cid
    return CID


def make_case(seed, trace_shape, values_shape, aggr):
    rng = np.random.default_rng(seed)
    CID = random_maps(rng, trace_shape)
    values = {"spectrogram": (rng.random(values_shape + (NF, NT)) + 0.1).astype(np.float32),
              "spectrogram_SNR": (rng.random(values_shape + (NF, NT)) * 10).astype(np.float32),
              "spectrogram_event_ID": CID.copy()}
    mask = rng.random(values_shape + (NF, NT)) > 0.2
    # a constant-energy cluster and a fully masked (zero-energy) cluster on the first map
    first = next(iter(np.ndindex(*trace_shape))) if trace_shape else ()
    labels = CID[first]
    values["spectrogram_SNR"][(Ellipsis,) + np.nonzero(labels == 5)] = 3.0
    if labels.max() >= 3:
        mask[(Ellipsis,) + np.nonzero(labels == 3)] = False
    freq = np.linspace(1.0, 100.0, NF)
    time = np.arange(NT) * 0.1 + 0.05
    return CID, values, mask, freq, time


CASES = [  # (trace shape of CID, shape of the distributions, aggr_clustering_axis)
    ((3,), (3,), None),
    ((1, 4), (3, 4), 0),
    ((3, 1), (3, 5), 1),
    ((1, 1), (2, 3), (0, 1)),
    ((), (), None),  # a single map without trace dimensions: groups only, the legacy catalog needs an index
]
LEGACY_CASES = CASES[:4]


def as_float64(values):
    return {n: (v.astype(np.float64) if np.issubdtype(v.dtype, np.floating) else v) for n, v in values.items()}


def assert_catalogs_match(new, old, rtol_c=1e-8, rtol_d=1e-8):
    assert list(new.columns) == list(old.columns)
    assert new.index.equals(old.index)
    for col in old.columns:
        a, b = new[col].to_numpy(np.float64), old[col].to_numpy(np.float64)
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"{col}: NaN positions"
        assert np.array_equal(np.isinf(a), np.isinf(b)), f"{col}: inf positions"
        finite = np.isfinite(a) & np.isfinite(b)
        tier = column_tier(col)
        if tier in ("A", "B"):
            assert np.array_equal(a[finite], b[finite]), f"{col} (tier {tier}) must be identical"
        else:
            rtol = rtol_c if tier == "C" else rtol_d
            scale = np.abs(b[finite]).max() if finite.any() else 1.0  # values near 0 by cancellation
            assert np.allclose(a[finite], b[finite], rtol=rtol, atol=rtol * scale), f"{col} (tier {tier})"


# ----------------------------------------------------------------------------- tests
@pytest.mark.parametrize("trace_shape, values_shape, aggr", CASES)
def test_groups_reproduce_nonzero(trace_shape, values_shape, aggr):
    CID, *_ = make_case(0, trace_shape, values_shape, aggr)
    groups = attr.ClusterGroups(CID, aggr)
    expected = []
    for m, ind in enumerate(np.ndindex(*trace_shape) if trace_shape else [()]):
        labels = CID[ind]
        for cid in range(1, labels.max() + 1):
            fi, ti = np.nonzero(labels == cid)
            if len(fi):
                expected.append((m, cid, fi, ti))
    assert groups.n_groups == len(expected)
    for g, (m, cid, fi, ti) in enumerate(expected):
        assert groups.map_of_group[g] == m and groups.cluster_id[g] == cid
        gf, gt = groups.pixels(g)
        assert np.array_equal(gf, fi) and np.array_equal(gt, ti)  # same pixels, same row-major order
    assert np.array_equal(groups.sizes, [len(e[2]) for e in expected])


def test_single_map_without_trace_dimensions():
    CID, values, mask, freq, time = make_case(0, (), (), None)
    catalog = ClusterCatalogs(values, CID, freq, time, mask=mask)
    assert len(catalog) == attr.ClusterGroups(CID).n_groups and list(catalog.columns)[:2] == ["Event_ID", "Cluster_ID"]


@pytest.mark.parametrize("trace_shape, values_shape, aggr", LEGACY_CASES)
def test_default_kernels_match_legacy_in_float64(trace_shape, values_shape, aggr):
    CID, values, mask, freq, time = make_case(1, trace_shape, values_shape, aggr)
    values = as_float64(values)  # both paths in float64: the comparison is about the formulas
    new = ClusterCatalogs(values, CID, freq, time, mask=mask, aggr_clustering_axis=aggr)
    old = legacy_catalog(values, CID, freq, time, [event_id_recorder, default_attributes], aggr, mask)
    assert_catalogs_match(new, old)
    assert new["Event_ID"].dtype == np.int32 and new["Cluster_ID"].dtype == np.int64
    assert new["Nonzero_Bins"].dtype == np.int64
    assert all(new[c].dtype == np.float64 for c in new.columns if c.startswith("SNR_"))


@pytest.mark.parametrize("trace_shape, values_shape, aggr", CASES[:3])
def test_float32_legacy_within_tiers(trace_shape, values_shape, aggr):
    """Against the float32 legacy pipeline: identifiers, bounds and peaks identical, the rest within the tiers."""
    CID, values, mask, freq, time = make_case(2, trace_shape, values_shape, aggr)
    new = ClusterCatalogs(values, CID, freq, time, mask=mask, aggr_clustering_axis=aggr)
    old = legacy_catalog(values, CID, freq, time, [event_id_recorder, default_attributes], aggr, mask)
    for col in old.columns:
        tier = column_tier(col)
        a, b = new[col].to_numpy(np.float64), old[col].to_numpy(np.float64)
        finite = np.isfinite(a) & np.isfinite(b)
        if tier in ("A", "B"):
            assert np.array_equal(a[finite], b[finite]), col
        elif col != "SNR_kurtosis":  # the float32 fourth power of the legacy code overflows
            rtol = RTOL[tier] * 30  # float32 sums of the legacy path
            scale = np.abs(b[finite]).max() if finite.any() else 1.0
            assert np.allclose(a[finite], b[finite], rtol=rtol, atol=rtol * scale), col


def test_default_kernel_columns_equal_legacy_keys():
    CID, values, mask, freq, time = make_case(3, (1, 4), (3, 4), 0)
    groups = attr.ClusterGroups(CID, 0)
    values4 = {n: groups.view(v, n) for n, v in values.items()}
    masks = {n: groups.view(mask) if v.shape == mask.shape else None for n, v in values.items()}
    kernels = attr.default_attribute_kernels()
    names = []
    for kernel in kernels[1:]:
        kernel(groups, freq, time, values4, masks)
        names += list(kernel.columns)
    fi, ti = groups.pixels(0)
    slices = attr.legacy_slices(groups, 0, values4, masks, fi, ti)
    assert names == list(default_attributes(freq[fi], time[ti], slices, (fi, ti)).keys())
    assert kernels[0].columns == tuple(event_id_recorder(freq[fi], time[ti], slices, (fi, ti)).keys())


def my_custom_attribute(freq, time, values_dict, inds, my_input="squared"):
    amplitudes = values_dict["spectrogram"]
    volume = time.std() * freq.std() * amplitudes.mean()
    return {"my_attribute": volume ** 2 if my_input == "squared" else volume}


def first_wins(freq, time, values_dict, inds):
    return {"Nonzero_Bins": -1, "my_attribute": -1.0}


@pytest.mark.parametrize("trace_shape, values_shape, aggr", [CASES[0], CASES[1]])
def test_legacy_functions_through_adapter(trace_shape, values_shape, aggr):
    CID, values, mask, freq, time = make_case(4, trace_shape, values_shape, aggr)
    funcs = [event_id_recorder, bbox_peaks, partial(calculate_moments, order=2, interpretable_only=True),
             partial(my_custom_attribute, my_input="no"), partial(default_attributes, aggr_func=np.max), first_wins]
    values64 = as_float64(values)
    new = ClusterCatalogs(values64, CID, freq, time, feature_funcs=funcs, mask=mask, aggr_clustering_axis=aggr)
    old = legacy_catalog(values64, CID, freq, time, funcs, aggr, mask)
    assert_catalogs_match(new, old)
    assert (new["Nonzero_Bins"] > 0).all() and (new["my_attribute"] != -1.0).all()  # first function wins


def test_user_kernel_and_kernel_order():
    class PixelCount(attr.AttributeKernel):
        columns = ("My_count",)

        def __call__(self, groups, freq, time, values, masks):
            return groups.sizes.reshape(-1, 1).astype(np.float64)

    CID, values, mask, freq, time = make_case(5, (3,), (3,), None)
    catalog = ClusterCatalogs(values, CID, freq, time, attribute_kernels=[PixelCount()],
                              feature_funcs=[event_id_recorder, default_attributes], mask=mask)
    assert np.array_equal(catalog["My_count"].to_numpy(), catalog["Nonzero_Bins"].to_numpy())
    assert list(catalog.columns)[:2] == ["Event_ID", "Cluster_ID"]


@pytest.mark.parametrize("n_traces", [2, 0])
def test_a_catalog_without_clusters_has_the_usual_columns(n_traces):
    """Maps without a cluster, or no maps at all: the columns, their types and the index are those of a catalog
    with clusters, so code that reads a column by its name works for a quiet record."""
    def catalog_of(CID):
        values = {"spectrogram_SNR": np.ones(CID.shape, np.float32), "spectrogram_event_ID": CID}
        return ClusterCatalogs(values, CID, np.arange(NF, dtype=float), np.arange(NT, dtype=float))

    filled = np.zeros((2, NF, NT), np.int32)
    filled[1, 5:9, 10:20] = 1
    expected, catalog = catalog_of(filled), catalog_of(np.zeros((n_traces, NF, NT), np.int32))
    assert len(expected) == 1 and len(catalog) == 0
    pd.testing.assert_series_equal(catalog.dtypes, expected.dtypes)
    assert catalog.index.names == expected.index.names and catalog.index.dtype == expected.index.dtype


@pytest.mark.parametrize("trace_shape, values_shape, aggr", CASES[:4])
def test_update_cluster_id_by_catalog(trace_shape, values_shape, aggr):
    CID, values, mask, freq, time = make_case(6, trace_shape, values_shape, aggr)
    catalog = ClusterCatalogs(values, CID, freq, time, mask=mask, aggr_clustering_axis=aggr)
    keep = pd.Series(np.random.default_rng(6).random(len(catalog)) > 0.5, index=catalog.index)
    a, b = CID.copy(), CID.copy()
    update_cluster_ID_by_catalog(a, catalog, keep)
    legacy_update_cluster_id(b, catalog, keep)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, CID)


class Counter:
    """Map function with a per-trace `reset`, as the phase separators have."""

    def __init__(self):
        self.count = 0

    def reset(self):
        self.count = 0

    def __call__(self, freq, time, values, inds):
        self.count += 1
        snr = values["spectrogram_SNR"]
        return (snr.reshape(-1, snr.shape[-1]).mean(axis=0) > 5.0).astype(np.int32) * self.count


def per_component(freq, time, values, inds):
    return values["spectrogram_SNR"] * 2.0


@pytest.mark.parametrize("trace_shape, values_shape, aggr", CASES[:4])
def test_new_map_from_clusters(trace_shape, values_shape, aggr):
    CID, values, mask, freq, time = make_case(7, trace_shape, values_shape, aggr)
    values = {"spectrogram_SNR": values["spectrogram_SNR"]}
    args = (values, CID, freq, time)
    new = NewMapFromClusters(*args, map_funcs=[Counter(), per_component], out_dtypes=[np.int32, np.float32],
                             out_is_aggr=[True, False], aggr_clustering_axis=aggr)
    old = legacy_new_map(*args, map_funcs=[Counter(), per_component], out_dtypes=[np.int32, np.float32],
                         out_is_aggr=[True, False], aggr=aggr)
    for a, b in zip(new, old):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert np.array_equal(a, b)


# ----------------------------------------------------------------------------- registry and query filter
def test_kernel_names_give_the_same_catalog_as_instances():
    import cats
    sample = cats.import_sample_data()
    x, dt = sample["data"][..., :20000], float(sample["dt"])
    by_instance = cats.CATSDetector(dt_sec=dt, cluster_attribute_kernels=attr.default_attribute_kernels()[1:],
                                    cluster_catalogs_funcs=[event_id_recorder]).detect(x, verbose=False)
    by_name = cats.CATSDetector(dt_sec=dt, cluster_attribute_kernels=["bounding_box", "energy_statistics",
                                                                      "marginal_statistics", "central_moments",
                                                                      "peak_summary", "arrival_estimates"],
                                cluster_catalogs_funcs=[event_id_recorder]).detect(x, verbose=False)
    pd.testing.assert_frame_equal(by_instance.cluster_catalogs, by_name.cluster_catalogs)
    energy = attr.kernel_from_name("energy_statistics:spectrogram")
    assert energy.distribution == "spectrogram" and energy.columns[0] == "Energy_sum"
    with pytest.raises(KeyError, match="unknown attribute kernel"):
        attr.kernel_from_name("no_such_kernel")


def test_described_columns_are_the_catalog_columns():
    import cats
    sample = cats.import_sample_data()
    x, dt = sample["data"][..., :20000], float(sample["dt"])
    catalog = cats.CATSDetector(dt_sec=dt).detect(x, verbose=False).cluster_catalogs
    described = attr.describe_attributes()
    described = described[described["kernel"].isin(attr.DEFAULT_KERNEL_NAMES)]  # the opt-in kernels add columns
    static = set(described.loc[~described["column"].str.contains("{i}"), "column"])
    templates = [c for c in described["column"] if "{i}" in c]
    produced = set(catalog.columns) - {"Cluster_ID", "Interval_ID", "Interval_start_sec", "Interval_end_sec"}
    assert static <= produced
    rest = produced - static
    assert all(any(c == t.replace("{i}", str(i)) for t in templates for i in range(8)) for c in rest), rest
    assert {"kernel", "column", "meaning", "unit", "kind", "distribution"} == set(described.columns)
    assert described["meaning"].str.len().min() > 10


def test_query_string_filter_equals_the_callable():
    import cats
    sample = cats.import_sample_data()
    x, dt = sample["data"][..., :20000], float(sample["dt"])
    unfiltered = cats.CATSDetector(dt_sec=dt).detect(x, verbose=False).cluster_catalogs
    snr, freq = float(unfiltered["SNR_mean"].median()), float(unfiltered["Frequency_peak_Hz"].median())
    condition = f"SNR_mean > {snr} or Frequency_peak_Hz < {freq}"
    expected = unfiltered[(unfiltered["SNR_mean"] > snr) | (unfiltered["Frequency_peak_Hz"] < freq)]
    assert 0 < len(expected) < len(unfiltered)
    by_string = cats.CATSDetector(dt_sec=dt, cluster_catalogs_filter=condition).detect(x, verbose=False)
    by_callable = cats.CATSDetector(dt_sec=dt, cluster_catalogs_filter=lambda c: (c["SNR_mean"] > snr) |
                                    (c["Frequency_peak_Hz"] < freq)).detect(x, verbose=False)
    pd.testing.assert_frame_equal(by_string.cluster_catalogs, by_callable.cluster_catalogs)
    pd.testing.assert_frame_equal(by_string.cluster_catalogs.reset_index(drop=True), expected.reset_index(drop=True))


def test_time_columns_and_units_come_from_the_kernels():
    """The concatenation of chunk catalogs shifted four literal column names, and the unit
    suffix followed the substring `time` or `frequency`, so entropies, flatnesses, skewnesses, kurtoses and the
    bandwidth in octaves carried `_sec` or `_Hz`. Both now come from the kernels' declarations."""
    CID, values, mask, freq, time = make_case(1, (1, 4), (3, 4), 0)
    catalog = ClusterCatalogs(values, CID, freq, time, mask=mask, aggr_clustering_axis=0)
    columns = list(catalog.columns)
    for wrong in ("Time_SNR_entropy_sec", "Frequency_SNR_kurtosis_Hz", "Frequency_bandwidth_octaves_Hz"):
        assert wrong not in columns
    assert {"Time_SNR_entropy", "Frequency_SNR_flatness", "Time_SNR_skewness", "Frequency_SNR_kurtosis",
            "Frequency_bandwidth_octaves", "Time_SNR_std_sec", "Frequency_SNR_centroid_Hz"} <= set(columns)
    units = attr.column_units(columns)
    assert units["Time_SNR_entropy"] == "nats" and units["Time_start_sec"] == "sec" and units["Frequency_peak_Hz"] == "Hz"
    times = attr.absolute_time_columns(columns)
    components = {c for c in columns if c.startswith(("Onset_", "Arrival_"))}
    assert len(components) == 6 and components <= set(times)
    assert set(times) - components == {"Time_start_sec", "Time_end_sec", "Time_SNR_peak_sec", "Time_SNR_centroid_sec",
                                       "Time_peak_sec"}
    # a legacy function's columns follow their names; the projection's bounds are times
    legacy = ["Time_custom_sec", "Time_duration_sec", "Time_SNR_std_sec", "My_arrival_sec", "Interval_start_sec", "Other"]
    assert attr.absolute_time_columns(legacy) == ["Time_custom_sec", "My_arrival_sec", "Interval_start_sec"]
    described = attr.describe_attributes()
    assert not described[described["unit"].isin(["nats", "fraction", "dimensionless", "octaves"])]["column"].str.endswith(("_sec", "_Hz")).any()
    assert set(described[described["kind"] == "time"]["column"]) >= {"Time_start_sec", "Time_SNR_peak_sec", "Time_peak_sec"}


def test_columns_of_per_cluster_functions_keep_their_units():
    """The columns of `calculate_moments` and of a user's function get the unit of their name, as in CATS 0.3:
    `Time_std` was taken for the `{name}_std` of a distribution `Time` and lost it. The spreads and shapes are not
    times of the record, so the concatenation of chunk catalogs does not shift them."""
    from functools import partial
    from cats.stages.clustering import calculate_moments, concatenate_cluster_catalogs
    CID, values, mask, freq, time = make_case(1, (1, 4), (3, 4), 0)
    custom = lambda f, t, values, inds: {"Frequency_mean": f.mean(), "Time_mean": t.mean(), "My_mean": 1.0}
    funcs = [event_id_recorder, bbox_peaks, partial(calculate_moments, order=4, interpretable_only=True), custom]
    catalog = ClusterCatalogs(values, CID, freq, time, feature_funcs=funcs, mask=mask, aggr_clustering_axis=0)
    moments = {f"{name}_{unit}" for name, unit in (("Time", "sec"), ("Frequency", "Hz")) for name in
               (f"{name}_std", f"{name}_skew", f"{name}_kurtosis", f"{name}_centroid", f"{name}_mean")}
    assert moments | {"Time_Frequency_covar", "My_mean"} <= set(catalog.columns)
    times = attr.absolute_time_columns(catalog.columns)
    assert {"Time_centroid_sec", "Time_mean_sec", "Time_start_sec"} <= set(times)
    fixed = ["Time_std_sec", "Time_skew_sec", "Time_kurtosis_sec", "Time_duration_sec", "Time_SNR_std_sec"]
    assert not set(fixed) & set(times)
    joined = concatenate_cluster_catalogs(catalog.iloc[:0].copy(), catalog.copy(), ["Cluster_ID"], 100.0)
    pd.testing.assert_frame_equal(joined[fixed], catalog.sort_index()[fixed])
    np.testing.assert_allclose(joined["Time_centroid_sec"], catalog.sort_index()["Time_centroid_sec"] + 100.0, rtol=1e-6)


def test_octave_size_joins_the_row_size_and_octave_distance_replaces_it():
    """A cluster must span both the octave and the row
    width; the neighbourhood in rows follows the octave distance alone when it is positive."""
    from cats.stages.clustering import Clustering
    mask = np.zeros((1, 32, 20), dtype=bool)
    mask[0, 8:11, 5:12] = True  # three rows wide, seven frames long
    kept = Clustering(mask, q=(1, 1), s=(1, 1), freq_octaves=(0.01, -1.0))
    dropped = Clustering(mask, q=(1, 1), s=(4, 1), freq_octaves=(0.01, -1.0))  # the row width still applies
    assert kept.max() == 1 and dropped.max() == 0
    two_rows = np.zeros((1, 32, 20), dtype=bool)
    two_rows[0, 8, 5:12] = two_rows[0, 11, 5:12] = True  # rows 8 and 11, three apart: beyond q_f = 1
    apart = Clustering(two_rows, q=(1, 1), s=(1, 1), freq_octaves=(-1.0, -1.0))
    joined = Clustering(two_rows, q=(1, 1), s=(1, 1), freq_octaves=(-1.0, 1.0))  # an octave around row 8 reaches 16
    assert apart.max() == 2 and joined.max() == 1


def test_minimum_bandwidth_of_the_detector():
    """The default minimum bandwidth is 3 Hz, and a size in octaves joins it: a cluster reaches both. With 15 Hz the
    default detector lost most of the events of the sample data."""
    import cats
    sample = cats.import_sample_data()
    x, dt = sample["data"][::2], float(sample["dt"])
    x = x + np.random.default_rng(0).standard_normal(x.shape) * 0.05

    def detect(**sizes):
        """The catalog, the least number of bins and of octaves of its clusters, and the bin width in Hz."""
        detector = cats.CATSDetector(dt_sec=dt, aggr_clustering_axis=0, **sizes)
        catalog, df = detector.detect(x, verbose=False).cluster_catalogs, detector.resolved.stft_df
        bins = np.round(catalog["Frequency_bandwidth_Hz"] / df) + 1  # from the first bin to the last
        return catalog, bins.min(), catalog["Frequency_bandwidth_octaves"].min(), df

    assert cats.CATSDetector(dt_sec=dt).cluster_size_f_Hz == 3.0
    catalog, bins, _, df = detect()
    assert bins == round(3.0 / df) and len(catalog) > 2 * len(detect(cluster_size_f_Hz=15.0)[0])
    pd.testing.assert_frame_equal(catalog, detect(cluster_size_f_Hz=3.0)[0])
    octaves_alone = detect(cluster_size_f_Hz=0.0, cluster_size_f_octaves=1.0)
    both = detect(cluster_size_f_Hz=10.0, cluster_size_f_octaves=1.0)
    assert octaves_alone[1] < round(10.0 / df) <= both[1]
    assert min(octaves_alone[2], both[2]) > 1.0 - 1e-6 and len(both[0]) < len(octaves_alone[0]) < len(catalog)


def test_index_cluster_catalog_accepts_an_empty_trace_index():
    """The empty trace index `()` of a one-dimensional record selects the whole catalog."""
    import pandas as pd
    from cats.stages.clustering import index_cluster_catalog
    catalog = pd.DataFrame({"Cluster_ID": [1, 2], "Time_peak_sec": [1.0, 2.0]},
                           index=pd.Index([0, 0], name="Trace_dim_0"))
    assert len(index_cluster_catalog(catalog, ())) == 2 and len(index_cluster_catalog(catalog, (0,))) == 2
    assert len(index_cluster_catalog(catalog, (3,))) == 0


def test_query_filter_grammar():
    """The filter string is checked against a grammar before `DataFrame.eval`, at model
    construction (the grammar) and at filter time (the catalog's columns), so a model file carries nothing but
    comparisons of columns; every valid string gives the rows it gave before."""
    import cats
    from cats.stages.clustering import check_catalog_query, catalog_query_mask
    sample = cats.import_sample_data()
    x, dt = sample["data"][..., :20000], float(sample["dt"])
    catalog = cats.CATSDetector(dt_sec=dt).detect(x, verbose=False).cluster_catalogs
    condition = "abs(Time_end_sec - Time_start_sec) < 2 and (log10(SNR_mean) > 0.5 or ~(Nonzero_Bins > 3))"
    expected = (((catalog["Time_end_sec"] - catalog["Time_start_sec"]).abs() < 2)
                & ((np.log10(catalog["SNR_mean"]) > 0.5) | ~(catalog["Nonzero_Bins"] > 3)))
    np.testing.assert_array_equal(catalog_query_mask(catalog, condition), expected.to_numpy())
    check_catalog_query("SNR_mean > 4 and Trace_dim_0 == 0")  # no columns: the grammar only
    assert catalog_query_mask(catalog, "Trace_dim_0 == 0").sum() > 0  # the index names are columns too
    for bad, construct in [("__import__('os').system('x')", "__import__"), ("SNR_mean.real > 0", "Attribute"),
                           ("SNR_mean[0] > 0", "Subscript"), ("open('f')", "open"), ("SNR_mean > 4 and", "column"),
                           ("(lambda: 1)() > 0", "not allowed"), ("[c for c in SNR_mean]", "ListComp"),
                           ("abs(SNR_mean, key=1) > 0", "abs"), ("SNR_mean > None", "Constant")]:
        with pytest.raises(ValueError, match=construct):
            check_catalog_query(bad)
    with pytest.raises(ValueError, match="not a catalog column"):
        catalog_query_mask(catalog, "Nothing > 1")
    with pytest.raises(ValueError, match="open"):
        cats.CATSDetector(dt_sec=dt, cluster_catalogs_filter="open('x')")
