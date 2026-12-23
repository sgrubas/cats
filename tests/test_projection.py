"""Projection kernels (`cats.core.projection`) against the legacy implementations."""

import numpy as np
import pandas as pd
import pytest

from cats.core.projection import GetMaxRowsByLabels, MergeIntervals, ProjectCatalogs, filter_intervals


# ----------------------------------------------------------------------------- legacy references
def legacy_get_max_rows(array, labels, col_ind, col_num):
    index = np.unique(labels)
    out = np.zeros((len(index), col_num))
    col = array[:, col_ind]
    original = np.arange(len(col))
    for i, j in enumerate(index):
        cond = labels == j
        out[i] = array[original[cond][np.argmax(col[cond])]]
    return out


def legacy_merge_assignment(intervals, merged):
    centers = (intervals[:, 0] + intervals[:, 1]) * 0.5
    merge_inds = np.arange(len(intervals))
    for i in range(len(merged)):
        d1, d2 = merged[i]
        merge_inds[(d1 <= centers) & (centers <= d2)] = i
    return merge_inds


# ----------------------------------------------------------------------------- tests
@pytest.mark.parametrize("seed", range(5))
def test_get_max_rows_matches_legacy(seed):
    rng = np.random.default_rng(seed)
    n = 200
    labels = (rng.integers(0, 15, n) * 3 + 2).astype(np.int64)  # gaps between labels
    array = rng.random((n, 4))
    array[rng.random(n) < 0.2, 1] = array[0, 1]  # ties: the first maximum row wins
    got = GetMaxRowsByLabels(array, labels, 1, 4)
    assert np.array_equal(got, legacy_get_max_rows(array, labels, 1, 4))


def test_get_max_rows_nan_and_empty():
    array = np.array([[1.0, 2.0], [3.0, np.nan], [5.0, 1.0], [7.0, 4.0]])
    labels = np.array([0, 0, 1, 1], np.int64)
    got = GetMaxRowsByLabels(array, labels, 1, 2)
    assert np.array_equal(got, legacy_get_max_rows(array, labels, 1, 2), equal_nan=True)
    assert GetMaxRowsByLabels(np.zeros((0, 2)), np.zeros(0, np.int64), 1, 2).shape == (0, 2)


@pytest.mark.parametrize("seed", range(5))
def test_merge_intervals_assignment_matches_legacy(seed):
    rng = np.random.default_rng(seed)
    n, dt = 60, 0.01
    starts = rng.uniform(0.0, 30.0, n)
    intervals = np.stack([starts, starts + rng.uniform(0.0, 1.0, n)], axis=1)
    merged, merge_inds = MergeIntervals(intervals, dt, 0.3, 0.05)
    assert np.all(np.diff(merged[:, 0]) > 0) and np.all(merged[1:, 0] > merged[:-1, 1])  # sorted, disjoint
    assert np.array_equal(merge_inds, legacy_merge_assignment(intervals, merged))
    merged32, inds32 = MergeIntervals(intervals.astype(np.float32), dt, 0.3, 0.05)
    assert np.array_equal(inds32, legacy_merge_assignment(intervals.astype(np.float32).astype(np.float64), merged32))


def test_merge_intervals_single_and_far_centre():
    one = np.array([[1.0, 2.0]])
    merged, inds = MergeIntervals(one, 0.01, 0.3, 0.0)
    assert np.array_equal(merged, one) and np.array_equal(inds, [0])
    # an interval whose merged version is dropped by the minimum duration keeps its own index
    intervals = np.array([[1.0, 1.001], [5.0, 6.0]])
    merged, inds = MergeIntervals(intervals, 0.01, 0.3, 0.5)
    assert len(merged) == 1 and np.array_equal(inds, legacy_merge_assignment(intervals, merged))


def test_merged_interval_bounds_on_the_frame_grid():
    """A cluster on the frames 10 to 20 spans half a frame more on each side, alone or next to other clusters; the
    start was half a frame early when a trace had more than one."""
    dt = 0.125
    box = lambda first, last: [(first - 0.5) * dt, (last + 0.5) * dt]
    alone, _ = MergeIntervals(np.array([box(10, 20)]), dt, 0.3, 0.0)
    pair, inds = MergeIntervals(np.array([box(10, 20), box(60, 60)]), dt, 0.3, 0.0)
    assert np.array_equal(pair, [box(10, 20), box(60, 60)]) and np.array_equal(alone[0], pair[0])
    assert np.array_equal(inds, [0, 1])
    # overlapping and adjacent clusters join, two empty frames (0.25 s) are merged by the separation of 0.3 s only
    joined, inds = MergeIntervals(np.array([box(10, 20), box(15, 30), box(31, 35), box(38, 40)]), dt, 0.3, 0.0)
    assert np.array_equal(joined, [box(10, 40)]) and np.array_equal(inds, [0, 0, 0, 0])
    split, inds = MergeIntervals(np.array([box(10, 20), box(15, 30), box(31, 35), box(38, 40)]), dt, 0.1, 0.0)
    assert np.array_equal(split, [box(10, 35), box(38, 40)]) and np.array_equal(inds, [0, 0, 0, 1])
    first, _ = MergeIntervals(np.array([box(0, 4), box(40, 50)]), dt, 0.3, 0.0)  # the first frame of the record
    assert np.array_equal(first, [box(0, 4), box(40, 50)])


def test_filter_intervals_single_interval_and_merge():
    single = np.array([[1.0, 2.0]])
    assert np.array_equal(filter_intervals(single, 0.5, 0.0), single)
    two = np.array([[1.0, 2.0], [2.2, 3.0], [5.0, 6.0]])
    assert np.array_equal(filter_intervals(two, 0.5, 0.0), [[1.0, 3.0], [5.0, 6.0]])
    assert np.array_equal(filter_intervals(two, 0.5, 1.5), [[1.0, 3.0]])


def make_catalog(rng, trace_shape, rows_per_trace):
    names = ["Station", "Component"][:len(trace_shape)]
    index, rows = [], []
    for ind in np.ndindex(*trace_shape):
        for _ in range(rows_per_trace[ind]):
            start = rng.uniform(0.0, 20.0)
            index.append(ind if len(ind) > 1 else ind[0])
            rows.append([start, start + rng.uniform(0.05, 0.8), start + 0.1, rng.random(), rng.uniform(1, 50)])
    columns = ["Time_start_sec", "Time_end_sec", "Time_peak_sec", "SNR_peak", "Frequency_peak_Hz"]
    frame = pd.DataFrame(rows, columns=columns)
    frame.index = pd.MultiIndex.from_tuples(index, names=names) if len(names) > 1 else pd.Index(index, name=names[0])
    return frame.sample(frac=1.0, random_state=0)  # shuffled rows


@pytest.mark.parametrize("trace_shape", [(3, 2), (4,)])
def test_project_catalogs_per_trace(trace_shape):
    rng = np.random.default_rng(3)
    rows_per_trace = {ind: int(rng.integers(0, 6)) for ind in np.ndindex(*trace_shape)}
    rows_per_trace[next(iter(rows_per_trace))] = 0  # a trace without clusters
    catalog = make_catalog(rng, trace_shape, rows_per_trace)
    dt, min_sep, min_dur = 0.01, 0.3, 0.0
    intervals, features = ProjectCatalogs(trace_shape, catalog, dt, min_sep, min_dur)
    assert intervals.shape == trace_shape and features.shape == trace_shape
    assert "Interval_ID" in catalog.columns and catalog["Interval_ID"].dtype.kind == "i"
    for ind in np.ndindex(*trace_shape):
        key = ind if len(ind) > 1 else ind[0]
        if rows_per_trace[ind] == 0:
            assert intervals[ind].shape == (0, 2) and features[ind].shape == (0, 3)
            continue
        rows = catalog.loc[[key]]
        merged, merge_inds = MergeIntervals(rows[["Time_start_sec", "Time_end_sec"]].to_numpy(copy=True), dt, min_sep, min_dur)
        assert np.array_equal(intervals[ind], merged)
        expected = GetMaxRowsByLabels(rows[["Time_peak_sec", "SNR_peak", "Frequency_peak_Hz"]].to_numpy(copy=True), merge_inds, 1, 3)
        assert np.array_equal(features[ind], expected)
        assert np.array_equal(rows["Interval_ID"].to_numpy(), merge_inds + 1)
