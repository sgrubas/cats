"""
    Functions for projecting detection from Time-Frequency onto Time.
"""

import numpy as np
import numba as nb


# ------------------  TIME PROJECTION AND FILTERING  ------------------ #


@nb.njit("i8[:, :](b1[:])", cache=True)
def _giveIntervals(detection):
    """
        Extracts time intervals of `True` values from boolean array.

        Arguments:
            detection : boolean np.ndarray (N,) : boolean array, assuming `True` is earthquake, `False` is noise

        Returns:
            intervals : np.ndarray (nt, 2) : time intervals, where `nt` is number of found intervals,
                                             e.g. if `nt = 2` then [[0, 1], [5, 8]]
    """
    N = len(detection)
    intervals = np.empty((N // 2 + 1, 2), dtype=np.int64)
    i1 = i2 = -1.0
    j = 0
    for i in range(N):
        d_i = detection[i]
        if d_i and (i < N - 1):  # True and not last
            if i1 < 0:
                i1 = i
            else:
                i2 = i
        elif d_i and (i == N - 1) and (i1 >= 0):  # True and last and ...
            intervals[j, 0] = i1
            intervals[j, 1] = i
            i1 = i2 = -1.0
            j += 1
        elif (not d_i) and (i1 >= 0):  # False and ...
            intervals[j, 0] = i1
            intervals[j, 1] = i1 if i2 < 0 else i2
            i1 = i2 = -1.0
            j += 1
    return intervals[:j]


@nb.njit(["f8[:, :](f8[:, :], f8, f8)",
          "f4[:, :](f4[:, :], f8, f8)",
          "i8[:, :](i8[:, :], i8, i8)",
          "i4[:, :](i4[:, :], i8, i8)"],
         cache=True)
def filter_intervals(intervals, min_separation, min_duration):
    """Merges intervals closer than `min_separation` and drops those shorter than `min_duration`."""
    if len(intervals) > 1:  # a single interval merges to itself
        # subsequent start - preceding end
        combine_inds = (intervals[1:, 0] - intervals[:-1, 1]) >= min_separation
        combine_inds = np.concatenate((np.array([True]),
                                       combine_inds,
                                       np.array([True])))  # include first start and last end

        combined_intervals = np.stack(
            (intervals[:, 0][combine_inds[:-1]],  # starts with separation `> min` from preceding
             intervals[:, 1][combine_inds[1:]]  # ends with separation `> min` from subsequent
             ), axis=-1)
    else:
        combined_intervals = intervals

    if (min_duration > 0) and (len(combined_intervals) > 0):
        # Below, `-1` is to include a single point
        duration_inds = (combined_intervals[:, 1] - combined_intervals[:, 0]) >= min_duration
        return combined_intervals[duration_inds]
    else:
        return combined_intervals


@nb.njit(["(i8[:, :], b1[:])",
          "(i4[:, :], b1[:])"], cache=True, parallel=True)
def project_intervals(intervals, output_array):
    for i in nb.prange(len(intervals)):
        t1, t2 = intervals[i]
        output_array[t1: t2 + 1] = True


def FilterDetection(detection, min_separation, min_duration):
    filtered_intervals = np.empty(detection.shape[:-1], dtype=object)
    filtered_detection = np.full_like(detection, False, dtype=bool)
    for ind in np.ndindex(filtered_intervals.shape):
        interval_ind = _giveIntervals(detection[ind])  # get intervals first
        filtered_intervals[ind] = filter_intervals(interval_ind, min_separation, min_duration)  # filter intervals
        project_intervals(filtered_intervals[ind], filtered_detection[ind])  # project filtered intervals

    return filtered_detection, filtered_intervals




@nb.njit(["Tuple((f8[:, :], i8[:]))(f8[:, :], f8, f8, f8)",
          "Tuple((f8[:, :], i8[:]))(f4[:, :], f8, f8, f8)"], cache=True)
def MergeIntervals(intervals, dt_sec, min_separation_sec, min_duration_sec):
    """
        Merges intervals based on the given minimum separation and duration.
        The intervals run from half a frame before their first frame to half a frame after the last one
        (`attributes.BoundingBox`), and so do the merged ones.
    """
    if len(intervals) > 1:  # no point to merge less than 2 intervals
        # centers = np.mean(intervals, axis=1)
        centers = (intervals[:, 0] + intervals[:, 1]) * 0.5  # mean of start and end

        # 1. Project intervals onto a discrete sequence
        # (easier to implement, because it does not depend on sorting)
        N = round(intervals.max() / dt_sec) + 2  # don't need to know full length, max is enough
        intervals_inds = np.empty(intervals.shape, dtype=np.int64)
        for i in range(len(intervals)):
            first = round(intervals[i, 0] / dt_sec + 0.5)  # first frame
            last = round(intervals[i, 1] / dt_sec - 0.5)  # last frame
            intervals_inds[i, 0], intervals_inds[i, 1] = first, max(first, last)  # at least one frame

        binary_projection = np.full(N, False, dtype=np.bool_)
        project_intervals(intervals_inds, binary_projection)

        # 2. Extract new projected intervals, and merge those within min_separation_sec
        merged_intervals = _giveIntervals(binary_projection) * dt_sec
        merged_intervals[:, 0] -= dt_sec * 0.5  # append to allow single pixel intervals
        merged_intervals[:, 1] += dt_sec * 0.5  # append to allow single pixel intervals
        merged_intervals = filter_intervals(merged_intervals, min_separation_sec, min_duration_sec)

        # 3. Assign each original interval (by its centre) to the merged interval containing it.
        # Merged intervals are sorted and disjoint, so the last start <= centre is the only candidate.
        merge_inds = np.arange(len(intervals))
        starts = np.ascontiguousarray(merged_intervals[:, 0])
        for i in range(len(intervals)):
            k = np.searchsorted(starts, centers[i], side='right') - 1
            if (k >= 0) and (centers[i] <= merged_intervals[k, 1]):
                merge_inds[i] = k  # index allows assigning interval ID to each feature row
    else:
        merged_intervals = intervals.astype(np.float64)
        merge_inds = np.arange(len(intervals))

    return merged_intervals, merge_inds


@nb.njit(["f8[:, :](f8[:, :], i8[:], i8, i8)"], cache=True)
def GetMaxRowsByLabels(array, labels, col_ind, col_num):
    """
        Get rows from `array` with maximum values in `col_ind` for each label in `labels`.

        Arguments:
            array : np.ndarray (N, M) : 2D array, where N is number of rows, M is number of columns
            labels : np.ndarray (N,) : 1D array with labels for each row
            col_ind : int : index of column to find maximum in
            col_num : int : number of columns in output array

        Returns:
            new_array : np.ndarray (L, M) : 2D array with L rows, where L is number of unique labels,
                                            and M is number of columns
    """
    n = len(labels)
    if n == 0:
        return np.zeros((0, col_num))
    # one pass: the first maximum row of every label (np.argmax semantics: a NaN wins), O(N)
    label_min = labels.min()
    best = np.full(labels.max() - label_min + 1, -1, dtype=np.int64)
    for i in range(n):
        j = labels[i] - label_min
        b = best[j]
        if b < 0:
            best[j] = i
        else:
            v, v_best = array[i, col_ind], array[b, col_ind]
            if (v > v_best) or (np.isnan(v) and not np.isnan(v_best)):
                best[j] = i

    count = 0
    for j in range(len(best)):
        if best[j] >= 0:
            count += 1
    new_array = np.zeros((count, col_num))
    k = 0
    for j in range(len(best)):  # ascending label order, as np.unique gives
        if best[j] >= 0:
            new_array[k] = array[best[j]]
            k += 1

    return new_array


def ProjectCatalogs(trace_shape, cluster_catalogs, dt_sec, min_separation_sec, min_duration_sec, features_cols=None):
    """
        Projects intervals in cluster catalogs onto time domain, merging the overlapping intervals.

        Arguments:
            trace_shape : tuple : shape of the traces, e.g. (N_channels, N_traces)
            cluster_catalogs : pd.DataFrame : DataFrame with cluster catalog data
            dt_sec : float : time step in seconds
            min_separation_sec : float : minimum separation between intervals in seconds
            min_duration_sec : float : minimum duration of intervals in seconds
            features_cols : list : the catalog columns picked per interval at the cluster of the largest second
                                   column; default ["Time_peak_sec", "SNR_peak", "Frequency_peak_Hz"], the time
                                   first and the ranking value second

        Returns:
            detected_intervals : np.ndarray : array of detected intervals for each trace
            picked_features : np.ndarray : array of picked features for each trace
        The catalog is sorted by its index in place and gets the columns `Interval_ID`, `Interval_start_sec`
        and `Interval_end_sec` (`attributes.PROJECTION_TIME_COLUMNS`).
    """
    from cats.stages.attributes import PROJECTION_TIME_COLUMNS
    cluster_catalogs.sort_index(inplace=True)  # for faster and easier indexing over trace indexes
    unique_inds, iter_inds = np.unique(cluster_catalogs.index, return_index=True)
    N_all = cluster_catalogs.shape[0]
    N_inds = len(iter_inds)

    interval_cols = ["Time_start_sec", "Time_end_sec"]
    detection_cols = ["Interval_ID", *PROJECTION_TIME_COLUMNS]  # Interval_ID is FIRST
    if features_cols is None:
        features_cols = ["Time_peak_sec", "SNR_peak", "Frequency_peak_Hz"]  # the time first, the ranking value second

    detections = np.zeros((N_all, len(detection_cols)), dtype=float)
    detected_intervals = np.empty(trace_shape, dtype=object)
    picked_features = np.empty(trace_shape, dtype=object)

    if N_all > 0:
        # writable copies: pandas >= 3 hands out read-only views, which the numba kernels reject
        intervals = cluster_catalogs[interval_cols].to_numpy(copy=True)
        features = cluster_catalogs[features_cols].to_numpy(copy=True)

        for j, i1 in enumerate(iter_inds):
            ind = unique_inds[j]

            i2 = iter_inds[j + 1] if (j + 1 < N_inds) else N_all
            arr_slice = slice(i1, i2)

            intervals_j = intervals[arr_slice]
            features_j = features[arr_slice]
            if min_separation_sec > 0.0:
                projected_intervals, merge_inds = MergeIntervals(intervals_j, dt_sec,
                                                                 min_separation_sec, min_duration_sec)
                interval_id = merge_inds[:, None] + 1  # to start from 1, not 0 (Interval_IDs)
                detections[arr_slice] = np.concatenate((interval_id, projected_intervals[merge_inds]), axis=1)

                detected_intervals[ind] = projected_intervals
                # the features of the cluster with the largest ranking value (column 1) of every merged interval
                picked_features[ind] = GetMaxRowsByLabels(features_j, merge_inds, 1, len(features_cols))
            else:
                # if no merging, then just copy intervals and features
                detected_intervals[ind] = intervals_j
                picked_features[ind] = features_j

    # updated catalog columns, add interval IDs
    cluster_catalogs[detection_cols] = detections
    # Interval_ID is FIRST
    cluster_catalogs[detection_cols[0]] = cluster_catalogs[detection_cols[0]].astype(int)

    # populate traces with no detected intervals with zero-length arrays
    for ind, arr in np.ndenumerate(detected_intervals):
        if arr is None:
            detected_intervals[ind] = np.zeros((0, 2), dtype=float)
            picked_features[ind] = np.zeros((0, len(features_cols)), dtype=float)

    return detected_intervals, picked_features


def generate_time_segments(intervals, time_len, dt_sec, segment_separation_sec, segment_extend_time_sec=None):
    # 1. Projecting onto time (binary sequence)
    binary_projection = np.full(time_len + 2, False, dtype=np.bool_)
    for intv in intervals:
        if intv.dtype.name == 'object':
            for ind in np.ndindex(intv.shape):
                intv_i = np.rint(intv[ind] / dt_sec).astype(int)
                project_intervals(intv_i, binary_projection)
        else:
            intv_i = np.rint(intv / dt_sec).astype(int)
            project_intervals(intv_i, binary_projection)

    # 2. Extracting and merging intervals
    if (segment_extend_time_sec is not None) and \
            (segment_separation_sec < segment_extend_time_sec):
        segment_separation_sec = segment_extend_time_sec  # to avoid plotting same events many times
    time_segments = _giveIntervals(binary_projection)
    if len(time_segments) > 0:
        time_segments = time_segments * dt_sec
        time_segments[:, 1] += dt_sec  # append to allow single pixel intervals
        time_segments = filter_intervals(time_segments, segment_separation_sec, 0.0)
        if segment_extend_time_sec is None:
            segment_extend_time_sec = np.diff(time_segments, axis=-1).squeeze() * 0.5
        # print(segment_extend_time_sec.shape)

        time_segments[:, 0] -= segment_extend_time_sec
        time_segments[:, 1] += segment_extend_time_sec

    return time_segments
