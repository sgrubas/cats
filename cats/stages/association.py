"""
    Functions for association detected events from different stations / channels.
"""

from typing import Union
from pydantic import BaseModel
from functools import partial
from cats.common.progress import tqdm

import numpy as np
import numba as nb


@nb.njit(["f8(f8[:], f8[:], f8[:], i8)",
          "f8(f4[:], f4[:], f8[:], i8)",
          "f8(f8[:], f4[:], f8[:], i8)",
          "f8(f4[:], f8[:], f8[:], i8)"
          ], cache=True)
def thresholded_distance(v1, v2, threshold, order):
    """Distance of order `order` between two vectors; infinite when a component differs by more than its threshold."""
    diff = np.abs(v1 - v2)
    if len(threshold) > 1:
        close = np.all(diff <= threshold)
    else:
        close = False

    diff = (diff ** order).sum() ** (1 / order)

    if len(threshold) == 1:
        close = (diff <= threshold[0])

    diff = diff if close else np.inf
    return diff


@nb.njit(["f8[:](f8[:], f8[:, :], f8[:], i8)",
          "f8[:](f4[:], f4[:, :], f8[:], i8)",
          "f8[:](f8[:], f4[:, :], f8[:], i8)",
          "f8[:](f4[:], f8[:, :], f8[:], i8)"], cache=True)
def distance_on_vector(val, vector, threshold, order):
    """`thresholded_distance` of `val` to every row of `vector`, in parallel."""
    n = len(vector)
    dists = np.empty(n)
    for i in nb.prange(n):
        dists[i] = thresholded_distance(val, vector[i], threshold, order)
    return dists


@nb.njit(["f8[:, :](f8[:, :], f8[:, :], f8[:], i8)",
          "f8[:, :](f4[:, :], f4[:, :], f8[:], i8)",
          "f8[:, :](f8[:, :], f4[:, :], f8[:], i8)",
          "f8[:, :](f4[:, :], f8[:, :], f8[:], i8)"], parallel=True, cache=True)
def distance_matrix(vec1, vec2, threshold, order):
    """Pairwise thresholded distances between the rows of `vec1` and `vec2`."""
    n1, n2 = len(vec1), len(vec2)
    D = np.empty((n1, n2))
    for i in nb.prange(n1):
        D[i] = distance_on_vector(vec1[i], vec2, threshold, order)
    return D


@nb.njit("i8[:](f8[:])", cache=True)
def sorted_indices_1D_vector(vector):
    """Indices of the finite values of `vector` in ascending order of value."""
    finite_inds = np.isfinite(vector)
    inds = np.ravel(np.argwhere(finite_inds))
    argsort = np.argsort(vector[inds])
    return inds[argsort]


@nb.njit("UniTuple(i8[:], 2)(f8[:, :])", cache=True)
def search_pairs(D):
    """Greedy pairing along the rows of the distance matrix `D`: every row takes its nearest unpaired column."""
    n1, n2 = D.shape
    paired_1, paired_2 = [], []
    for i in range(n1):
        di = D[i]
        j_inds = sorted_indices_1D_vector(di)
        for j_by_i in j_inds:
            if j_by_i not in paired_2:
                dj = D[:, j_by_i]
                i_by_j = sorted_indices_1D_vector(dj)[0]
                if i_by_j == i:
                    paired_1.append(i_by_j)
                    paired_2.append(j_by_i)
                    break
    paired_1 = np.array(paired_1, dtype=np.int64)
    paired_2 = np.array(paired_2, dtype=np.int64)
    return paired_1, paired_2


def NonlinearPairAssignment(vec1, vec2, threshold, order):
    """Pairs of rows of `vec1` and `vec2` that are each other's nearest under the thresholded distance (agreed by both
    directions)."""
    D = distance_matrix(vec1, vec2, threshold, order)
    paired_1_by_1, paired_2_by_1 = search_pairs(D)
    paired_2_by_2, paired_1_by_2 = search_pairs(D.T)
    del D
    pairs_1 = set((i, j) for i, j in zip(paired_1_by_1, paired_2_by_1))
    pairs_2 = set((i, j) for i, j in zip(paired_1_by_2, paired_2_by_2))
    pairs = list(pairs_1 | pairs_2)
    return pairs




def MinWeightBipartiteMatching(sequence1, sequence2, max_dist, order):
    """Pairs between two sequences of feature vectors within `max_dist` (a number, or a threshold per component) under
    the distance of order `order`; -1 marks an unmatched row."""
    max_dist = max_dist if (max_dist is not None) else np.inf
    dim = sequence1.shape[-1]
    if isinstance(max_dist, (tuple, list, np.ndarray)):
        max_dist = max_dist + type(max_dist)([np.inf] * (dim - len(max_dist)))
    elif isinstance(max_dist, (int, float)):
        max_dist = [max_dist]
    else:
        raise ValueError(f"max_dist must be a number or a sequence of numbers, got {max_dist!r}")
    max_dist = np.array(max_dist)
    pairs = NonlinearPairAssignment(sequence1, sequence2, threshold=max_dist, order=order)

    paired_1 = np.empty(len(pairs), dtype=np.int64)
    paired_2 = np.empty(len(pairs), dtype=np.int64)
    for k, (i, j) in enumerate(pairs):
        paired_1[k], paired_2[k] = i, j

    unpaired_1 = list(set(range(len(sequence1))) - set(paired_1))
    unpaired_2 = list(set(range(len(sequence2))) - set(paired_2))

    matched = (np.concatenate((paired_1, unpaired_1, np.full(len(unpaired_2), -1))),
               np.concatenate((paired_2, np.full(len(unpaired_1), -1), unpaired_2)))
    return matched


# TODO:
#  ? aggregation with weighted average closer to last trace


def _last_not_nan(sequences):
    reverted_seqs = sequences[::-1]
    aggregated = reverted_seqs[0]
    for seqi in reverted_seqs[1:]:
        aggregated = np.where(np.isnan(aggregated), seqi, aggregated)
    return aggregated


AGGREGATORS = {"min": partial(np.nanmin, axis=0),
               "mean": partial(np.nanmean, axis=0),
               "max": partial(np.nanmax, axis=0),
               "median": partial(np.nanmedian, axis=0),
               "last": lambda x: x[-1],
               "last_not_nan": _last_not_nan}


class Aggregator(BaseModel):
    """Aggregates matched sequences: a numpy function by name, or the sequence at the given position."""
    method: Union[int, str]

    def __call__(self, sequences):
        stacked = np.stack(sequences, axis=0)
        if isinstance(self.method, str):
            return AGGREGATORS[self.method](stacked)
        else:
            return stacked[self.method]


def fill_with_nan(reference, inds):
    """`reference[inds]` with a NaN row for every negative index (unmatched)."""
    ndims = reference.ndim
    dim = reference.shape[-1] if ndims > 1 else 1
    filling = np.array([np.nan] * dim) if ndims > 1 else np.nan
    shape = (-1, dim)[:ndims]

    def func(i):
        return reference[i] if i >= 0 else filling

    return np.array([func(i) for i in inds.astype(int)]).reshape(*shape)


def dim_expand_2d(arr):
    """A one-dimensional sequence as a column."""
    return np.expand_dims(arr, -1) if arr.ndim == 1 else arr


def atleast_2d(*sequences):
    """The sequences as arrays with a feature axis."""
    arrays = map(np.array, sequences)
    return tuple(map(dim_expand_2d, arrays))


def sort_sequences(*sequences, aggregator=np.nanmin, sort_key=0):
    """The stacked sequences sorted by the aggregate of their `sort_key` feature."""
    stacked = np.stack(sequences, axis=0)
    sort_inds = np.argsort(aggregator(stacked[..., sort_key], axis=0))
    return stacked[:, sort_inds]


def MatchSequences(*sequences, max_dist, aggregate='mean', metric_order=1, verbose=True):
    """Associates several sequences of feature vectors (the picks of several stations, say) into rows: successive
    bipartite matchings within `max_dist`, aggregated by `aggregate`."""
    sequences = atleast_2d(*sequences)
    match_func = partial(MinWeightBipartiteMatching, max_dist=max_dist, order=metric_order)

    with tqdm(desc="Association", total=len(sequences) - 1, disable=not verbose) as pbar:
        seq_12 = sequences[:2]
        inds_12 = match_func(*seq_12)
        matched = list(map(fill_with_nan, seq_12, inds_12))
        pbar.update()
        for seq_i in sequences[2:]:
            seq_prev = Aggregator(method=aggregate)(matched)
            inds_prev, inds_next = match_func(seq_prev, seq_i)
            matched = list(map(partial(fill_with_nan, inds=inds_prev), matched))
            matched.append(fill_with_nan(seq_i, inds_next))
            pbar.update()

    return sort_sequences(*matched).squeeze()


@nb.njit(["f8[:, :](f8[:], i8[:, :], f8, f8)",
          "f4[:, :](f4[:], i8[:, :], f8, f8)",
          "f8[:, :](f8[:], i4[:, :], f8, f8)",
          "f4[:, :](f4[:], i4[:, :], f8, f8)"],
         parallel=True, cache=True)
def pick_detected_peaks(likelihood, intervals, dt, t0):
    """The time (from `t0`, step `dt`) and value of the likelihood's maximum inside every interval of sample indices.
    The time (from `t0`, step `dt`) and value of the likelihood's maximum inside every interval of sample indices."""
    features = np.zeros(intervals.shape, dtype=likelihood.dtype)
    for i in nb.prange(len(intervals)):
        i1, i2 = intervals[i]
        l12 = likelihood[i1: i2 + 1]
        i_max = np.argmax(l12)
        features[i, 0] = (i_max + i1) * dt + t0
        features[i, 1] = l12[i_max]

    return features


def PickDetectedPeaks(likelihood, intervals, dt, t0):
    """`pick_detected_peaks` per trace of the object arrays `likelihood` and `intervals`."""
    features = np.empty(likelihood.shape[:-1], dtype=object)
    for ind, _ in np.ndenumerate(features):
        features[ind] = pick_detected_peaks(likelihood[ind], intervals[ind], dt, t0)
    return features


