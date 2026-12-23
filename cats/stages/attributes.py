"""Cluster grouping and batched attribute kernels for the cluster-catalog stage.

The catalog stage turns a cluster-ID map `CID (..., Nf, Nt)` and time-frequency distributions
(`spectrogram`, `spectrogram_SNR`, ...) into one table row per cluster. This module provides:

1. `ClusterGroups`: the pixels of every cluster of every map, grouped in CSR form by one parallel
   numba sweep over the maps (a counting pass and a fill pass), instead of a full-map search per
   cluster. Pixels inside a group are in row-major (frequency, time) order, the order `np.nonzero`
   gives, so per-cluster reductions accumulate in the same order as the legacy per-cluster code.
2. Attribute kernels, batched over clusters: each kernel is a small object with `columns` (the
   raw column names; `clustering.apply_units` adds the `_sec` / `_Hz` suffixes afterwards) and
   `__call__(groups, freq, time, values, masks) -> array (n_groups, len(columns))`, where `values`
   maps distribution names to `(n_maps, n_comp, Nf, Nt)` views (`n_comp` components of an
   aggregated clustering, 1 otherwise) and `masks` maps the same names to a boolean view of the
   trim mask or None. Kernels are independent, so any of them can be replaced, reordered or
   extended; `default_attribute_kernels()` reproduces the legacy `clustering.default_attributes`
   and `phaseseparation.event_id_recorder` column by column. A legacy per-cluster function
   `func(freq, time, values_dict, inds) -> dict` keeps working through `PerClusterFunction`.

Statistics follow `scipy.stats` (1.18) semantics in float64: `skew(bias=False)` applies the
Fisher correction only for N > 2, `kurtosis(fisher=True, bias=False)` only for N > 3, both are
NaN when the variance is at rounding level (`m2 <= (eps * mean)^2`, float64 eps here where scipy
uses the input dtype's eps); the geometric mean of a vector with a zero is 0; the Shannon entropy
treats `0 log 0` as 0. Central moments follow `clustering.central_moments`: normalised by the
zeroth moment, centred by the first ones, sequential sums in pixel order.
"""

import re
import warnings

import numba as nb
import numpy as np

__all__ = ["ATTRIBUTE_KERNELS", "kernel_from_name", "describe_attributes", "column_prefix", "column_units",
           "absolute_time_columns", "PROJECTION_TIME_COLUMNS",
           "ClusterGroups", "zero_cluster_ids", "AttributeKernel", "EventID", "BoundingBox", "EnergyStatistics",
           "MarginalStatistics", "CentralMoments", "PeakSummary", "ArrivalEstimates", "PerClusterFunction",
           "default_attribute_kernels", "resolve_attribute_kernels", "legacy_slices"]

# ------------------------------------------------------------------ grouping kernels


@nb.njit(["i8[:, :](i4[:, :, :], i8)", "i8[:, :](i8[:, :, :], i8)"], parallel=True, cache=True)
def _count_clusters(labels, K):
    """`counts[m, l - 1]` = number of pixels with label `l` in map `m` (labels `1..K`); parallel over maps."""
    n_maps, nf, nt = labels.shape
    counts = np.zeros((n_maps, K), dtype=np.int64)
    for m in nb.prange(n_maps):
        for i in range(nf):
            for j in range(nt):
                label = labels[m, i, j]
                if label > 0:
                    counts[m, label - 1] += 1
    return counts


@nb.njit(["void(i4[:, :, :], i8[:, :], i4[:], i4[:])", "void(i8[:, :, :], i8[:, :], i4[:], i4[:])"],
         parallel=True, cache=True)
def _fill_groups(labels, cursor, freq_inds, time_inds):
    """Writes the (frequency, time) indices of every (map, label) slot in row-major order.

    `cursor (n_maps, K)` holds the start offset of every slot and is advanced in place; each map
    owns its slots, so the maps run in parallel without races.
    """
    n_maps, nf, nt = labels.shape
    for m in nb.prange(n_maps):
        for i in range(nf):
            for j in range(nt):
                label = labels[m, i, j]
                if label > 0:
                    p = cursor[m, label - 1]
                    freq_inds[p] = i
                    time_inds[p] = j
                    cursor[m, label - 1] = p + 1


@nb.njit(["void(f8[:], f8[:, :], f4[:, :, :, :], b1[:, :, :, :], b1, i8[:], i8[:], i4[:], i4[:])",
          "void(f8[:], f8[:, :], f8[:, :, :, :], b1[:, :, :, :], b1, i8[:], i8[:], i4[:], i4[:])"],
         parallel=True, cache=True)
def _gather(energy, components, values, mask, use_mask, map_of_group, offsets, freq_inds, time_inds):
    """Per-pixel values of every group: `components[c, p] = v * mask`, `energy[p] = sqrt(sum_c v^2)`.

    The norm over components accumulates in the values' dtype (as `np.linalg.norm` on float32
    input does), so the peak pixel of a cluster is the same one the legacy code picked.
    """
    n_comp = values.shape[1]
    zero = np.zeros(1, values.dtype)[0]  # typed zero: the accumulation must stay in the values' dtype
    for g in nb.prange(len(map_of_group)):
        m = map_of_group[g]
        for p in range(offsets[g], offsets[g + 1]):
            i = freq_inds[p]
            j = time_inds[p]
            acc = zero
            for c in range(n_comp):
                v = values[m, c, i, j]
                if use_mask and not mask[m, c, i, j]:
                    v = zero
                components[c, p] = v
                acc += v * v
            energy[p] = np.sqrt(acc)


@nb.njit(["void(i4[:, :, :], b1[:, :])", "void(i8[:, :, :], b1[:, :])"], parallel=True, cache=True)
def _zero_cluster_ids(labels, remove):
    """Sets to 0 every pixel of map `m` whose label `l` has `remove[m, l]`; parallel over maps."""
    n_maps, nf, nt = labels.shape
    for m in nb.prange(n_maps):
        for i in range(nf):
            for j in range(nt):
                label = labels[m, i, j]
                if label > 0 and remove[m, label]:
                    labels[m, i, j] = 0


def _aggregated_axes(aggr_clustering_axis, ndim):
    """Tuple of trace axes removed by an aggregated clustering (empty when there is none)."""
    if aggr_clustering_axis is None:
        return ()
    axes = aggr_clustering_axis if isinstance(aggr_clustering_axis, (tuple, list)) else (aggr_clustering_axis,)
    axes = tuple(int(a) % ndim for a in axes) if ndim else ()
    if not (all(0 <= a < ndim for a in axes)):
        raise ValueError(f"aggr_clustering_axis {aggr_clustering_axis} out of range for {ndim} trace dims")
    return axes


class ClusterGroups:
    """Pixels of every cluster of every map in CSR form, built by one parallel sweep.

    Attributes:
        trace_shape: trace dimensions of `CID` (size 1 on the aggregated axes).
        aggr_axes: trace axes removed by the aggregated clustering (components).
        n_maps: number of cluster-ID maps, `prod(trace_shape)`.
        map_of_group: int64 (n_groups,) flattened map index of every group.
        cluster_id: (n_groups,) cluster ID of every group, ascending inside a map; empty IDs are skipped.
        offsets: int64 (n_groups + 1,) pixel range `[offsets[g], offsets[g + 1])` of every group.
        freq_inds, time_inds: int32 pixel indices in row-major order inside a group.
    """

    def __init__(self, CID, aggr_clustering_axis=None):
        CID = np.asarray(CID)
        if not (CID.ndim >= 2):
            raise ValueError("CID must be (..., Nf, Nt)")
        self.trace_shape = CID.shape[:-2]
        self.map_shape = CID.shape[-2:]
        self.aggr_axes = _aggregated_axes(aggr_clustering_axis, len(self.trace_shape))
        self.n_maps = int(np.prod(self.trace_shape, dtype=np.int64)) if self.trace_shape else 1
        labels = CID.reshape((self.n_maps,) + self.map_shape)
        self.labels = labels  # `(n_maps, Nf, Nt)` view: the pixels of every cluster, for neighbourhood kernels
        K = int(labels.max()) if labels.size else 0
        self._gathered = {}
        self.aggr_sizes = {}  # per named array: sizes of its aggregated axes (legacy slice shape)
        if K <= 0:
            self.map_of_group = np.zeros(0, np.int64)
            self.cluster_id = np.zeros(0, CID.dtype)
            self.offsets = np.zeros(1, np.int64)
            self.freq_inds = np.zeros(0, np.int32)
            self.time_inds = np.zeros(0, np.int32)
            return
        counts = _count_clusters(labels, K)
        slot_sizes = counts.ravel()
        slot_offsets = np.zeros(slot_sizes.size + 1, np.int64)
        np.cumsum(slot_sizes, out=slot_offsets[1:])
        nonempty = np.flatnonzero(slot_sizes > 0)
        self.map_of_group = nonempty // K
        self.cluster_id = (nonempty % K + 1).astype(CID.dtype)
        # empty slots have zero length, so the start of a nonempty slot is the end of the previous one
        self.offsets = np.append(slot_offsets[nonempty], slot_offsets[-1])
        nnz = int(slot_offsets[-1])
        self.freq_inds = np.empty(nnz, np.int32)
        self.time_inds = np.empty(nnz, np.int32)
        cursor = slot_offsets[:-1].reshape(counts.shape).copy()
        _fill_groups(labels, cursor, self.freq_inds, self.time_inds)

    @property
    def n_groups(self):
        """Number of clusters over all maps."""
        return len(self.map_of_group)

    @property
    def sizes(self):
        """Number of pixels of every group."""
        return np.diff(self.offsets)

    @property
    def trace_index(self):
        """One int64 array per trace dimension with the trace index of every group (0 on aggregated axes)."""
        return np.unravel_index(self.map_of_group, self.trace_shape) if self.trace_shape else ()

    def view(self, array, name=None):
        """`(n_maps, n_comp, Nf, Nt)` view of a distribution or mask.

        Arrays with the CID trace shape (no aggregation, or the event-ID map) get `n_comp = 1`;
        arrays with the full trace shape carry the aggregated axes as components, in C order of
        those axes. A view for one map axis and one aggregated axis; a copy only for three or
        more trace dimensions with an interior aggregated axis. With `name`, the sizes of the
        array's aggregated axes are remembered in `aggr_sizes` for the legacy per-cluster path.
        """
        array = np.asarray(array)
        lead = array.shape[:-2]
        ndim = len(self.trace_shape)
        if name is not None:
            self.aggr_sizes[name] = tuple(lead[i] for i in self.aggr_axes)
        if lead == self.trace_shape:
            return array.reshape((self.n_maps, 1) + array.shape[-2:])
        if not (len(lead) == ndim and all(lead[i] == self.trace_shape[i] for i in range(ndim) if i not in self.aggr_axes)):
            raise ValueError(f"array shape {array.shape} does not match the cluster-ID trace shape {self.trace_shape}")
        order = [i for i in range(ndim) if i not in self.aggr_axes] + list(self.aggr_axes) + [ndim, ndim + 1]
        n_comp = int(np.prod([lead[i] for i in self.aggr_axes], dtype=np.int64)) if self.aggr_axes else 1
        return np.transpose(array, order).reshape((self.n_maps, n_comp) + array.shape[-2:])

    def gather(self, name, values4, mask4=None):
        """Per-pixel `energy (nnz,)` (norm over components, masked) and `components (n_comp, nnz)`
        of distribution `name` in group order; memoised by name."""
        if name not in self._gathered:
            values4 = np.asarray(values4)
            if not np.issubdtype(values4.dtype, np.floating):
                values4 = values4.astype(np.float64)
            nnz = len(self.freq_inds)
            energy = np.empty(nnz, np.float64)
            components = np.empty((values4.shape[1], nnz), np.float64)
            use_mask = mask4 is not None
            mask4 = np.asarray(mask4, dtype=np.bool_) if use_mask else np.ones((1, 1, 1, 1), np.bool_)
            _gather(energy, components, values4, mask4, use_mask, self.map_of_group, self.offsets,
                    self.freq_inds, self.time_inds)
            self._gathered[name] = (energy, components)
        return self._gathered[name]

    def pixels(self, g):
        """`(freq_inds, time_inds)` of group `g` as int64 arrays, the legacy `np.nonzero` form."""
        a, b = self.offsets[g], self.offsets[g + 1]
        return self.freq_inds[a:b].astype(np.int64), self.time_inds[a:b].astype(np.int64)


def zero_cluster_ids(cluster_ID, map_index, cluster_ids):
    """Removes clusters in place: sets to 0 the pixels of `cluster_ids[k]` in the map `map_index[k]`.

    `map_index` are flattened trace indices of `cluster_ID`; IDs outside `1..max` are ignored.
    """
    labels = cluster_ID.reshape((-1,) + cluster_ID.shape[-2:])
    assert np.shares_memory(labels, cluster_ID), "cluster_ID must be C-contiguous for the in-place update"
    K = int(labels.max()) if labels.size else 0
    map_index = np.asarray(map_index, dtype=np.int64)
    cluster_ids = np.asarray(cluster_ids, dtype=np.int64)
    valid = (cluster_ids >= 1) & (cluster_ids <= K)
    if K <= 0 or not valid.any():
        return
    remove = np.zeros((labels.shape[0], K + 1), np.bool_)
    remove[map_index[valid], cluster_ids[valid]] = True
    _zero_cluster_ids(labels, remove)


# ------------------------------------------------------------------ attribute kernels (numba)


@nb.njit("f8[:, :](i8[:], i4[:], i4[:], f8[:], f8[:])", parallel=True, cache=True)
def _bounding_box(offsets, freq_inds, time_inds, freq, time):
    """Time and frequency bounds, pixel count and box density of every group (9 columns).

    Time bounds are extended by half a frame step on each side (the legacy `t / (t_ind + 1) * 0.5` depended on
    the absolute frame index, so a chunked run's boxes differed from the whole run's by a fraction of a
    millisecond); frequency
    bounds are the plain value extrema (no extension, it misbehaves on logarithmic axes).
    """
    n_groups = len(offsets) - 1
    out = np.empty((n_groups, 9), np.float64)
    half_step = 0.5 * (time[1] - time[0]) if len(time) > 1 else 0.0
    for g in nb.prange(n_groups):
        a, b = offsets[g], offsets[g + 1]
        k_tmin = a
        k_tmax = a
        tmin = time[time_inds[a]]
        tmax = tmin
        fmin = freq[freq_inds[a]]
        fmax = fmin
        ti_min = time_inds[a]
        ti_max = ti_min
        fi_min = freq_inds[a]
        fi_max = fi_min
        for p in range(a + 1, b):
            t = time[time_inds[p]]
            if t < tmin:
                tmin = t
                k_tmin = p
            if t > tmax:
                tmax = t
                k_tmax = p
            f = freq[freq_inds[p]]
            if f < fmin:
                fmin = f
            if f > fmax:
                fmax = f
            ti_min = min(ti_min, time_inds[p])
            ti_max = max(ti_max, time_inds[p])
            fi_min = min(fi_min, freq_inds[p])
            fi_max = max(fi_max, freq_inds[p])
        t_start = tmin - half_step
        t_end = tmax + half_step
        n = b - a
        out[g, 0] = t_start
        out[g, 1] = t_end
        out[g, 2] = t_end - t_start
        out[g, 3] = fmin
        out[g, 4] = fmax
        out[g, 5] = fmax - fmin
        out[g, 6] = np.log2((fmax + 1e-8) / (fmin + 1e-8))
        out[g, 7] = n
        out[g, 8] = n / ((ti_max - ti_min + 1) * (fi_max - fi_min + 1))
    return out


@nb.njit("f8[:, :](i8[:], i4[:], i4[:], f8[:], f8[:], f8[:])", parallel=True, cache=True, error_model="numpy")
def _energy_statistics(offsets, freq_inds, time_inds, freq, time, energy):
    """Sum, mean, peak, std, skewness, kurtosis, spectral flatness, entropy, peak time and
    peak frequency of the energy of every group (10 columns); scipy.stats semantics."""
    n_groups = len(offsets) - 1
    out = np.empty((n_groups, 10), np.float64)
    eps = np.finfo(np.float64).eps
    for g in nb.prange(n_groups):
        a, b = offsets[g], offsets[g + 1]
        n = b - a
        total = 0.0
        k_peak = a
        e_peak = energy[a]
        for p in range(a, b):
            e = energy[p]
            total += e
            if not np.isnan(e_peak) and (e > e_peak or np.isnan(e)):  # first maximum; a NaN wins
                e_peak = e
                k_peak = p
        mean = total / n
        s2 = 0.0
        s3 = 0.0
        s4 = 0.0
        log_sum = 0.0
        entropy = 0.0
        for p in range(a, b):
            e = energy[p]
            d = e - mean
            d2 = d * d
            s2 += d2
            s3 += d2 * d
            s4 += d2 * d2
            log_sum += np.log(e)
            q = e / total
            if q > 0:
                entropy -= q * np.log(q)
            elif q != q:
                entropy = np.nan
        m2 = s2 / n
        m3 = s3 / n
        m4 = s4 / n
        std = np.sqrt(s2 / (n - 1)) if n > 1 else 0.0
        if m2 <= (eps * mean) ** 2:
            skewness = np.nan
            kurtosis = np.nan
        else:
            skewness = m3 / m2 ** 1.5
            if n > 2:
                skewness = np.sqrt((n - 1.0) * n) / (n - 2.0) * m3 / m2 ** 1.5
            kurtosis = m4 / m2 ** 2.0 - 3.0
            if n > 3:
                kurtosis = (1.0 / (n - 2.0) / (n - 3.0) * ((n * n - 1.0) * m4 / m2 ** 2.0 - 3.0 * (n - 1.0) ** 2.0) + 3.0) - 3.0
        out[g, 0] = total
        out[g, 1] = mean
        out[g, 2] = e_peak
        out[g, 3] = std
        out[g, 4] = skewness
        out[g, 5] = kurtosis
        out[g, 6] = np.exp(log_sum / n) / mean
        out[g, 7] = entropy
        out[g, 8] = time[time_inds[k_peak]]
        out[g, 9] = freq[freq_inds[k_peak]]
    return out


@nb.njit("f8[:, :](i8[:], i4[:], i4[:], f8[:])", parallel=True, cache=True, error_model="numpy")
def _marginal_statistics(offsets, freq_inds, time_inds, energy):
    """Entropy and flatness of the time and frequency marginals of the energy (4 columns).

    Marginals are `np.bincount` of the pixel indices weighted by the energy, empty bins dropped,
    normalised; entropy renormalises once more as `scipy.stats.entropy` does.
    """
    n_groups = len(offsets) - 1
    out = np.empty((n_groups, 4), np.float64)
    for g in nb.prange(n_groups):
        a, b = offsets[g], offsets[g + 1]
        ti_min = time_inds[a]
        ti_max = ti_min
        fi_min = freq_inds[a]
        fi_max = fi_min
        for p in range(a + 1, b):
            ti_min = min(ti_min, time_inds[p])
            ti_max = max(ti_max, time_inds[p])
            fi_min = min(fi_min, freq_inds[p])
            fi_max = max(fi_max, freq_inds[p])
        t_pdf = np.zeros(ti_max - ti_min + 1, np.float64)
        f_pdf = np.zeros(fi_max - fi_min + 1, np.float64)
        for p in range(a, b):
            t_pdf[time_inds[p] - ti_min] += energy[p]
            f_pdf[freq_inds[p] - fi_min] += energy[p]
        for axis in range(2):
            pdf = t_pdf if axis == 0 else f_pdf
            total = 0.0
            n_bins = 0
            for v in pdf:
                if v > 0:
                    total += v
                    n_bins += 1
            norm_sum = 0.0
            log_sum = 0.0
            for v in pdf:
                if v > 0:
                    q = v / total
                    norm_sum += q
                    log_sum += np.log(q)
            entropy = 0.0
            for v in pdf:
                if v > 0:
                    q = v / total / norm_sum
                    entropy -= q * np.log(q)
            flatness = np.exp(log_sum / n_bins) / (norm_sum / n_bins) if n_bins > 0 else np.nan
            out[g, 2 * axis] = entropy
            out[g, 2 * axis + 1] = flatness
    return out


@nb.njit("f8[:, :](i8[:], i4[:], i4[:], f8[:], f8[:], f8[:])", parallel=True, cache=True, error_model="numpy")
def _central_moments(offsets, freq_inds, time_inds, freq, time, energy):
    """Frequency and time centroid, std, skewness, kurtosis and the covariance of every group
    (9 columns) from the energy-weighted pseudo-central moments of `clustering.central_moments`."""
    n_groups = len(offsets) - 1
    out = np.empty((n_groups, 9), np.float64)
    for g in nb.prange(n_groups):
        a, b = offsets[g], offsets[g + 1]
        m00 = 0.0
        for p in range(a, b):
            m00 += energy[p]
        m10 = 0.0
        m01 = 0.0
        for p in range(a, b):
            w = energy[p] / m00
            m10 += w * freq[freq_inds[p]]
            m01 += w * time[time_inds[p]]
        m11 = 0.0
        m20 = 0.0
        m02 = 0.0
        m30 = 0.0
        m03 = 0.0
        m40 = 0.0
        m04 = 0.0
        for p in range(a, b):
            w = energy[p] / m00
            fc = freq[freq_inds[p]] - m10
            tc = time[time_inds[p]] - m01
            fc2 = fc * fc
            tc2 = tc * tc
            m11 += w * fc * tc
            m20 += w * fc2
            m02 += w * tc2
            m30 += w * (fc2 * fc)
            m03 += w * (tc2 * tc)
            m40 += w * (fc2 * fc * fc)
            m04 += w * (tc2 * tc * tc)
        f_std = np.sqrt(m20)
        t_std = np.sqrt(m02)
        out[g, 0] = m10
        out[g, 1] = f_std
        out[g, 2] = m30 / (f_std ** 3 + 1e-8)
        out[g, 3] = m40 / (m20 ** 2 + 1e-8)
        out[g, 4] = m11
        out[g, 5] = m01
        out[g, 6] = t_std
        out[g, 7] = m03 / (t_std ** 3 + 1e-8)
        out[g, 8] = m04 / (m02 ** 2 + 1e-8)
    return out


@nb.njit("f8[:, :](i8[:], i4[:], i4[:], f8[:], f8[:], f8[:])", parallel=True, cache=True)
def _peaks(offsets, freq_inds, time_inds, freq, time, energy):
    """Time and frequency of the first maximum of the energy of every group (2 columns)."""
    n_groups = len(offsets) - 1
    out = np.empty((n_groups, 2), np.float64)
    for g in nb.prange(n_groups):
        a, b = offsets[g], offsets[g + 1]
        k_peak = a
        e_peak = energy[a]
        for p in range(a + 1, b):
            e = energy[p]
            if not np.isnan(e_peak) and (e > e_peak or np.isnan(e)):
                e_peak = e
                k_peak = p
        out[g, 0] = time[time_inds[k_peak]]
        out[g, 1] = freq[freq_inds[k_peak]]
    return out


@nb.njit("f8[:, :](i8[:], i4[:], i4[:], f8[:], f8[:, :])", parallel=True, cache=True)
def _arrival_estimates(offsets, freq_inds, time_inds, time, components):
    """Per component: time of its peak pixel and the earliest time among the group's pixels in
    the peak's frequency row (2 columns per component, interleaved onset, arrival)."""
    n_groups = len(offsets) - 1
    n_comp = components.shape[0]
    out = np.empty((n_groups, 2 * n_comp), np.float64)
    for g in nb.prange(n_groups):
        a, b = offsets[g], offsets[g + 1]
        for c in range(n_comp):
            k_peak = a
            v_peak = components[c, a]
            for p in range(a + 1, b):
                v = components[c, p]
                if not np.isnan(v_peak) and (v > v_peak or np.isnan(v)):
                    v_peak = v
                    k_peak = p
            f_peak = freq_inds[k_peak]
            t_first = time[time_inds[k_peak]]
            for p in range(a, b):
                if freq_inds[p] == f_peak:
                    t_first = min(t_first, time[time_inds[p]])
            out[g, 2 * c] = time[time_inds[k_peak]]
            out[g, 2 * c + 1] = t_first
    return out


# ------------------------------------------------------------------ attribute kernels (objects)


class AttributeKernel:
    """Base of the batched attribute kernels: `columns` and `__call__(groups, freq, time, values, masks)`.

    `column_dtypes` names columns that are cast after the call (integers of the catalog).
    `column_info` maps every column (template) to its `(meaning, unit)`: the unit `sec` or `Hz` gets the
    catalog's suffix (`clustering.apply_units`), any other unit none. `time_columns` names the columns that
    are absolute times of the record, which `concatenate_cluster_catalogs` shifts when chunk results are
    joined (durations and spreads are not listed). Kernels bound to a distribution return no columns when
    it is absent from `values`, as the legacy `default_attributes` skipped its energy statistics when the
    distribution was missing.
    """
    columns = ()
    column_dtypes = {}
    column_info = {}
    time_columns = ()

    def __call__(self, groups, freq, time, values, masks):
        raise NotImplementedError

    def to_spec(self):
        """The constructor keywords of this kernel, for the JSON model format (`io.formats`): the attributes
        named like the parameters of `__init__`. Kernels with other state override this and `from_spec`."""
        import inspect
        names = [p for p in inspect.signature(type(self).__init__).parameters if p != "self"]
        return {name: getattr(self, name) for name in names if hasattr(self, name)}

    @classmethod
    def from_spec(cls, spec):
        """A kernel from its `to_spec` dictionary."""
        return cls(**spec)


class EventID(AttributeKernel):
    """`Event_ID`: the event-ID map at the first pixel of every cluster (masked when the map has the trim mask's shape)."""
    name = "event_id"
    description = "the event ID (phase separation) of every cluster, read at its first pixel"
    columns = ("Event_ID",)
    column_info = {"Event_ID": ("event ID of the cluster after phase separation; the cluster ID when no phases", "id")}

    def __init__(self, distribution="spectrogram_event_ID"):
        self.distribution = distribution

    def __call__(self, groups, freq, time, values, masks):
        if self.distribution not in values:
            return np.empty((groups.n_groups, 0))
        ids = values[self.distribution]
        first = groups.offsets[:-1]
        out = ids[groups.map_of_group, 0, groups.freq_inds[first], groups.time_inds[first]]
        mask = masks.get(self.distribution)
        if mask is not None and mask.shape == ids.shape:
            out = out * mask[groups.map_of_group, 0, groups.freq_inds[first], groups.time_inds[first]]
        return out.reshape(-1, 1)


class BoundingBox(AttributeKernel):
    """Time and frequency bounds, bandwidth in Hz and octaves, pixel count and box density."""
    name = "bounding_box"
    description = "the time-frequency box of every cluster, its size and how densely the cluster fills it"
    columns = ("Time_start", "Time_end", "Time_duration", "Frequency_start", "Frequency_end",
               "Frequency_bandwidth", "Frequency_bandwidth_octaves", "Nonzero_Bins", "Box_Density")
    column_dtypes = {"Nonzero_Bins": np.int64}
    time_columns = ("Time_start", "Time_end")
    column_info = {"Time_start": ("first frame of the cluster", "sec"), "Time_end": ("last frame of the cluster", "sec"),
                   "Time_duration": ("Time_end - Time_start", "sec"),
                   "Frequency_start": ("lowest bin of the cluster", "Hz"), "Frequency_end": ("highest bin of the cluster", "Hz"),
                   "Frequency_bandwidth": ("Frequency_end - Frequency_start", "Hz"),
                   "Frequency_bandwidth_octaves": ("log2(Frequency_end / Frequency_start)", "octaves"),
                   "Nonzero_Bins": ("number of pixels of the cluster", "pixels"),
                   "Box_Density": ("pixels of the cluster over the pixels of its box", "fraction")}

    def __call__(self, groups, freq, time, values, masks):
        return _bounding_box(groups.offsets, groups.freq_inds, groups.time_inds, freq, time)


class _DistributionKernel(AttributeKernel):
    """Kernel over one distribution (norm over components, masked), named by `prefix` in its columns
    (`prefix` was called `name` before the registry; the keyword is still accepted)."""
    column_templates = ()
    column_info_templates = {}

    def __init__(self, distribution="spectrogram_SNR", prefix=None, name=None):
        """`prefix` is the columns' `{name}` (the distribution's by default); `name` is its older spelling,
        kept for saved options, and has nothing to do with the registry's `name` of the kernel class."""
        self.distribution = distribution
        self.prefix = prefix if prefix is not None else (name if name is not None else column_prefix(distribution))
        self.columns = tuple(col.replace("{name}", self.prefix) for col in self.column_templates)
        self.column_info = {col.replace("{name}", self.prefix): info  # `{i}` of ArrivalEstimates stays a template
                            for col, info in self.column_info_templates.items()}

    def to_spec(self):
        """The kernel's constructor arguments, for saving."""
        return {"distribution": self.distribution, "prefix": self.prefix}

    def energy(self, groups, values, masks):
        """The distribution's energy and components at the clusters' pixels (`ClusterGroups.gather`)."""
        return groups.gather(self.distribution, values[self.distribution], masks.get(self.distribution))

    def __call__(self, groups, freq, time, values, masks):
        if self.distribution not in values:
            return np.empty((groups.n_groups, 0))
        return self.compute(groups, freq, time, *self.energy(groups, values, masks))

    def compute(self, groups, freq, time, energy, components):
        """The kernel's columns per cluster from the gathered energy; the subclasses."""
        raise NotImplementedError


class EnergyStatistics(_DistributionKernel):
    """Sum, mean, peak, std, skewness, kurtosis, flatness and entropy of the energy, and the peak time and frequency."""
    name = "energy_statistics"
    description = "statistics of the distribution's values over the cluster's pixels, and where its peak is"
    column_info_templates = {"{name}_sum": ("sum of the values over the cluster", "distribution"),
                             "{name}_mean": ("mean value over the cluster", "distribution"),
                             "{name}_peak": ("largest value in the cluster", "distribution"),
                             "{name}_std": ("standard deviation of the values", "distribution"),
                             "{name}_skewness": ("skewness of the values (Fisher, bias-corrected)", "dimensionless"),
                             "{name}_kurtosis": ("excess kurtosis of the values (bias-corrected)", "dimensionless"),
                             "{name}_flatness": ("geometric over arithmetic mean of the values", "fraction"),
                             "{name}_entropy": ("Shannon entropy of the values normalised to one", "nats"),
                             "Time_{name}_peak": ("frame of the largest value", "sec"),
                             "Frequency_{name}_peak": ("bin of the largest value", "Hz")}
    column_templates = ("{name}_sum", "{name}_mean", "{name}_peak", "{name}_std", "{name}_skewness",
                        "{name}_kurtosis", "{name}_flatness", "{name}_entropy", "Time_{name}_peak",
                        "Frequency_{name}_peak")
    time_columns = ("Time_{name}_peak",)

    def compute(self, groups, freq, time, energy, components):
        """`_energy_statistics` of every cluster."""
        return _energy_statistics(groups.offsets, groups.freq_inds, groups.time_inds, freq, time, energy)


class MarginalStatistics(_DistributionKernel):
    """Entropy and flatness of the time and frequency marginals of the energy."""
    name = "marginal_statistics"
    description = "entropy and flatness of the cluster's energy summed over frequency (time marginal) and over time"
    column_info_templates = {"Time_{name}_entropy": ("entropy of the time marginal", "nats"),
                             "Time_{name}_flatness": ("flatness of the time marginal", "fraction"),
                             "Frequency_{name}_entropy": ("entropy of the frequency marginal", "nats"),
                             "Frequency_{name}_flatness": ("flatness of the frequency marginal", "fraction")}
    column_templates = ("Time_{name}_entropy", "Time_{name}_flatness", "Frequency_{name}_entropy",
                        "Frequency_{name}_flatness")

    def compute(self, groups, freq, time, energy, components):
        """`_marginal_statistics` of every cluster."""
        return _marginal_statistics(groups.offsets, groups.freq_inds, groups.time_inds, energy)


class CentralMoments(_DistributionKernel):
    """Energy-weighted centroid, std, skewness and kurtosis in frequency and time, and their covariance."""
    name = "central_moments"
    description = "energy-weighted centroid, spread, skewness and kurtosis of the cluster in time and frequency"
    column_info_templates = {"Frequency_{name}_centroid": ("energy-weighted mean frequency", "Hz"),
                             "Frequency_{name}_std": ("energy-weighted frequency spread", "Hz"),
                             "Frequency_{name}_skewness": ("energy-weighted frequency skewness", "dimensionless"),
                             "Frequency_{name}_kurtosis": ("energy-weighted frequency kurtosis", "dimensionless"),
                             "Time_Frequency_{name}_covar": ("energy-weighted time-frequency covariance", "sec*Hz"),
                             "Time_{name}_centroid": ("energy-weighted mean time", "sec"),
                             "Time_{name}_std": ("energy-weighted time spread", "sec"),
                             "Time_{name}_skewness": ("energy-weighted time skewness", "dimensionless"),
                             "Time_{name}_kurtosis": ("energy-weighted time kurtosis", "dimensionless")}
    column_templates = ("Frequency_{name}_centroid", "Frequency_{name}_std", "Frequency_{name}_skewness",
                        "Frequency_{name}_kurtosis", "Time_Frequency_{name}_covar", "Time_{name}_centroid",
                        "Time_{name}_std", "Time_{name}_skewness", "Time_{name}_kurtosis")
    time_columns = ("Time_{name}_centroid",)

    def compute(self, groups, freq, time, energy, components):
        """`_central_moments` of every cluster."""
        return _central_moments(groups.offsets, groups.freq_inds, groups.time_inds, freq, time, energy)


class PeakSummary(_DistributionKernel):
    """`Time_peak` and `Frequency_peak`: the peak of the named distribution (legacy: energy if present, else SNR)."""
    name = "peak_summary"
    description = "time and frequency of the cluster's peak (the energy's when present, else the distribution's)"
    column_info_templates = {"Time_peak": ("frame of the peak", "sec"), "Frequency_peak": ("bin of the peak", "Hz")}
    column_templates = ("Time_peak", "Frequency_peak")
    time_columns = ("Time_peak",)

    def compute(self, groups, freq, time, energy, components):
        """`_peaks` of every cluster."""
        return _peaks(groups.offsets, groups.freq_inds, groups.time_inds, freq, time, energy)


class ArrivalEstimates(_DistributionKernel):
    """Per component `i`: `Onset_peak_freq_i_sec` (time of the component's peak pixel) and
    `Arrival_peak_freq_i_sec` (earliest time of the cluster in the peak's frequency row)."""
    name = "arrival_estimates"
    description = "onset and arrival times per component from the peak frequency's energy along time"
    column_info_templates = {"Onset_peak_freq_{i}_sec": ("onset of component i at the peak frequency", "sec"),
                             "Arrival_peak_freq_{i}_sec": ("arrival of component i at the peak frequency", "sec")}
    column_templates = ()
    time_columns = ("Onset_peak_freq_{i}_sec", "Arrival_peak_freq_{i}_sec")

    def __call__(self, groups, freq, time, values, masks):
        if self.distribution not in values:
            return np.empty((groups.n_groups, 0))
        energy, components = self.energy(groups, values, masks)
        self.columns = tuple(f"{kind}_peak_freq_{i}_sec" for i in range(components.shape[0])
                             for kind in ("Onset", "Arrival"))
        return _arrival_estimates(groups.offsets, groups.freq_inds, groups.time_inds, time, components)


# ----------------------------------------------------------------------------- registry
# column prefixes of the distributions the kernels read: the legacy names of the catalog columns
DISTRIBUTION_PREFIXES = {"spectrogram_SNR": "SNR", "spectrogram": "Energy"}


def column_prefix(distribution):
    """The column prefix of a distribution: `SNR` for `spectrogram_SNR`, `Energy` for `spectrogram`, else itself."""
    return DISTRIBUTION_PREFIXES.get(distribution, distribution)


# columns of the projection (`projection.ProjectCatalogs`): absolute times, shifted like the kernels' `time_columns`
PROJECTION_TIME_COLUMNS = ("Interval_start_sec", "Interval_end_sec")
# columns of `clustering.calculate_moments` that are named like times and are none: they are not shifted
MOMENT_COLUMNS = ("Time_std_sec", "Time_skew_sec", "Time_kurtosis_sec")


def _column_templates():
    """`(pattern, unit, absolute_time)` of every column template of every registered kernel: `{name}` matches a
    distribution prefix, `{i}` a component index, and the catalog's `_sec` / `_Hz` suffix may follow. A column that
    starts with `Time_` or `Frequency_` has no distribution prefix: `{name}_std` is not the `Time_std` of a legacy
    per-cluster function."""
    templates = []
    for kernel_class in ATTRIBUTE_KERNELS.values():
        info = getattr(kernel_class, "column_info_templates", None) or kernel_class.column_info
        times = set(kernel_class.time_columns)
        templates += [(template, unit, template in times) for template, (_, unit) in info.items()]
    # a template that starts with a literal (`Time_peak`, `Time_{name}_peak`) is tried before one that starts with
    # the prefix (`{name}_peak`), which would otherwise claim `Time_peak` with the prefix `Time`
    templates.sort(key=lambda row: row[0].startswith("{"))
    rows = []
    for template, unit, is_time in templates:
        pattern = re.escape(template).replace(r"\{name\}", r"(?P<name>.+?)").replace(r"\{i\}", r"(?P<i>\d+)")
        no_prefix = "(?!Time_|Frequency_)" if template.startswith("{") else ""
        rows.append((re.compile(f"^{no_prefix}{pattern}(?:_sec|_Hz)?$"), unit, is_time))
    return rows


def _match_columns(columns):
    """`{column: (unit, absolute_time)}` for the catalog columns a registered kernel declares."""
    templates = _column_templates()
    matched = {}
    for column in columns:
        for pattern, unit, is_time in templates:
            if pattern.match(column):
                matched[column] = (unit, is_time)
                break
    return matched


def column_units(columns):
    """`{column: unit}` of the catalog columns a registered kernel declares, with or without the catalog's
    suffix; columns of legacy per-cluster functions are absent (`clustering.apply_units` falls back to their
    names)."""
    return {column: unit for column, (unit, _) in _match_columns(columns).items()}


def absolute_time_columns(columns):
    """The catalog columns that are absolute times of the record, shifted when chunk results are joined
    (`clustering.concatenate_cluster_catalogs`): the kernels' `time_columns`, the projection's interval bounds
    and, for columns no kernel declares (legacy per-cluster functions), the names `Time_*_sec` (the
    `MOMENT_COLUMNS` excepted), `*_arrival_sec`, `Onset_*` and `Arrival_*`."""
    matched = _match_columns(columns)
    found = []
    for column in columns:
        if column in matched:
            is_time = matched[column][1]
        else:
            is_time = (column in PROJECTION_TIME_COLUMNS or (column.startswith("Time_") and column.endswith("_sec"))
                       or column.endswith("_arrival_sec") or column.startswith(("Onset_", "Arrival_"))) \
                and column not in MOMENT_COLUMNS
        if is_time:
            found.append(column)
    return found


ATTRIBUTE_KERNELS = {kernel.name: kernel for kernel in (EventID, BoundingBox, EnergyStatistics, MarginalStatistics,
                                                        CentralMoments, PeakSummary, ArrivalEstimates)}
DEFAULT_KERNEL_NAMES = ("event_id", "bounding_box", "energy_statistics", "marginal_statistics", "central_moments",
                        "peak_summary", "arrival_estimates")


def kernel_from_name(name):
    """A kernel instance from a registry name, with its distribution after a colon:
    `'bounding_box'`, `'energy_statistics'` (on `spectrogram_SNR`), `'energy_statistics:spectrogram'`."""
    base, _, distribution = name.partition(":")
    if base not in ATTRIBUTE_KERNELS:
        raise KeyError(f"unknown attribute kernel {base!r}; registered: {sorted(ATTRIBUTE_KERNELS)}")
    kernel = ATTRIBUTE_KERNELS[base]
    if not distribution:
        return kernel()
    if kernel is EventID:
        return kernel(distribution)
    if not issubclass(kernel, _DistributionKernel):
        raise ValueError(f"{base!r} takes no distribution")
    return kernel(distribution)


def describe_attributes(distribution="spectrogram_SNR"):
    """A `pandas.DataFrame` (kernel, column, meaning, unit, kind, distribution) of every registered kernel's
    columns, as they appear in the catalog (`clustering.apply_units` adds `_sec` and `_Hz` to the columns whose
    unit is `sec` or `Hz`); `kind` is `time` for an absolute time of the record (shifted when chunk results are
    joined), empty otherwise. Unit `distribution` means the unit of the distribution the kernel reads (SNR is
    dimensionless, the spectrogram is amplitude)."""
    import pandas as pd
    from cats.stages.clustering import apply_units
    rows = []
    for name, kernel_class in ATTRIBUTE_KERNELS.items():
        # a kernel bound to a distribution by default keeps its own default; the SNR-bound ones follow `distribution`
        default = kernel_class().distribution if issubclass(kernel_class, _DistributionKernel) else None
        reads = distribution if default == "spectrogram_SNR" else default
        kernel = kernel_from_name(f"{name}:{reads}" if issubclass(kernel_class, _DistributionKernel) else name)
        reads = kernel.distribution if hasattr(kernel, "distribution") else ""
        info = getattr(kernel, "column_info", {})
        templates = getattr(kernel, "column_info_templates", None) or info
        for (column, (meaning, unit)), template in zip(info.items(), templates):
            if "{i}" in column:
                shown = column
            else:
                frame = pd.DataFrame(columns=[column])
                apply_units(frame)  # renames in place: the `_sec` / `_Hz` suffixes of the catalog
                shown = frame.columns[0]
            kind = "time" if template in kernel.time_columns else ""
            rows.append({"kernel": name, "column": shown, "meaning": meaning, "unit": unit, "kind": kind,
                         "distribution": reads})
    return pd.DataFrame(rows, columns=["kernel", "column", "meaning", "unit", "kind", "distribution"])


def default_attribute_kernels(distribution="spectrogram_SNR", prefix=None, event_id="spectrogram_event_ID", name=None):
    """The kernels reproducing `event_id_recorder` and `default_attributes`, in their column order; `prefix` is
    the columns' `{name}` (`name` is its older spelling, kept for saved options)."""
    prefix = prefix if prefix is not None else (name if name is not None else column_prefix(distribution))
    return [EventID(event_id), BoundingBox(), EnergyStatistics(distribution, prefix),
            MarginalStatistics(distribution, prefix), CentralMoments(distribution, prefix),
            PeakSummary(distribution, prefix), ArrivalEstimates(distribution)]


class PerClusterFunction(AttributeKernel):
    """Adapter running a legacy per-cluster function `func(freq, time, values_dict, inds) -> dict` (a function
    with a `time_step` parameter also gets the time axis step: the half-frame extension of the bounding box)
    over the groups; returns a dict of column lists (dtypes inferred by pandas, as before)."""
    name = "per_cluster_function"
    description = "a legacy per-cluster function run over the clusters"

    def __init__(self, func):
        self.func = func
        import inspect
        try:
            self._takes_step = "time_step" in inspect.signature(func).parameters
        except (TypeError, ValueError):  # a callable without a signature (a numba dispatcher, a builtin)
            self._takes_step = False

    def _step_kwargs(self, time):
        """`{'time_step': step}` for a function that takes the time axis step, `{}` otherwise."""
        return {"time_step": float(time[1] - time[0])} if self._takes_step and len(time) > 1 else {}

    def __call__(self, groups, freq, time, values, masks):
        columns = {}
        for g in range(groups.n_groups):
            fi, ti = groups.pixels(g)
            slices = legacy_slices(groups, g, values, masks, fi, ti)
            for key, value in self.func(freq[fi], time[ti], slices, (fi, ti), **self._step_kwargs(time)).items():
                columns.setdefault(key, []).append(value)
        return columns


def legacy_slices(groups, g, values, masks, fi, ti):
    """Per-cluster value slices in the legacy layout: aggregated axes of the array, then pixels
    (`(N,)` without aggregation), masked where the trim mask applies to that distribution."""
    m = groups.map_of_group[g]
    slices = {}
    for name, val4 in values.items():
        sliced = val4[m][:, fi, ti]
        mask4 = masks.get(name)
        if mask4 is not None:
            sliced = sliced * mask4[m][:, fi, ti]
        shape = groups.aggr_sizes.get(name, (sliced.shape[0],)) if groups.aggr_axes else ()
        slices[name] = sliced.reshape(shape + (len(fi),))
    return slices


def resolve_attribute_kernels(feature_funcs=None, attribute_kernels=None, **defaults):
    """Effective kernels as groups (lists) that run in order: `attribute_kernels` as one group,
    then one group per entry of `feature_funcs`.

    `default_attributes` and `bbox_peaks` become the default kernel set without `EventID`,
    `event_id_recorder` becomes `EventID`, any other callable is wrapped by `PerClusterFunction`.
    With neither given, the default kernels form two groups (`EventID`, the rest), which is what
    the legacy default function list produced. Column order in the catalog follows the legacy
    `ChainMap` rule: the groups of `feature_funcs` in reversed order, each group forward, after
    the `attribute_kernels` group; on a duplicated column name the group that ran first wins.
    """
    from cats.stages.clustering import bbox_peaks, default_attributes
    from cats.stages.phaseseparation import event_id_recorder

    if feature_funcs is None and attribute_kernels is None:
        kernels = default_attribute_kernels(**defaults)
        return [kernels[:1], kernels[1:]]
    groups = [[kernel_from_name(k) if isinstance(k, str) else k for k in attribute_kernels]] if attribute_kernels else []
    for func in feature_funcs or []:
        if func is default_attributes or func is bbox_peaks:
            groups.append(default_attribute_kernels(**defaults)[1:])
        elif func is event_id_recorder:
            groups.append([EventID(defaults.get("event_id", "spectrogram_event_ID"))])
        elif isinstance(func, AttributeKernel):
            groups.append([func])
        else:
            groups.append([PerClusterFunction(func)])
    return groups
