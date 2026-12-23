"""Phase separation: every cluster of the trimmed spectrogram split into its phases (sub-clusters).

A separator is a mapping function of `NewMapFromClusters` (the same call signature as the per-cluster
functions of `stages.clustering.ClusterCatalogs`) that returns a phase label per pixel of the cluster. The
pipeline (`CATS.apply_PhaseSeparation`) replaces the cluster map by the phase map and keeps the cluster map
as `spectrogram_event_ID`: in the catalog `Event_ID` names the cluster and `Cluster_ID` the phase. The
catalog stage groups pixels by the phase map's value alone, so every separator numbers its phases uniquely
within a trace (`counter`, reset per trace by `NewMapFromClusters`).

1. Topological separation: ToMATo (`_tomato`, persistence-based clustering in union-find) on the cluster's
   time-frequency box (`TopoPhaseSeparator2D`) or on its projection onto time as a one-row map
   (`TopoPhaseSeparator1D`); the prominence threshold given, inferred from the model's `minSNR`, or from
   the largest gap of the persistence diagram (`_min_prominence`). An inferred threshold is in SNR units and
   the projection onto time is then kept in them (`norm_func` None).
2. Spline separation: a smoothing cubic spline of the projection onto time, its maxima the phases, each
   maximum's prominence its rise above the minimum to its left (the cluster's first frame for the first).
"""

from typing import ClassVar, List, Dict, Callable, Union, Tuple
from pydantic import BaseModel
import numpy as np
import numba as nb
from scipy import interpolate
from cats.stages.attributes import ClusterGroups, legacy_slices
from cats.stages.clustering import aggregate_feature_values
from cats.common.arrays import replace_int_by_slice


def NewMapFromClusters(values_dict: Dict[str, np.ndarray],
                       CID: np.ndarray,
                       freq: np.ndarray,
                       time: np.ndarray,
                       map_funcs: List[Callable],
                       out_dtypes: List[str] = None,
                       out_is_aggr: List[bool] = None,
                       aggr_clustering_axis: Union[int, Tuple[int], None] = None,
                       groups: ClusterGroups = None):
    """
        Acts very much like `cats.clustering.ClusterCatalogs`, but instead 'pd.DataFrame' returns 'np.ndarray'
        which the same shape as 'Cluster_ID' values or 'values_dict' arrays. It is useful if a new distribution
        is needed to be calculated based on the distribution in the clusters.

        Clusters are located once by `attributes.ClusterGroups` (one parallel sweep over the maps);
        the mapping functions are then called per cluster in the legacy layout.

        Arguments:
            values_dict : Dict[str, np.ndarray] : dictionary of feature distributions.
            CID : np.ndarray : Cluster_ID array.
            freq : np.ndarray : frequency values.
            time : np.ndarray : time values.
            map_funcs : List[Callable] : list of mapping functions to apply on feature distributions.
            out_dtypes : List[str] : list of output dtypes for each mapping function.
            out_is_aggr : List[bool] : list of flags to indicate if the output is aggregated or not.
            aggr_clustering_axis : Union[int, Tuple[int], None] : axis to aggregate the clustering.
            groups : ClusterGroups : the groups of `CID`, when already built.
    """

    if not (isinstance(map_funcs, (list, tuple))):
        raise TypeError("`map_funcs` must be list or tuple")
    if not (all([callable(mf) for mf in map_funcs])):
        raise TypeError("`map_funcs` must be callable")

    if not (all([val.shape[-2:] == CID.shape[-2:] for val in values_dict.values()])):
        raise ValueError("Key time-freq dimensions (last two) must coincide with CID array for all 'values_dict'")

    shape_aggr = CID.shape
    shape_raw = list(values_dict.values())[0].shape
    output_maps = [np.zeros(shape_aggr if aggr else shape_raw, dtype=dtype)
                   for aggr, dtype in zip(out_is_aggr, out_dtypes)]

    trace_shape = CID.shape[:-2]
    groups = groups if groups is not None else ClusterGroups(CID, aggr_clustering_axis)
    values = {name: groups.view(val, name) for name, val in values_dict.items()}
    freq, time = np.asarray(freq), np.asarray(time)

    # a mapping function with `separate_groups` (the topological separators) labels every cluster of every map
    # in one call; the others run per cluster below
    per_cluster = []
    for k, mf in enumerate(map_funcs):
        fused = mf.separate_groups(groups, values, freq, time) if hasattr(mf, 'separate_groups') else None
        if fused is None:
            per_cluster.append((k, mf))
        else:
            output_maps[k][...] = fused.reshape(shape_aggr if out_is_aggr[k] else shape_raw)
    if not per_cluster:
        return output_maps

    last_map = -1
    ind = val_ind = ()
    for g in range(groups.n_groups):  # groups are ordered by map, then by cluster ID
        m = groups.map_of_group[g]
        if m != last_map:  # new trace: reset the mapping funcs, as the per-trace loop did
            for _, mf in per_cluster:
                if hasattr(mf, 'reset'):
                    mf.reset()
            last_map = m
            ind = tuple(int(i) for i in np.unravel_index(m, trace_shape)) if trace_shape else ()
            val_ind = replace_int_by_slice(ind, aggr_clustering_axis)  # for slicing values_dict (handles aggr.)

        freq_inds, time_inds = sep_inds = groups.pixels(g)
        vals_slices_dict = legacy_slices(groups, g, values, {}, freq_inds, time_inds)

        # Iterate over mapping funcs on feature distributions
        results = [(k, func(freq[freq_inds], time[time_inds], vals_slices_dict, sep_inds)) for k, func in per_cluster]
        for k, res in results:
            out = output_maps[k]
            if res.ndim > 1:  # not aggregated output array: (components..., pixels) into the trace's components
                out[val_ind][(Ellipsis,) + sep_inds] = res
            else:  # aggregated
                out[ind][sep_inds] = res

    return output_maps


@nb.njit("i8(i8[:], i8)", cache=True)
def _find(parent, k):
    """The root of `k` in the union-find forest `parent`, compressing the path behind it."""
    root = k
    while parent[root] != root:
        root = parent[root]
    while parent[k] != root:
        parent[k], k = root, parent[k]
    return root


_TOMATO_OUT = "Tuple((i4[:, :], i8[:], f8[:], f8[:]))"


@nb.njit([f"{_TOMATO_OUT}(f4[:, :], i8, i8, f8, f8, f8)", f"{_TOMATO_OUT}(f8[:, :], i8, i8, f8, f8, f8)"],
         cache=True)
def _tomato(D, q_f, q_t, q_f_oct, prominence_thr, death_base):
    """ToMATo [1] on the density map `D (Nf, Nt)`: the pixels in decreasing density; a pixel without a higher
    neighbour opens a cluster (its peak); otherwise it joins the cluster of its highest neighbour and, for
    every other higher neighbour in another cluster, the lower-born of the two clusters merges into the
    higher one when `min(births) - D[x] < prominence_thr` (the dead cluster's death is `D[x]`), the pixel
    following the live cluster for the neighbours still to come. Union-find over the pixels: a merge is one
    link. The neighbourhood is `q_f` rows, or `q_f_oct` octaves of rows when positive (the row index as the
    frequency's proxy: `[i / 2^oct, i * 2^oct]`), and `q_t` frames; pixels of zero or negative density are
    noise. A pixel keeps merging the clusters it touches after the one it has joined dies, so no phase below the
    threshold survives where three clusters meet and the result does not depend on the scan order.

    Returns `(labels, peaks, births, deaths)`: the live clusters' labels 1..K in creation order (0
    elsewhere) and, per cluster in creation order, the peak's flat index, its birth density and its death
    density (`death_base` for a live cluster: -inf makes its prominence infinite, 0 makes it the birth).
    The prominence of cluster k is `births[k] - deaths[k]`; every live cluster's is above the threshold.

    [1] Chazal, F., Guibas, L. J., Oudot, S. Y., Skraba, P. (2013). Persistence-based clustering in
        Riemannian manifolds. Journal of the ACM 60(6), 1-38 (Algorithm 1).
    """
    Nf, Nt = D.shape
    n = D.size
    flat = D.ravel()
    order = np.argsort(-flat)
    parent = np.arange(n)
    birth = np.zeros(n)                            # valid at roots
    cluster_of = np.full(n, -1, dtype=np.int64)    # cluster number of a root
    assigned = np.zeros(n, dtype=np.bool_)
    peaks = np.empty(n, dtype=np.int64)
    births = np.empty(n)
    alive = np.zeros(n, dtype=np.bool_)
    deaths = np.full(n, death_base)
    n_clusters = 0
    rows = Nf if q_f_oct > 0.0 else 2 * q_f + 1
    higher = np.empty(rows * (2 * q_t + 1), dtype=np.int64)  # the higher neighbours of one pixel
    for x in order:
        d = flat[x]
        if not d > 0.0:
            continue
        i, j = divmod(x, Nt)
        if q_f_oct > 0.0:
            i1 = min(i - 1, round(i * 2 ** (-q_f_oct)))
            i2 = max(i + 1, round(i * 2 ** q_f_oct)) + 1
        else:
            i1, i2 = i - q_f, i + q_f + 1
        i1, i2 = max(i1, 0), min(i2, Nf)
        j1, j2 = max(j - q_t, 0), min(j + q_t + 1, Nt)
        n_higher = 0
        best = -1
        best_d = d
        for ii in range(i1, i2):
            base = ii * Nt
            for jj in range(j1, j2):
                y = base + jj
                dy = flat[y]
                if y != x and dy > d:
                    higher[n_higher] = y
                    n_higher += 1
                    if dy > best_d:  # the first of equals, as np.argmax took it
                        best, best_d = y, dy
        assigned[x] = True
        if n_higher == 0:  # a peak
            birth[x] = d
            cluster_of[x] = n_clusters
            peaks[n_clusters] = x
            births[n_clusters] = d
            alive[n_clusters] = True
            n_clusters += 1
            continue
        r = _find(parent, best)
        parent[x] = r
        for m in range(n_higher):
            rk = _find(parent, higher[m])
            if rk == r:
                continue
            if min(birth[rk], birth[r]) - d < prominence_thr:
                if birth[rk] >= birth[r]:  # the lower-born dies; of equals, the one the pixel joined
                    dead, live = r, rk
                else:
                    dead, live = rk, r
                deaths[cluster_of[dead]] = d
                alive[cluster_of[dead]] = False
                parent[dead] = live
                r = live
    label_of = np.zeros(n_clusters, dtype=np.int32)
    k = 0
    for c in range(n_clusters):
        if alive[c]:
            k += 1
            label_of[c] = k
    labels = np.zeros(n, dtype=np.int32)
    for x in range(n):
        if assigned[x]:
            labels[x] = label_of[cluster_of[_find(parent, x)]]
    return labels.reshape(Nf, Nt), peaks[:n_clusters], births[:n_clusters], deaths[:n_clusters]


@nb.njit("f8(f8[:], i8, i8)", cache=True)
def _min_prominence(prominences, max_k, min_k):
    """`PhaseSeparator.estimate_min_prominence` in numba: the threshold that keeps the `max_k` most prominent
    peaks (`max_k` -1: none asked), else the middle of the largest gap of the sorted persistence diagram,
    the `min_k` largest values left out; half the smallest value when the diagram is too short."""
    p = np.sort(prominences)
    n = len(p)
    if n == 0:
        return 0.0
    if max_k >= 0:
        k_ind = n - min(n, max_k) - 1
        if k_ind < 0:
            return p[0] / 2
        return (p[k_ind] + p[min(k_ind + 1, n - 1)]) / 2
    m = n - min_k
    if m - 1 > 2:
        g = np.argmax(p[1:m] - p[:m - 1])
        return (p[g] + p[g + 1]) / 2
    return p[0] / 2


@nb.njit(["f8[:, :](f8[:, :], UniTuple(i8, 2))",
          "f4[:, :](f4[:, :], UniTuple(i8, 2))",
          "b1[:, :](b1[:, :], UniTuple(i8, 2))"],
         cache=True)
def _topo_density_estimation(Z, q):
    """The map smoothed over the neighbourhood `q = (q_f, q_t)`: the mean of the window at every nonzero
    pixel (a 2D box convolution that skips the zeros). Serial: a cluster's box is small, and the driver
    `_separate_phases` calls it inside its parallel loop over the traces."""
    Nf, Nt = Z.shape
    q_f, q_t = q
    D = np.zeros_like(Z)

    for flat_index in range(0, Z.size):
        if not Z.flat[flat_index] > 0.0:
            continue

        i, j = ind = divmod(flat_index, Nt)

        i1, i2 = max(i - q_f, 0), min(i + q_f + 1, Nf)
        j1, j2 = max(j - q_t, 0), min(j + q_t + 1, Nt)

        D[ind] = Z[i1: i2, j1: j2].mean()

    return D


_DRIVER_ARGS = ("i8[:], i8[:], i4[:], i4[:], f8[:], f8[:], f8, i8, i8, f8, i8, i8, f8, f8, i8, i8, i8, b1, b1, "
                "i4[:, :, :], i8[:]")


@nb.njit([f"void(f4[:, :, :], {_DRIVER_ARGS})", f"void(f8[:, :, :], {_DRIVER_ARGS})"], parallel=True, cache=True)
def _separate_phases(D, group_starts, offsets, freq_inds, time_inds, freq, time, dt_sec, mode, q_f, q_f_oct,
                     time_dist, period_mode, num_periods_smooth, min_prominence, max_k, min_k, projection,
                     smoothing, normalise, out, counters):
    """The topological separators over every cluster of every map at once, parallel over the maps: what
    `TopoPhaseSeparator2D.__call__` (`mode` 2) and `TopoPhaseSeparator1D.__call__` (`mode` 1) do per cluster.

    `D (n_maps, Nf, Nt)` is the distribution aggregated over the components; the clusters are the groups of
    `ClusterGroups` (`offsets`, `freq_inds`, `time_inds`), map `m` owning the groups
    `group_starts[m]:group_starts[m + 1]`. `time_dist` in frames, or negative for half the cluster's period
    (`period_mode` 0: one over the centroid frequency; 1: the energy-weighted spread in time) times
    `num_periods_smooth`; `min_prominence` positive, or 0 for the largest gap of the persistence diagram
    (`max_k` -1: no cap on the phases; `min_k` at least that many). Mode 2 runs `_tomato` on the cluster's
    box (`q_f` rows or `q_f_oct` octaves, smoothed when `smoothing`); mode 1 on the projection onto the
    frames (`projection` 0: the maximum per frame; 1: the sum per frame over the largest pixel count of a
    frame, 'rel_mean'), divided by its maximum when `normalise` (`norm_func` np.max; False keeps the units of
    `D`, as an inferred `min_prominence` needs), every live peak's basin one phase. The phases of a map are
    numbered from 1 in cluster order; `out` gets the labels at the clusters' pixels (0 elsewhere) and
    `counters[m]` the next number of map `m` (the separator's `counter` after the trace).
    """
    n_maps = D.shape[0]
    for m in nb.prange(n_maps):
        counter = 1
        for g in range(group_starts[m], group_starts[m + 1]):
            a, b = offsets[g], offsets[g + 1]
            n_pix = b - a
            f0, f1 = freq_inds[a], freq_inds[a]
            t0, t1 = time_inds[a], time_inds[a]
            for k in range(a, b):
                f0, f1 = min(f0, freq_inds[k]), max(f1, freq_inds[k])
                t0, t1 = min(t0, time_inds[k]), max(t1, time_inds[k])
            flen, tlen = f1 - f0 + 1, t1 - t0 + 1
            values = np.empty(n_pix, dtype=D.dtype)
            for k in range(n_pix):
                values[k] = D[m, freq_inds[a + k], time_inds[a + k]]
            # the time neighbourhood: given, or half the cluster's period in frames
            q_t = time_dist
            if q_t < 0:
                total = 0.0
                for k in range(n_pix):
                    total += values[k]
                if period_mode == 0:
                    f_peak = 0.0
                    for k in range(n_pix):
                        f_peak += freq[freq_inds[a + k]] * values[k]
                    period = total / f_peak if f_peak != 0.0 else 0.0
                else:
                    t_peak = 0.0
                    for k in range(n_pix):
                        t_peak += time[time_inds[a + k]] * values[k]
                    t_peak /= total
                    t_var = 0.0
                    for k in range(n_pix):
                        t_var += (time[time_inds[a + k]] - t_peak) ** 2 * values[k]
                    period = np.sqrt(t_var / total)
                q_t = round(period / 2 * num_periods_smooth / dt_sec)
            q_t = max(1, q_t)
            if mode == 2:
                Z = np.zeros((flen, tlen), dtype=D.dtype)
                for k in range(n_pix):
                    Z[freq_inds[a + k] - f0, time_inds[a + k] - t0] = values[k]
                box = _topo_density_estimation(Z, (q_f, q_t)) if smoothing else Z
                threshold = min_prominence
                if not threshold > 0.0:
                    _, _, births, deaths = _tomato(box, q_f, q_t, q_f_oct, np.inf, -np.inf)
                    threshold = _min_prominence(births - deaths, -1, 1)
                labels, _, _, _ = _tomato(box, q_f, q_t, q_f_oct, threshold, -np.inf)
                n_phases = 0
                for k in range(n_pix):
                    label = labels[freq_inds[a + k] - f0, time_inds[a + k] - t0]
                    n_phases = max(n_phases, label)
                    out[m, freq_inds[a + k], time_inds[a + k]] = label + counter - 1 if label > 0 else 0
                counter += n_phases
            else:
                curve = np.zeros((1, tlen))
                counts = np.zeros(tlen, dtype=np.int64)
                for k in range(n_pix):
                    col = time_inds[a + k] - t0
                    counts[col] += 1
                    if projection == 0:
                        curve[0, col] = max(curve[0, col], values[k])
                    else:
                        curve[0, col] += values[k]
                if projection != 0:
                    curve /= counts.max()
                peak = curve.max()
                if normalise and peak != 0.0:
                    curve /= peak
                threshold = min_prominence
                if not threshold > 0.0:
                    _, _, births, deaths = _tomato(curve, 0, q_t, 0.0, np.inf, 0.0)
                    threshold = _min_prominence(births - deaths, max_k, min_k)
                labels, _, _, _ = _tomato(curve, 0, q_t, 0.0, threshold, 0.0)
                n_phases = labels.max()
                first = np.full(n_phases + 1, tlen, dtype=np.int64)
                last = np.full(n_phases + 1, -1, dtype=np.int64)
                for col in range(tlen):
                    label = labels[0, col]
                    if label > 0:
                        first[label] = min(first[label], col)
                        last[label] = max(last[label], col)
                for k in range(n_pix):
                    col = time_inds[a + k] - t0
                    for label in range(1, n_phases + 1):
                        if first[label] <= col <= last[label]:
                            out[m, freq_inds[a + k], time_inds[a + k]] = label + counter - 1
                            break
                counter += n_phases
        counters[m] = counter


class PhaseSeparator(BaseModel):
    """Base of the separators: the distribution they read, the neighbourhood and prominence of a phase, how
    the cluster's period is estimated and how it is projected onto time, and which parameters the pipeline
    fills in from the model (`infer_params_from_cats`: True for the separator's own list, or the names).
    An inferred `min_prominence` is the model's `minSNR`, in SNR units, so the projection onto time is not
    normalised then: `norm_func` is set to None at construction (`np.max`, the former default that saved models
    carry, is replaced; any other callable is refused). `counter` numbers the phases of a trace;
    `NewMapFromClusters` resets it per trace."""
    dt_sec: float                                     # time step of the frames (the model's `tf_dt_sec`), sec
    on_distribution_name: str                         # the map read: 'spectrogram_SNR' or 'spectrogram'

    time_dist_len: Union[int, None] = None            # neighbourhood in frames; None: half a period (below)
    freq_dist_len: Union[int, None] = None            # neighbourhood in rows (2D)
    freq_dist_octaves: Union[float, None] = None      # the same in octaves, replacing the rows when positive
    min_prominence: Union[float, None] = None         # a phase's peak must rise this much over the saddle to its
                                                      # neighbour; None: the largest gap of the persistence diagram
    max_num_phases: Union[int, None] = None           # at most this many phases per cluster (the most prominent)
    min_num_phases: Union[int, None] = 1              # at least this many
    period_estimator: Union[str, None] = 'frequency'  # 'frequency': one over the centroid frequency; 'time': the
                                                      # energy-weighted spread in time
    num_periods_smooth: float = 1.0                   # periods in the time neighbourhood (half of it for the
                                                      # topological separators) and in the spline's smoothing window
    density_estimator: Union[str, bool, Callable, None] = None  # projection onto time: 'max', 'rel_mean' or a callable
    norm_func: Union[Callable, None] = np.max         # the projection is divided by this of itself; None (set when
                                                      # `min_prominence` is inferred): kept in SNR units
    aggr_func: Union[Callable, None] = np.max         # aggregation over the components of an aggregated clustering

    infer_params_from_cats: Union[bool, List[str]] = False

    counter: int = 1

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.set_inference_from_cats()
        if 'min_prominence' in self.infer_params_from_cats and self.norm_func is not None:
            if self.norm_func is not np.max:
                raise ValueError("`min_prominence` inferred from the model's `minSNR` is in SNR units: "
                                 "`norm_func` must be None (or np.max, replaced by None)")
            self.norm_func = None  # the projection stays in SNR units, as the inferred threshold
        self.reset()

    def reset(self):
        """The phase numbering restarts at 1 (a new trace)."""
        self.counter = 1

    def set_inference_from_cats(self):
        """`infer_params_from_cats` as the list of parameter names the pipeline fills in."""
        if isinstance(self.infer_params_from_cats, bool):
            if self.infer_params_from_cats:
                self.infer_params_from_cats = ['min_prominence']
            else:
                self.infer_params_from_cats = []

    def update_params(self, cats_object):
        """The frame step and, when inferred, the prominence (the model's `minSNR`, compared with the projection
        in SNR units: `norm_func` is None) from the pipeline."""
        self.dt_sec = cats_object.tf_dt_sec

        if "min_prominence" in self.infer_params_from_cats:
            self.min_prominence = cats_object.minSNR

    def time_projector(self, time_inds, freq_inds, distribution):
        """The cluster's distribution projected onto its frames (`density_estimator`), divided by `norm_func`
        of itself (None: left in the distribution's units); shared by the 1D topological and the spline
        separators."""

        t_min_ind, t_max_ind = np.min(time_inds), np.max(time_inds)
        if self.density_estimator == 'max':
            # 1) saves the scale/magnitude and does not scatter energy unlike sum or mean,
            # 2) gives the brightest spots from t-f domain,
            max_energy = np.zeros(t_max_ind + 1)
            np.maximum.at(max_energy, time_inds, distribution)  # the fastest and most concise way so far
            proj_curve = max_energy[t_min_ind:]

        elif self.density_estimator == 'rel_mean':
            # Relative mean - normalized by the cluster bandwidth (max bandwidth)
            # 1) saves the scale/magnitude and does not scatter energy unlike naive 'sum' or 'mean',
            # 2) unlike 'max', it reduces the influence of narrow-band high-energy parts
            counts = np.bincount(time_inds)
            max_count = np.max(counts)
            proj_curve = np.bincount(time_inds, weights=distribution)
            proj_curve = proj_curve[t_min_ind:] / max_count

        elif callable(self.density_estimator):
            proj_curve = self.density_estimator(time_inds, freq_inds, distribution)
        else:
            raise NotImplementedError(f"Mode {self.density_estimator} is not implemented")

        # Normalizing by local Max value
        if callable(self.norm_func):
            proj_curve /= self.norm_func(proj_curve)

        return proj_curve

    @staticmethod
    def estimate_min_prominence(prominences, max_k=None, min_k=1, ndiff=1):
        prominences = sorted(prominences)  # sort in ascending order

        if max_k is not None:  # min prominence by max number of phases
            if not (not max_k < 0):
                raise ValueError("expected not max_k < 0")
            k_ind = len(prominences) - min(len(prominences), max_k) - 1  # `-1` to index form
            min_prominence = prominences[0] / 2 if k_ind < 0 else np.mean(prominences[k_ind: k_ind + 2])
        else:  # min prominence by biggest gap in persistence diagram
            inds = slice(0, len(prominences) - min_k)  # min number of peaks to be detected
            prominences_diff = np.diff(prominences[inds], n=ndiff)  # take diff
            if len(prominences_diff) > 2:
                max_diff_id = prominences_diff.argmax()  # find big GAP, except for the last INF value
                min_prominence = np.mean(prominences[max_diff_id + ndiff - 1: max_diff_id + 1 + ndiff])
                # mean of two with the biggest difference
            else:
                min_prominence = prominences[0] / 2  # when only 2 peaks in total

        return min_prominence


class TopoPhaseSeparatorBase(PhaseSeparator):
    """The topological separators: with `infer_params_from_cats=True` the prominence and the neighbourhood
    (frames, rows, octaves) come from the model's `minSNR` and cluster distances."""

    def set_inference_from_cats(self):
        if isinstance(self.infer_params_from_cats, bool):
            if self.infer_params_from_cats:
                self.infer_params_from_cats = ['min_prominence', 'time_dist_len', 'freq_dist_len', 'freq_dist_octaves']
            else:
                self.infer_params_from_cats = []

    def update_params(self, cats_object):
        super().update_params(cats_object)

        if 'time_dist_len' in self.infer_params_from_cats:
            self.time_dist_len = cats_object.cluster_distance_t_len

        if 'freq_dist_len' in self.infer_params_from_cats:
            # both transforms resolve the distance in rows and in octaves (-1 when the octaves are unused); the
            # resolved values, not the model's fields of the same name, which hold what the user gave (None)
            resolved = cats_object.resolved
            self.freq_dist_len = resolved.cluster_distance_f_len
            self.freq_dist_octaves = max(resolved.cluster_distance_f_octaves, 0.0)

    def __call__(self, freq, time, values_dict, inds):

        distribution_aggr = aggregate_feature_values(values_dict[self.on_distribution_name], self.aggr_func)

        if self.dt_sec is None:
            freq_inds, time_inds = inds
            t_min_ind, t_max_ind = np.min(time_inds), np.max(time_inds)
            time_index = np.arange(0, t_max_ind - t_min_ind + 1)
            self.dt_sec = (time.max() - time.min()) / (len(time_index) - 1)

        if self.time_dist_len is None:
            period = self.estimate_period(self.period_estimator, freq, time, distribution_aggr)
            time_dist = round(period / 2 * self.num_periods_smooth / self.dt_sec)
        else:
            time_dist = self.time_dist_len

        time_dist = max(1, time_dist)  # at least 1

        return self.phase_separation(freq, time, distribution_aggr, inds, time_dist)

    def phase_separation(self, freq, time, distribution_aggr, inds, time_dist):
        """The phase label of every pixel of the cluster (`inds`), numbered from `counter`; the subclasses."""
        raise NotImplementedError

    _mode: ClassVar[int] = 0  # 2: the box, 1: the projection (the subclasses)

    def _projection_code(self):
        """0 for 'max', 1 for 'rel_mean', None for a projection the fused driver cannot run (a callable)."""
        return None

    def separate_groups(self, groups, values, freq, time):
        """The phase map `(n_maps, Nf, Nt)` of every cluster of every map at once (`_separate_phases`, parallel
        over the maps), the fast path of `NewMapFromClusters`; None when a setting needs the per-cluster path
        (a callable projection, a `norm_func` other than `np.max` or None). `values` are the `(n_maps, n_comp, Nf, Nt)`
        views by name; the distribution read is aggregated over the components with `aggr_func` first, which
        equals the per-cluster aggregation for an elementwise reduction. `counter` ends as after the last trace.
        """
        projection = self._projection_code()
        if projection is None or not (self.norm_func is np.max or self.norm_func is None):
            return None
        values4 = np.asarray(values[self.on_distribution_name])
        D = self.aggr_func(values4, axis=1) if values4.shape[1] > 1 else values4[:, 0]
        D = np.ascontiguousarray(D, dtype=np.float32 if D.dtype == np.float32 else np.float64)
        freq, time = np.asarray(freq, dtype=np.float64), np.asarray(time, dtype=np.float64)
        dt_sec = self.dt_sec if self.dt_sec is not None else (time[-1] - time[0]) / max(len(time) - 1, 1)
        group_starts = np.searchsorted(groups.map_of_group, np.arange(groups.n_maps + 1)).astype(np.int64)
        out = np.zeros(D.shape, dtype=np.int32)
        counters = np.ones(groups.n_maps, dtype=np.int64)
        _separate_phases(D, group_starts, groups.offsets, groups.freq_inds, groups.time_inds, freq, time,
                         float(dt_sec), self._mode, int(self.freq_dist_len or 1), max(float(self.freq_dist_octaves or 0), 0.0),
                         -1 if self.time_dist_len is None else int(self.time_dist_len),
                         0 if 'freq' in str(self.period_estimator).casefold() else 1, float(self.num_periods_smooth),
                         float(self.min_prominence or 0.0), -1 if self.max_num_phases is None else int(self.max_num_phases),
                         int(self.min_num_phases or 1), projection, bool(self.density_estimator) and self._mode == 2,
                         self.norm_func is not None, out, counters)
        # as the per-cluster loop leaves it: the counter of the last map that has clusters
        self.counter = int(counters[groups.map_of_group[-1]]) if groups.n_groups else 1
        return out

    @staticmethod
    def estimate_period(period_estimator, freq, time, distribution_aggr):
        """The cluster's period in seconds: one over its centroid frequency, or its energy-weighted spread in
        time (`period_estimator`)."""
        d_sum = distribution_aggr.sum()
        if 'freq' in period_estimator.casefold():
            f_peak = np.sum(freq * distribution_aggr) / d_sum  # centroid frequency
            time_window_sec = (1 / f_peak)
        else:
            t_peak = np.sum(time * distribution_aggr) / d_sum  # centroid time
            t_var = np.sum((time - t_peak) ** 2 * distribution_aggr) / d_sum
            time_window_sec = np.sqrt(t_var)  # std around centroid time

        return time_window_sec


class TopoPhaseSeparator1D(TopoPhaseSeparatorBase):
    """Phases from the prominent peaks of the cluster's projection onto time (`_tomato` on the one-row curve);
    every peak's basin, from its first frame to its last, is one phase."""
    density_estimator: Union[str, bool, Callable, None] = 'rel_mean'
    _mode: ClassVar[int] = 1

    def _projection_code(self):
        return {'max': 0, 'rel_mean': 1}.get(self.density_estimator) if isinstance(self.density_estimator, str) else None

    def phase_separation(self, freq, time, distribution_aggr, inds, time_dist):
        freq_inds, time_inds = inds

        t_min_ind = np.min(time_inds)
        time_inds_local = time_inds - t_min_ind

        # 1. the projection onto the cluster's frames, a one-row density map
        curve = self.time_projector(time_inds, freq_inds, distribution_aggr)[None, :].astype(np.float64)

        # 2. the prominent peaks of the curve (phases); death 0: a live peak's prominence is its height
        if self.min_prominence:
            min_prominence = float(self.min_prominence)
        else:  # the largest gap of the persistence diagram
            _, _, births, deaths = _tomato(curve, 0, time_dist, 0.0, np.inf, 0.0)
            min_prominence = _min_prominence(births - deaths, -1 if self.max_num_phases is None else
                                             int(self.max_num_phases), int(self.min_num_phases or 1))
        labels, _, _, _ = _tomato(curve, 0, time_dist, 0.0, min_prominence, 0.0)

        # 3. every peak's basin, from its first frame to its last, is one phase
        Phase_ID = np.zeros_like(time_inds)
        for k in range(1, labels.max() + 1):
            frames = np.flatnonzero(labels[0] == k)
            pi_inds = (frames[0] <= time_inds_local) & (time_inds_local <= frames[-1])
            Phase_ID[pi_inds] = self.counter
            self.counter += 1

        return Phase_ID


class TopoPhaseSeparator2D(TopoPhaseSeparatorBase):
    """Phases from the prominent peaks of the cluster's time-frequency box (`_tomato`); `density_estimator=True`
    smooths the box over the neighbourhood first."""
    density_estimator: Union[bool, None] = None  # no smoothing by default
    _mode: ClassVar[int] = 2

    def _projection_code(self):
        return 0  # the box needs no projection

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reset()

        self.density_estimator = self.density_estimator or False  # no smoothing by default
        self.freq_dist_len = kwargs.get('freq_dist_len', None) or 1
        self.freq_dist_octaves = kwargs.get('freq_dist_octaves', None) or 0
        self.freq_dist_octaves = max(0, self.freq_dist_octaves)  # non-negative only

    def phase_separation(self, freq, time, distribution_aggr, inds, time_dist):

        freq_inds, time_inds = inds

        t_min_ind, t_max_ind = np.min(time_inds), np.max(time_inds)
        f_min_ind, f_max_ind = np.min(freq_inds), np.max(freq_inds)
        time_inds_local = time_inds - t_min_ind
        freq_inds_local = freq_inds - f_min_ind

        # 1. Distribution on grid (matrix)
        flen = f_max_ind - f_min_ind + 1
        tlen = t_max_ind - t_min_ind + 1

        Z = np.zeros((flen, tlen), dtype=distribution_aggr.dtype)
        Z[freq_inds_local, time_inds_local] = distribution_aggr

        # 2. the prominent peaks of the box (phases); the box smoothed first when asked
        q_f, oct = int(self.freq_dist_len), float(self.freq_dist_octaves)
        D = _topo_density_estimation(Z, (q_f, time_dist)) if self.density_estimator else Z
        if self.min_prominence:
            min_prominence = float(self.min_prominence)
        else:  # the largest gap of the persistence diagram (a live peak's prominence is infinite)
            _, _, births, deaths = _tomato(D, q_f, time_dist, oct, np.inf, -np.inf)
            min_prominence = _min_prominence(births - deaths, -1, 1)
        PID, _, _, _ = _tomato(D, q_f, time_dist, oct, min_prominence, -np.inf)

        # the phases 1..K of this cluster numbered after the trace's previous ones; a pixel the kernel left out
        # stays 0
        labels = PID[freq_inds_local, time_inds_local]
        Phase_ID = np.where(labels > 0, labels + self.counter - 1, 0).astype(labels.dtype)
        self.counter += int(labels.max()) if labels.size else 0

        return Phase_ID


class SplinePhaseSeparator(PhaseSeparator):
    """Phases from the maxima of a smoothing cubic spline of the cluster's projection onto time (knots one
    smoothing window apart, the window `num_periods_smooth` periods); each maximum's basin, bounded by the
    minimum to its left, is one phase, the short and the weak ones merged into a neighbour (`filter_phases`).
    A maximum's prominence is its rise above that minimum; a first maximum without one rises from the cluster's
    first frame."""
    density_estimator: Union[str, Callable, None] = 'rel_mean'
    min_phase_periods: float = 0.0  # a phase shorter than this many periods is merged into a neighbour

    @staticmethod
    def estimate_period(period_estimator, freq, time, distribution_aggr):

        if 'freq' in period_estimator.casefold():
            # f_peak = np.sum(freq * distribution_aggr) / d_sum  # centroid frequency
            f_peak = freq[distribution_aggr.argmax()]  # peak frequency, does not underestimate due to low-freq coda
            time_window_len = (1 / f_peak)
        else:
            # t_peak = np.sum(time * distribution_aggr) / d_sum  # centroid time
            t_peak = time[distribution_aggr.argmax()]  # peak time, does not overestimate due to long coda
            d_sum = distribution_aggr.sum()
            t_std = np.sum((time - t_peak) ** 2 * distribution_aggr) / d_sum
            time_window_len = np.sqrt(t_std)

        return time_window_len

    @staticmethod
    def filter_phases(bounds, prominence, min_width, min_phases, max_phases, min_prominence):
        if len(prominence) == 0:
            return np.array([[0, np.inf]])
        else:
            if min_prominence is None:
                min_prominence = SplinePhaseSeparator.estimate_min_prominence(prominence,
                                                                              max_k=max_phases,
                                                                              min_k=min_phases,
                                                                              ndiff=1)

            # 1. Filter by time width and prominence
            # Merging rule: Short and not prominent phases are merged to:
            # Right: if it is stronger than the right one
            # Left: otherwise

            intervals = np.stack([bounds[:-1], bounds[1:]], axis=-1)
            widths = np.diff(intervals, axis=-1)
            mask = np.full(len(prominence), True, dtype=bool)
            if len(widths) > 1:
                for i, (wi, pi) in enumerate(zip(widths, prominence)):
                    if (wi < min_width) or (pi < min_prominence):
                        within_len = (i < len(mask) - 1)
                        if (i == 0) or (within_len and (pi > prominence[i + 1])):
                            mask[i + 1] = False
                        else:
                            mask[i] = False

            bounds = intervals[mask, 0]
            prominence = prominence[mask]

            # 2. Get 'N' most prominent
            # Merging rule: Weak are merged to the left ones as "energy decreases with time"
            # Assumption: a weaker part cannot arrive before the stronger part, only after.
            # Therefore, the weak small phases are assigned to the preceding stronger phase.
            if max_phases is not None:
                prominent_phases = np.argsort(prominence)[::-1][:max_phases]  # get 'N' most prominent
                bounds = np.sort(bounds[prominent_phases])

            # 3. Add 'start' and 'end' bounds
            bounds = np.r_[0, bounds[1:], np.inf]

            return np.stack([bounds[:-1], bounds[1:]], axis=-1)

    def __call__(self, freq, time, values_dict, inds):

        freq_inds, time_inds = inds
        distribution_aggr = aggregate_feature_values(values_dict[self.on_distribution_name],
                                                     self.aggr_func)

        t_min_ind, t_max_ind = np.min(time_inds), np.max(time_inds)
        time_index = np.arange(0, t_max_ind - t_min_ind + 1)

        if self.dt_sec is None:
            self.dt_sec = (time.max() - time.min()) / (len(time_index) - 1)

        k = 3  # cubic spline (we use 3rd derivatives, k_min = 3)

        if len(time_index) < k + 2:  # 5 points min for spline
            Phase_ID = np.full_like(time_inds, self.counter)
            self.counter += 1
            return Phase_ID

        else:
            # 1. Characteristic curve / projection onto time
            projected_curve = self.time_projector(time_inds, freq_inds, distribution_aggr)

            # 2. Smoothed BSpline

            # 2.1 Smmothing window
            # Smoothing window is proportional to centroid cluster frequency (quasi-monochromatic event)
            # Smoothing is to suppress noise oscillations shorter than the event period
            # Phases inside one cluster are assumed to have similar frequency

            period_sec = self.estimate_period(self.period_estimator, freq, time, distribution_aggr)
            time_window_len = period_sec * self.num_periods_smooth / self.dt_sec

            if time_window_len > time_index[-1] / 2:
                time_window_len = time_index[-1] / 2

            # 2.2 Spline knots
            # Position of Spline knots is proportional to centroid frequency (main period)
            # it will smooth out high-freq noise
            # Note: min 3 points for the cluster (min, mid, max)
            if time_window_len > 0:
                knots = np.r_[[time_index[0]] * (k + 1),
                              np.arange(time_window_len, time_index[-1], time_window_len),
                              [time_index[-1]] * (k + 1)]  # get all knots, at least 3 points in the cluster
                knots = knots.astype(float)
                # 'knots' have at least (min, mid, max)

                # 2.3 Spline fit
                try:
                    spline = interpolate.make_lsq_spline(time_index, projected_curve, t=knots, k=k)  # LSQ spline
                except ValueError:  # knots the least-squares fit cannot use (too few points between them)
                    spline = interpolate.make_interp_spline(time_index, projected_curve, k=k)  # Normal spline
            else:
                spline = interpolate.make_interp_spline(time_index, projected_curve, k=k)  # Normal spline

            # 3. Getting Phases intervals
            interp = interpolate.PPoly.from_spline(spline)  # Make piecewise-polynomial to have `roots` methods

            # 3.1 Derivatives roots
            der1_interp = interp.derivative(1)
            der2_interp = interp.derivative(2)

            zeros1 = der1_interp.roots()

            # 3.2 Filter roots for increasing parts only
            sign12 = der2_interp(zeros1)
            maxs = zeros1[(sign12 < 0)]  # maximums (peaks)
            mins = zeros1[(sign12 > 0)]  # minimums (valleys)

            peaks = np.sort(maxs)  # reference points
            bounds = []

            # 3.3 Compose list of phases bounds
            for i, p in enumerate(peaks):
                zp = mins[mins <= p]  # potential borders
                zp = zp.max() if len(zp) else None

                if (zp is not None) and (zp not in bounds):
                    zb = zp
                elif i == 0:  # no minimum before the first peak: the cluster's first frame is its base
                    zb = time_index[0]
                else:  # average with previous if no mininum to the left
                    zb = (p + peaks[i - 1]) / 2

                bounds.append(zb)
            bounds = np.array(bounds)

            # 3.4 Filter bounds (peaks) by prominence and merge to the biggest neighbour
            prominence = spline(peaks) - spline(bounds)  # prominence of peaks
            bounds = np.r_[0, bounds[1:], time_index[-1]]
            min_width_len = period_sec * self.min_phase_periods / self.dt_sec

            intervals = self.filter_phases(bounds, prominence, min_width_len,
                                           self.min_num_phases, self.max_num_phases,
                                           self.min_prominence)

            intervals += t_min_ind

            # 4. Labeling intervals
            Phase_ID = np.zeros_like(time_inds)

            for p1, p2 in intervals:
                pi_inds = (p1 <= time_inds) & (time_inds < p2)
                Phase_ID[pi_inds] = self.counter
                self.counter += 1

            return Phase_ID


def event_id_recorder(freq, time, values_dict, inds):
    return {'Event_ID': values_dict['spectrogram_event_ID'].flat[0]}
