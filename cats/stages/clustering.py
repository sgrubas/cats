"""
    Functions for clustering trimmed spectrograms (in Time-Frequency or Space-Time-Frequency domain).
"""

import ast
import inspect
import numpy as np
import numba as nb
from cats.common.arrays import ReshapeArraysDecorator, replace_int_by_list, give_trace_dim_names
from cats.stages.attributes import ClusterGroups, resolve_attribute_kernels, zero_cluster_ids
from scipy import stats
import pandas as pd
from collections import ChainMap, defaultdict
from typing import List, Dict, Callable, Union, Tuple

# ------------------- CLUSTERING ------------------- #


def Clustering(T_mask, /, q, s, freq_octaves):
    """
        Performs clustering [Note 1] of trimmed spectrograms via Connected-Component labeling [Ch 7.7 P 152, 1; 2].
        Algorithm based on method "one component at a time" via graph traversal using Depth-First Search [3, 4, 5][Note 2].
        Works analogous to `scipy.ndimage.label`, but also:
            1. Supports arbitrary neighbourhood pixel distances `q` > 1 (see below for `q`).
            2. Supports log2 neighbourhood pixel distances for frequency (see below for `freq_octaves`).
            3. Filters out labeled clusters smaller than `s` (see below for `s`).
        This function is a wrapper for `_ClusteringN2D` and `_ClusteringN3D` functions.

        Arguments:
            T_mask : np.ndarray (M, Nf, Nt) or (M, Nc, Nf, Nt) :
                  Trimmed binary mask where nonzero elements will be labelled.
                  `M` is number of spectrograms, `Nc` is number of traces, `Nf` is frequency axis, `Nt` is time axis.

            q : tuple[int, int] / tuple[int, int, int] : neighborhood distance for clustering
                `(q_f, q_t)` or `(q_c, q_f, q_t)`, where q_c` for traces, `q_f` for frequency, `q_t` for time.
                If `len(q) = 2` then 2D clustering in "Frequency x Time" is used, `SNR.shape = (M, Nf, Nt)`
                If `len(q) = 3` then 3D clustering in "Trace x Frequency x Time" is used, `SNR.shape = (M, Nc, Nf, Nt)`

            s : tuple[int, int] / tuple[int, int, int] : minimum cluster sizes `(s_f, s_t)` or `(s_c, s_f, s_t)`.
                `s_c` for traces, `s_f` for frequency, `s_t` for time.

            freq_octaves : tuple[float, float] : the frequency size and distance in octaves (log2 of the row index
                           ratio), in the order (cluster_size_f_octaves, cluster_distance_f_octaves); a negative
                           value is unused. A positive size is required together with `s_f` (a cluster must span
                           both); a positive distance replaces `q_f` (the neighbourhood in rows follows the octaves).

        Returns:
            C : np.ndarray (M, Nf, Nt) or (M, Nc, Nf, Nt) : Array of clustered/labeled pixels.

        Notes:
            1. We call this "clustering" because:
                1.1. It labels clusters of energy outliers in time-frequency domain. Energy criterion was used on the
                     previous stage where spectrogram has been trimmed and classified into "outliers" and "noise".
                1.2. This clustering/labeling algorithm is very similar to DBSCAN [6] but works on image pixels
                     like Region Growing [Ch 7.5 P 148, 1] or Connected-Component labeling [Ch 7.7 P 152, 1; 2],
                     and in time-frequency domain.
                1.3. Filters out clusters that small in size in time-frequency domain.
            2. The graph traversal is a stack-based one [3, 5], not the recursive depth-first search [3, 4], over the
               runs of the mask along time rather than its pixels (`_label_clusters`): the order of visits differs,
               the labels do not.

        References:
            1. Acharya, T., & Ray, A. K. (2005). Image processing: principles and applications. John Wiley & Sons.
            2. https://en.wikipedia.org/wiki/Connected-component_labeling
            3. Kleinberg, J., & Tardos, E. (2006). Algorithm design. Pearson Education India.
            4. https://en.wikipedia.org/wiki/Depth-first_search
            5. https://11011110.github.io/blog/2013/12/17/stack-based-graph-traversal.html
            6. Ester, M., Kriegel, H. P., Sander, J., & Xu, X. (1996, August). A density-based algorithm for discovering
               clusters in large spatial databases with noise. In kdd (Vol. 96, No. 34, pp. 226-231).
    """

    dim = len(q)
    if not (dim == len(s)):
        raise ValueError("expected dim == len(s)")

    if dim == 2:  # 2D clustering (single-trace)
        res = _ClusteringN2D(T_mask, q, s, freq_octaves)
    else:  # 3D clustering (multi-trace)
        res = _ClusteringN3D(T_mask, q, s, freq_octaves)

    return res


IND_ND = lambda n: f'UniTuple(i8, {n})'


@nb.njit(["Tuple((i8[:], i4[:], i4[:], i4[:]))(b1[:, :, :], i8)",
          "Tuple((i8[:], i4[:], i4[:], i4[:]))(f4[:, :, :], i8)",
          "Tuple((i8[:], i4[:], i4[:], i4[:]))(f8[:, :, :], i8)"], cache=True)
def _mask_runs(T_mask, q_t):
    """Runs of the mask `(Nc, Nf, Nt)` along time: the nonzero pixels of one row (trace, frequency) no more than
    `q_t` frames apart, in the scan order of the pixels.

    Returns `row_start (Nc * Nf + 1,)`, so that the runs of row `k * Nf + i` are `row_start[row]:row_start[row + 1]`,
    and the row, the first and the last frame of every run."""
    Nc, Nf, Nt = T_mask.shape
    row_start = np.zeros(Nc * Nf + 1, dtype=np.int64)
    for k in range(Nc):
        for i in range(Nf):
            count, previous = 0, -1
            for j in range(Nt):
                if T_mask[k, i, j]:
                    if previous < 0 or j - previous > q_t:
                        count += 1
                    previous = j
            row = k * Nf + i
            row_start[row + 1] = row_start[row] + count

    n_runs = row_start[-1]
    run_row = np.empty(n_runs, dtype=np.int32)
    run_first, run_last = np.empty(n_runs, dtype=np.int32), np.empty(n_runs, dtype=np.int32)
    for k in range(Nc):
        for i in range(Nf):
            row = k * Nf + i
            if row_start[row] == row_start[row + 1]:
                continue
            u, previous = row_start[row] - 1, -1
            for j in range(Nt):
                if T_mask[k, i, j]:
                    if previous < 0 or j - previous > q_t:
                        u += 1
                        run_row[u], run_first[u] = row, j
                    run_last[u] = previous = j
    return row_start, run_row, run_first, run_last


@nb.njit([f"void(i4[:, :, :], b1[:, :, :], {IND_ND(3)}, {IND_ND(3)}, UniTuple(f8, 2))",
          f"void(i4[:, :, :], f4[:, :, :], {IND_ND(3)}, {IND_ND(3)}, UniTuple(f8, 2))",
          f"void(i4[:, :, :], f8[:, :, :], {IND_ND(3)}, {IND_ND(3)}, UniTuple(f8, 2))"], cache=True)
def _label_clusters(C, T_mask, q, s, freq_octaves):
    """Writes the cluster labels of the mask `T_mask (Nc, Nf, Nt)` into `C`, clusters smaller than `s` as 0.

    The component of a pixel is found by a stack-based graph traversal over the runs of the mask (`_mask_runs`)
    instead of its pixels: the pixels of a run are connected to each other, and two runs of neighbouring rows are
    connected exactly when one starts no more than `q_t` frames after the end of the other, since inside a run no
    gap exceeds `q_t`. The seeds follow the scan order, so the labels equal those of the traversal over pixels."""
    q_c, q_f, q_t = q
    s_c, s_f, s_t = s
    freq_width_octaves, freq_distance_octaves = freq_octaves
    Nc, Nf, Nt = T_mask.shape

    row_start, run_row, run_first, run_last = _mask_runs(T_mask, q_t)
    n_runs = len(run_row)
    run_label = np.zeros(n_runs, dtype=np.int32)
    stack = np.empty(n_runs, dtype=np.int64)
    trace_seen = np.zeros(Nc, dtype=np.int64)  # the last component that has reached the trace
    new_label = np.zeros(n_runs + 1, dtype=np.int32)  # component -> cluster ID, 0 for the ones filtered out

    component = cluster_id = 0
    for seed in range(n_runs):
        if run_label[seed] > 0:
            continue
        component += 1
        run_label[seed] = component
        stack[0], size = seed, 1
        f1, f2, t1, t2, n_traces = Nf, -1, Nt, -1, 0

        while size > 0:
            size -= 1
            u = stack[size]
            k, i = divmod(run_row[u], Nf)
            f1, f2 = min(f1, i), max(f2, i)
            t1, t2 = min(t1, run_first[u]), max(t2, run_last[u])
            if trace_seen[k] != component:
                trace_seen[k] = component
                n_traces += 1

            # the lookout window over the rows
            if freq_distance_octaves > 0.0:  # log2 step for frequency
                i1 = min(i - 1, round(i * 2 ** (-freq_distance_octaves)))  # octave is power of 2
                i2 = max(i + 1, round(i * 2 ** freq_distance_octaves)) + 1  # octave is power of 2
            else:  # normal linear step
                i1, i2 = i - q_f, i + q_f + 1
            i1, i2 = max(i1, 0), min(i2, Nf)

            j1, j2 = run_first[u] - q_t, run_last[u] + q_t
            for lk in range(max(k - q_c, 0), min(k + q_c + 1, Nc)):
                for row in range(lk * Nf + i1, lk * Nf + i2):
                    v, v2 = row_start[row], row_start[row + 1]
                    top = v2
                    while v < top:  # binary search: the first run of the row that ends at `j1` or later
                        middle = (v + top) // 2
                        if run_last[middle] < j1:
                            v = middle + 1
                        else:
                            top = middle
                    while v < v2 and run_first[v] <= j2:
                        if run_label[v] == 0:
                            run_label[v] = component  # labelled when pushed: every run is visited once
                            stack[size] = v
                            size += 1
                        v += 1

        # both the octave and the row width are required (a negative octave width always passes); the row index
        # stands for the frequency, 1e-8 keeps the DC row out of the logarithm
        wide = np.log2((f2 + 1) / (f1 + 1e-8)) >= freq_width_octaves and f2 - f1 + 1 >= s_f
        if wide and t2 - t1 + 1 >= s_t and n_traces >= s_c:
            cluster_id += 1  # IMPORTANT as ClusterCatalogs rely on the order (1, ..., N)
            new_label[component] = cluster_id

    C[:] = 0
    for u in range(n_runs):
        label = new_label[run_label[u]]
        if label > 0:
            k, i = divmod(run_row[u], Nf)
            for j in range(run_first[u], run_last[u] + 1):
                if T_mask[k, i, j]:
                    C[k, i, j] = label


@ReshapeArraysDecorator(dim=3, input_num=1, methodfunc=False, output_num=2, first_shape=True)
@nb.njit([f"i4[:, :, :](b1[:, :, :], {IND_ND(2)}, {IND_ND(2)}, UniTuple(f8, 2))",
          f"i4[:, :, :](f4[:, :, :], {IND_ND(2)}, {IND_ND(2)}, UniTuple(f8, 2))",
          f"i4[:, :, :](f8[:, :, :], {IND_ND(2)}, {IND_ND(2)}, UniTuple(f8, 2))"],
         parallel=True, cache=True)
def _ClusteringN2D(T_mask, q, s, freq_octaves):
    """Cluster labels of every single-trace mask of `T_mask (M, Nf, Nt)`, in parallel over the masks."""
    C = np.empty(T_mask.shape, dtype=np.int32)
    q3, s3 = (0, q[0], q[1]), (1, s[0], s[1])  # one trace
    for i in nb.prange(T_mask.shape[0]):
        _label_clusters(C[i:i + 1], T_mask[i:i + 1], q3, s3, freq_octaves)
    return C


@ReshapeArraysDecorator(dim=4, input_num=1, methodfunc=False, output_num=1, first_shape=True)
@nb.njit(f"i4[:, :, :, :](b1[:, :, :, :], {IND_ND(3)}, {IND_ND(3)}, UniTuple(f8, 2))", parallel=True, cache=True)
def _ClusteringN3D(T_mask, q, s, freq_octaves):
    """Cluster labels of every multi-trace mask of `T_mask (M, Nc, Nf, Nt)`, in parallel over the masks."""
    C = np.empty(T_mask.shape, dtype=np.int32)
    for i in nb.prange(T_mask.shape[0]):
        _label_clusters(C[i], T_mask[i], q, s, freq_octaves)
    return C


# ---------------- Cluster catalogs ---------------- #

# TODO:
#  - parallelize 'calculate_cluster_features' with 'numba'? (seems not feasible due to 'funcs' and 'dicts' types)
#  - implement ClusterCatalogs for 3D, when `multitrace=True`? (is it useful?)

def _step_kwargs(func, time):
    """`{'time_step': step}` for a per-cluster function that takes the time axis step (`default_attributes`: the
    half-frame extension of the bounding box), `{}` otherwise."""
    try:
        takes = "time_step" in inspect.signature(func).parameters
    except (TypeError, ValueError):
        takes = False
    return {"time_step": float(time[1] - time[0])} if takes and len(time) > 1 else {}


def calculate_cluster_features(values_dict: Dict[str, np.ndarray],
                               labels: np.ndarray,
                               funcs: List[Callable],
                               freq: np.ndarray,
                               time: np.ndarray,
                               id_name: str) -> Dict[str, List[float]]:

    """The feature functions applied to every cluster of the label map `labels (Nf, Nt)`; returns the catalog as a
    dictionary of columns."""
    index = range(1, labels.max() + 1)
    catalog = defaultdict(list)

    for cid in index:
        # Find elements for cluster index == 'cid'

        # Get time and freq indexes
        freq_inds, time_inds = sep_inds = np.nonzero(labels == cid)  # always 2D !
        nonzero_num = len(freq_inds)

        if nonzero_num > 0:  # skip non-existing indexes
            f = freq[freq_inds]  # exact time values
            t = time[time_inds]  # exact freq values

            # Slice feature distributions
            vals_slices_dict = {}
            for name, val in values_dict.items():
                val_shape = val.shape[:-2]  # the last 2 dims are (freq, time)

                if len(val_shape) > 0:  # handles arrays in case of aggregated clustering
                    val_new = np.zeros(val_shape + (len(freq_inds),), dtype=val.dtype)
                    for val_ind in np.ndindex(*val_shape):
                        val_new[val_ind] = val[val_ind][sep_inds]
                else:
                    val_new = val[sep_inds]

                vals_slices_dict[name] = val_new

            # Iterate over feature funcs on feature distributions
            res_dicts = [func(f, t, vals_slices_dict, sep_inds, **_step_kwargs(func, time)) for func in funcs]

            # Compose single long dict (must be unique keys / feature names, else it picks the first occurred)
            func_res_dict = ChainMap(*res_dicts)

            # Make 'dict of lists of vals' from 'dict of vals'
            catalog[id_name].append(cid)
            for name, vals in func_res_dict.items():
                catalog[name].append(vals)

    return catalog


def ClusterCatalogs(values_dict: Dict[str, np.ndarray],
                    CID: np.ndarray,
                    freq: np.ndarray,
                    time: np.ndarray,
                    feature_funcs: List[Callable] = None,
                    attribute_kernels: List[Callable] = None,
                    mask: np.ndarray = None,
                    aggr_clustering_axis: Union[int, Tuple[int], None] = None,
                    frequency_unit: str = 'Hz',
                    time_unit: str = 'sec',
                    trace_dim_names: List[str] = None,
                    id_name: str = 'Cluster_ID') -> pd.DataFrame:
    """
        Calculates statistics/features of cluster in each trace

        Clusters are grouped once by `attributes.ClusterGroups` (one parallel sweep over the maps)
        and the attribute kernels run batched over all clusters; legacy per-cluster functions in
        `feature_funcs` run through `attributes.PerClusterFunction` on the same groups.

        Arguments:
             values_dict : dict[str, np.ndarray (..., Nf, Nt)] : array of values (PSD, SNR, ...)
             CID : np.ndarray (..., Nf, Nt) : array cluster ID values
             freq : np.ndarray (Nf,) : array of frequencies
             time : np.ndarray (Nt,) : array of time samples
             feature_funcs : list[callable] : Funcs of signature
                         `func(freq, time, values_dict, inds) -> dict[str, float]`,
                         where `freq`, `time`, `values` are 1D arrays, `inds = [freq_inds, time_inds]`.
                         Must return dict with the calculated features. `default_attributes` and
                         `event_id_recorder` entries run as batched kernels.
             attribute_kernels : list[AttributeKernel] : batched kernels (`attributes` module), run
                         before `feature_funcs`; with neither given, `default_attribute_kernels()`.
             mask : np.ndarray (..., Nf, Nt) bool | None : trim mask; distributions with its shape are
                         multiplied by it at the cluster pixels (no full-size product is formed)
             aggr_clustering_axis : int | tuple[int] : axis for aggregated clustering
             frequency_unit : str : unit name for adding suffix to column names in Catalog DataFrame
             time_unit : str : unit name for adding suffix to column names in Catalog DataFrame
             trace_dim_names : list[str] : names of trace dimensions for DataFrame MultiIndex
             id_name : str : name of the column with cluster IDs (default: 'Cluster_ID')

        Returns:
            Catalogs: pd.DataFrame : dataframe with calculated features for each trace and cluster
    """
    kernel_groups = resolve_attribute_kernels(feature_funcs, attribute_kernels)

    if not (all([val.shape[-2:] == CID.shape[-2:] for val in values_dict.values()])):
        raise ValueError("Key time-freq dimensions (last two) must coincide with CID array for all 'values_dict'")

    trace_shape = CID.shape[:-2]
    ndim = len(trace_shape)

    trace_dim_names = give_trace_dim_names(ndim, aggr_clustering_axis, trace_dim_names)

    groups = ClusterGroups(CID, aggr_clustering_axis)  # without clusters: a catalog of no rows, with every column
    freq = np.ascontiguousarray(freq, dtype=np.float64)
    time = np.ascontiguousarray(time, dtype=np.float64)
    values = {name: groups.view(val, name) for name, val in values_dict.items()}
    masks = {name: groups.view(mask) if (mask is not None and val.shape == mask.shape) else None
             for name, val in values_dict.items()}
    outputs = [[(kernel, kernel(groups, freq, time, values, masks)) for kernel in group] for group in kernel_groups]

    # legacy column semantics (ChainMap over the feature functions): the last function's columns
    # come first, the first function's values win on a duplicated name; `attribute_kernels` (the
    # first group when given) keep their place in front
    first = {}
    for group in outputs:
        for kernel, out in group:
            for name, column in _kernel_columns(kernel, out):
                first.setdefault(name, column)
    columns = {id_name: groups.cluster_id.astype(np.int64)}
    ordered = ([outputs[0]] + outputs[:0:-1]) if attribute_kernels else outputs[::-1]
    for group in ordered:
        for kernel, out in group:
            for name, _ in _kernel_columns(kernel, out):
                columns.setdefault(name, first[name])
    for name, index in zip(trace_dim_names, groups.trace_index):
        columns[name] = index

    catalogs = pd.DataFrame(columns)  # Unified DataFrame for all traces
    if trace_dim_names:
        catalogs.set_index(trace_dim_names, inplace=True)  # Create (Multi)Index for proper indexing over traces

    # append unit suffixes to appropriate feature names
    apply_units(catalogs, frequency_unit=frequency_unit, time_unit=time_unit)

    # sort columns order
    sorted_cols = sort_feature_names(catalogs.columns)
    catalogs = catalogs[sorted_cols]

    return catalogs


def _kernel_columns(kernel, out):
    """`(name, column)` pairs of a kernel output: a dict of lists, or an array with the kernel's `columns`."""
    if isinstance(out, dict):
        return list(out.items())
    dtypes = getattr(kernel, "column_dtypes", {})
    return [(name, out[:, j].astype(dtypes[name]) if name in dtypes else out[:, j])
            for j, name in enumerate(kernel.columns[:out.shape[1]])]


def apply_units(catalog, frequency_unit='Hz', time_unit='sec'):
    """Appends the unit suffix to the catalog's time and frequency columns, in place: from the unit the kernels
    declare for the column (`attributes.column_units`: `sec` gets `_sec`, `Hz` gets `_Hz`, any other unit none),
    or, for a column no kernel declares (a legacy per-cluster function), from its name when it contains `time`
    or `frequency` but not both."""
    from cats.stages.attributes import column_units
    declared = column_units(catalog.columns)
    suffix_of_unit = {"sec": time_unit, "Hz": frequency_unit}
    suffix_of_name = {"time": time_unit, "frequency": frequency_unit}
    renames = {}
    for column in catalog.columns:
        if column in declared:
            suffix = suffix_of_unit.get(declared[column])
        else:
            hits = [word for word in suffix_of_name if word in column.casefold()]
            suffix = suffix_of_name[hits[0]] if len(hits) == 1 else None
        if suffix and not column.endswith("_" + suffix):
            renames[column] = f"{column}_{suffix}"
    catalog.rename(columns=renames, inplace=True)


def sort_feature_names(cols):
    """Catalog column order: identifiers, then columns with 'time', then 'frequency', then the rest."""
    sorted_cols = ["Event_ID", "Cluster_ID"]
    seen = set(sorted_cols)
    for keyword in ("time", "frequency", ""):
        for ci in cols:
            if keyword in ci.casefold() and ci not in seen:
                sorted_cols.append(ci)
                seen.add(ci)
    return sorted_cols


CATALOG_QUERY_FUNCTIONS = ("abs", "sqrt", "log", "log10", "exp")  # what `DataFrame.eval` computes for the filter
_QUERY_GRAMMAR = ("column names, numbers, strings, comparisons, and/or/not, & | ~, arithmetic, parentheses and the "
                  "functions " + ", ".join(CATALOG_QUERY_FUNCTIONS))
_QUERY_NODES = (ast.Expression, ast.Load, ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.Compare,
                ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd, ast.Invert, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow,
                ast.Mod, ast.FloorDiv, ast.BitAnd, ast.BitOr, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)


def check_catalog_query(expression, columns=None):
    """Checks a `cluster_catalogs_filter` string against the grammar the catalog filter accepts:
    column names (of `columns` when given, else any name), numbers, strings and booleans, comparisons,
    `and`/`or`/`not`, `&`, `|`, `~`, arithmetic, parentheses and calls of `CATALOG_QUERY_FUNCTIONS` with positional
    arguments. Anything else (attributes, subscripts, other calls, lambdas, comprehensions, `@names`) raises
    `ValueError` naming the construct and its column, so a model file cannot carry an expression that does more
    than compare columns; `DataFrame.eval` then evaluates the string as before."""
    if not isinstance(expression, str):
        raise TypeError(f"cluster_catalogs_filter must be a string or a callable, got {type(expression).__name__}")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise ValueError(f"cluster_catalogs_filter {expression!r}: {error.msg} at column {error.offset}; the filter "
                         f"takes {_QUERY_GRAMMAR}") from None
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    for call in calls:
        name = call.func.id if isinstance(call.func, ast.Name) else None
        if name not in CATALOG_QUERY_FUNCTIONS or call.keywords:
            raise ValueError(f"cluster_catalogs_filter {expression!r}: the call of {name or 'an expression'!r} at column "
                             f"{call.col_offset + 1} is not allowed; the functions are {', '.join(CATALOG_QUERY_FUNCTIONS)}")
    function_names = {id(call.func) for call in calls}
    for node in ast.walk(tree):
        if isinstance(node, _QUERY_NODES) or isinstance(node, ast.Call) or id(node) in function_names:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool, str)):
            continue
        if isinstance(node, ast.Name):
            if columns is None or node.id in columns:
                continue
            raise ValueError(f"cluster_catalogs_filter {expression!r}: {node.id!r} at column {node.col_offset + 1} is not "
                             f"a catalog column; the columns are {list(columns)}")
        offset = getattr(node, "col_offset", None)
        where = f" at column {offset + 1}" if offset is not None else ""
        raise ValueError(f"cluster_catalogs_filter {expression!r}: {type(node).__name__}{where} is not allowed; the "
                         f"filter takes {_QUERY_GRAMMAR}")


def catalog_query_mask(catalog, expression):
    """The boolean mask of the catalog's rows for a filter string: `check_catalog_query` with the catalog's columns
    and index names, then `DataFrame.eval`."""
    names = list(catalog.columns) + [name for name in catalog.index.names if name]
    check_catalog_query(expression, columns=names)
    return np.asarray(catalog.eval(expression), dtype=bool)


def index_cluster_catalog(catalog, ind):
    """The catalog rows of the trace `ind`, a DataFrame even for one row and empty for an absent trace."""
    if isinstance(catalog.index, pd.MultiIndex):
        catalog_ind = replace_int_by_list(ind)  # to ensure that slicing always returns DataFrame (not Series)
    else:
        catalog_ind = ind if isinstance(ind, int) else (ind[0] if len(ind) else 0)  # () : a one-dimensional record
        catalog_ind = replace_int_by_list(catalog_ind)

    try:
        catalog_slice = catalog.loc[catalog_ind, :]  # last slice for columns
    except KeyError:  # if such trace index is absent --> empty data frame
        catalog_slice = pd.DataFrame(columns=catalog.columns,
                                     index=pd.MultiIndex.from_tuples([],
                                                                     names=catalog.index.names))
    return catalog_slice


def concatenate_cluster_catalogs(catalog1: pd.DataFrame,
                                 catalog2: pd.DataFrame,
                                 id_cols: List[str],
                                 t0: float):
    """`catalog2` (the appended chunk's catalog) after `catalog1`: its absolute-time columns
    (`attributes.absolute_time_columns`: the kernels' declared times and the projection's interval bounds)
    shifted by `t0`, its `id_cols` offset by the largest id of the same trace in `catalog1`; an empty catalog
    gives the other one, shifted when it is the appended one (a chunk without clusters)."""
    from cats.stages.attributes import absolute_time_columns
    id_cols = id_cols or ["Cluster_ID"]
    if catalog2 is None or len(catalog2) == 0:
        return catalog1
    catalog2 = catalog2.copy()
    catalog2[absolute_time_columns(catalog2.columns)] += t0
    if catalog1 is None or len(catalog1) == 0:
        return catalog2
    for id_col in id_cols:
        # the largest id of every trace in `catalog1`, aligned on the index (NaN for a trace with no cluster there)
        catalog2[f"{id_col}_2"] = catalog1[id_col].groupby(catalog1.index.names).max()
        catalog2[id_col] += catalog2.pop(f"{id_col}_2").fillna(0).astype(int)
    catalog_new = pd.concat([catalog1, catalog2])
    catalog_new.sort_index(inplace=True)
    return catalog_new


def update_cluster_ID_by_catalog(cluster_ID, catalog, keep_catalog_rows, id_name=None):
    """Removes the clusters of the catalog rows not kept from `cluster_ID` in place, in one
    parallel pass over the maps (`attributes.zero_cluster_ids`)."""
    id_name = id_name or "Cluster_ID"
    bad_catalog = catalog[~keep_catalog_rows]
    if len(bad_catalog) == 0:
        return
    trace_shape = cluster_ID.shape[:-2]
    if isinstance(bad_catalog.index, pd.MultiIndex):
        index = bad_catalog.index.to_frame(index=False).to_numpy()
    else:
        index = bad_catalog.index.to_numpy().reshape(-1, 1)
    map_index = np.ravel_multi_index(tuple(index.T.astype(np.int64)), trace_shape) if trace_shape else \
        np.zeros(len(bad_catalog), np.int64)
    zero_cluster_ids(cluster_ID, map_index, bad_catalog[id_name].to_numpy())


# ---------------- Feature/Attribute functions ---------------- #

def aggregate_feature_values(values, aggr_func):
    """ Convenience function """
    aggr_axes = tuple(range(values.ndim - 1))
    return aggr_func(values, axis=aggr_axes) if values.ndim > 1 else values


def _bounding_box_legacy(freq, time, inds, time_step):
    """The box entries of the legacy attributes: the time span extended by half a frame step on each side
    (`time_step` when the caller passes the axis step, `PerClusterFunction` and `calculate_cluster_features`, else
    the step of the cluster's own frames; a one-frame cluster without the step keeps the older
    `t / (t_ind + 1) * 0.5` approximation of it), the frequency span without extension (a half-pixel extension
    worked badly on the CWT's log scale), the pixel count and the box density."""
    f_inds, t_inds = inds
    N = len(freq)

    t_min_id, t_max_id = np.argmin(time), np.argmax(time)
    t_min, t_max = time[t_min_id], time[t_max_id]
    frames = np.unique(time)
    if time_step is not None:
        half_step = 0.5 * time_step
    else:
        half_step = 0.5 * np.min(np.diff(frames)) if len(frames) > 1 else t_min / (t_inds[t_min_id] + 1) * 0.5
    t_min -= half_step
    t_max += half_step
    f_min, f_max = np.min(freq), np.max(freq)

    output = {"Time_start": t_min,
              "Time_end": t_max,
              "Time_duration": t_max - t_min,

              "Frequency_start": f_min,
              "Frequency_end": f_max,
              "Frequency_bandwidth": f_max - f_min,
              "Frequency_bandwidth_octaves": np.log2((f_max + 1e-8) / (f_min + 1e-8))
              }  # avoid div by zero

    t_ind_min, t_ind_max = t_inds.min(), t_inds.max()
    f_ind_min, f_ind_max = f_inds.min(), f_inds.max()
    area = (t_ind_max - t_ind_min + 1) * (f_ind_max - f_ind_min + 1)  # +1 to allow single pixel
    output['Nonzero_Bins'] = N  # number of non-zero pixels
    output['Box_Density'] = N / area  # filled pixel / bounding box area
    return output


def _energy_statistics(name, energy, N):
    """The sum, mean, peak, standard deviation, skewness, kurtosis, spectral flatness and Shannon entropy of the
    cluster's `N` values (the normalised entropy was less separable)."""
    peak_id = np.argmax(energy)
    sum_en = np.sum(energy)
    mean_en = sum_en / len(energy)
    return {f"{name}_sum": sum_en,
            f"{name}_mean": mean_en,
            f"{name}_peak": energy[peak_id],
            f"{name}_std": np.sqrt(np.sum((energy - mean_en) ** 2) / (N - 1)) if N > 1 else 0.0,
            f"{name}_skewness": stats.skew(energy, bias=False),
            f"{name}_kurtosis": stats.kurtosis(energy, fisher=True, bias=False),
            f"{name}_flatness": stats.gmean(energy) / mean_en,
            f"{name}_entropy": stats.entropy(energy, base=None)}


def _marginal_statistics(name, energy, t_inds, f_inds):
    """The Shannon entropy and the flatness of the cluster's values marginalised over time and over frequency
    (the marginals as distributions over the occupied frames and rows)."""
    output = {}
    for axis, inds in (("Time", t_inds), ("Frequency", f_inds)):
        pdf = np.bincount(inds - np.min(inds), weights=energy)
        pdf = pdf[pdf > 0]
        pdf /= np.sum(pdf)
        output[f"{axis}_{name}_entropy"] = stats.entropy(pdf, base=None)
        output[f"{axis}_{name}_flatness"] = stats.gmean(pdf) / np.mean(pdf)
    return output


def _moment_statistics(name, freq, time, energy, inds):
    """The central moments of the cluster's values up to order four (`central_moments`): the centroids, standard
    deviations, skewness and kurtosis over frequency and over time, and the time-frequency covariance."""
    EPS = 1e-8
    moments = central_moments(freq, time, energy, inds, order=4, interpretable_only=True)
    f_std = np.sqrt(moments[2, 0])
    t_std = np.sqrt(moments[0, 2])
    return {f"Frequency_{name}_centroid": moments[1, 0],
            f"Frequency_{name}_std": f_std,
            f"Frequency_{name}_skewness": moments[3, 0] / (f_std ** 3 + EPS),
            f"Frequency_{name}_kurtosis": moments[4, 0] / (moments[2, 0] ** 2 + EPS),
            f"Time_Frequency_{name}_covar": moments[1, 1],
            f"Time_{name}_centroid": moments[0, 1],
            f"Time_{name}_std": t_std,
            f"Time_{name}_skewness": moments[0, 3] / (t_std ** 3 + EPS),
            f"Time_{name}_kurtosis": moments[0, 4] / (moments[0, 2] ** 2 + EPS)}


def default_attributes(freq, time, values_dict, inds, aggr_func=np.linalg.norm, time_step=None):
    """The legacy attribute function of one cluster: the bounding box, the energy statistics, the marginals, the
    central moments and the peaks of the SNR map (`_bounding_box_legacy`, `_energy_statistics`,
    `_marginal_statistics`, `_moment_statistics`), then the arrival estimates; the keys in the catalog's order."""
    f_inds, t_inds = inds
    N = len(freq)
    output = _bounding_box_legacy(freq, time, inds, time_step)

    for nm, distr in (('SNR', 'spectrogram_SNR'),):
        energy = values_dict.get(distr, None)
        if energy is not None:
            energy = aggregate_feature_values(energy, aggr_func)
            peak_id = np.argmax(energy)
            output.update(_energy_statistics(nm, energy, N))
            output[f"Time_{nm}_peak"] = time[peak_id]
            output[f"Frequency_{nm}_peak"] = freq[peak_id]
            output.update(_marginal_statistics(nm, energy, t_inds, f_inds))
            output.update(_moment_statistics(nm, freq, time, energy, inds))

    # Common peak time/frequency (prefer Energy over SNR)
    t_key = kk if (kk := "Time_Energy_peak") in output.keys() else "Time_SNR_peak"
    f_key = kk if (kk := "Frequency_Energy_peak") in output.keys() else "Frequency_SNR_peak"

    output["Time_peak"] = output[t_key]
    output["Frequency_peak"] = output[f_key]

    output.update(arrival_estimates(freq, time, values_dict, inds, energy_distribution='spectrogram_SNR'))
    return output


def bbox_peaks(freq, time, values_dict, inds, aggr_func=np.linalg.norm, time_step=None):
    """Alias for `default_attributes`"""
    return default_attributes(freq, time, values_dict, inds, aggr_func=aggr_func, time_step=time_step)


def arrival_estimates(freq, time, values_dict, inds, energy_distribution='spectrogram_SNR'):
    """Arrival estimates of one cluster: the time of the peak of every component of the distribution."""
    values = values_dict[energy_distribution]
    freq_inds, time_inds = inds

    output = {}

    peak_ids = np.ravel(np.argmax(values, axis=-1, keepdims=True))  # peaks for all components

    for i, pid in enumerate(peak_ids):
        t_peak = time[pid]
        f_peak_ind = freq_inds[pid]
        t_peak_min = time[freq_inds == f_peak_ind].min()

        output[f'Onset_peak_freq_{i}_sec'] = t_peak
        output[f'Arrival_peak_freq_{i}_sec'] = t_peak_min

    return output


def energy_statistics(freq, time, values_dict, inds, aggr_func=np.max):
    """
        References: (Section 6) http://dx.doi.org/10.1016/j.dsp.2017.07.015
    """
    energy = values_dict['spectrogram']
    aggr_axes = tuple(range(energy.ndim - 1))
    energy = aggr_func(energy, axis=aggr_axes) if energy.ndim > 1 else energy
    N = energy.size
    N = N if N > 1 else 2

    # Energy stats
    vmin = energy.min()
    vmax = energy.max()
    amean = energy.mean()
    std = np.sqrt(np.sum((energy - amean) ** 2) / (N - 1))
    skew = stats.skew(energy, bias=False)
    kurtosis = stats.kurtosis(energy, fisher=True, bias=False)
    gmean = stats.gmean(energy)
    flatness = gmean / amean

    entropy = stats.entropy(energy)  # Shannon entropy

    output = {"Energy_min": vmin,
              "Energy_max": vmax,
              "Energy_mean": amean,
              "Energy_std": std,
              "Energy_skew": skew,
              "Energy_kurtosis": kurtosis,
              "Energy_flatness": flatness,
              "Energy_entropy": entropy}

    return output


def freq_of_time_polynomial(freq, time, values_dict, inds, order, aggr_func=np.max,
                            freq_octaves=False, f_octaves_zero=1e-8):
    """Polynomial fit of order `order` of the cluster's energy-weighted frequency against time, in Hz or in octaves.
    Polynomial fit of order `order` of the cluster's energy-weighted frequency against time, in Hz or in octaves."""
    energy = values_dict['spectrogram']
    aggr_axes = tuple(range(energy.ndim - 1))
    energy = aggr_func(energy, axis=aggr_axes) if energy.ndim > 1 else energy

    freq = np.log2(np.where(freq == 0.0, f_octaves_zero, freq)) if freq_octaves else freq

    try:
        if len(energy) <= order:
            raise ValueError
        poly = np.polynomial.Polynomial.fit(time - time.min(), freq, deg=order, rcond=np.nan, w=energy)
        coefs = poly.coef
    except:
        coefs = [np.nan] * (order + 1)
    naming = lambda x: f"f(t^{x})" + "_octaves" * freq_octaves
    coefs = {naming(i): ci for i, ci in enumerate(coefs)}
    return coefs


@nb.njit(["f8[:, :](f8[:], f8[:], f8[:], UniTuple(i4[:], 2), i8, boolean)",
          "f8[:, :](f8[:], f8[:], f4[:], UniTuple(i4[:], 2), i8, boolean)",
          "f8[:, :](f8[:], f8[:], f8[:], UniTuple(i8[:], 2), i8, boolean)",
          "f8[:, :](f8[:], f8[:], f4[:], UniTuple(i8[:], 2), i8, boolean)"],
         cache=True, parallel=True)
def central_moments(freq, time, values, inds, order, interpretable_only):
    """
       Pseudo-normalized pseudo-central geometrical moments up to order=`order`.
       Pseudo-normalized means that all moments are normalized by m00 (zeroth-order moment) except m00 (m00 != 1).
       Pseudo-central means that all moments are centered by m01 and m10 except themselves (m01 != m10 != 0).
       These Pseudo invariants carry energy and centroid information which is useful for our application.
    """
    N = len(values)
    order += 1  # to include zeroth order
    M = np.zeros((order, order))

    # Zeroth-order moment
    M[0, 0] = np.sum(values)
    values = values / M[0, 0]  # normalize (a new float64 array: the caller's slice is left untouched)
    # First-order moments
    M[1, 0] = np.sum(values * freq)  # centroid f
    M[0, 1] = np.sum(values * time)  # centroid t
    f_c = (freq - M[1, 0])  # centered f
    t_c = (time - M[0, 1])  # centered t
    M[1, 1] = np.sum(values * f_c * t_c)  # covariance

    # compute all powers in advance for efficiency
    f_c_powers = np.ones((order, N), dtype=f_c.dtype)
    t_c_powers = np.ones((order, N), dtype=t_c.dtype)
    for power in range(1, order):
        f_c_powers[power] = f_c_powers[power - 1] * f_c
        t_c_powers[power] = t_c_powers[power - 1] * t_c

    interpretable_moments = [(0, 0), (1, 1),
                             (1, 0), (0, 1),
                             (2, 0), (0, 2),
                             (3, 0), (0, 3),
                             (4, 0), (0, 4)]

    # main loop for moments
    for i_f in nb.prange(order):
        for j_t in nb.prange(order):
            if (i_f > 1) or (j_t > 1):  # skip up to first-order mixed moments as they've been calculated
                allow_calc = ((i_f, j_t) in interpretable_moments) if interpretable_only else True

                if allow_calc:
                    M[i_f, j_t] = np.sum(values * f_c_powers[i_f] * t_c_powers[j_t])

    return M


def interpret_central_moments(catalog, interpretable_only):

    """The raw moments `mXY` of a cluster as named quantities (centroids, spreads, skewness, kurtosis); the others
    dropped when `interpretable_only`."""
    interpretable = ['m00', 'm11', 'm01', 'm10', 'm02', 'm20', 'm03', 'm30', 'm04', 'm40']
    if interpretable_only:
        for kw in list(catalog.keys()):
            if kw not in interpretable:
                catalog.pop(kw)

    EPS = 1e-16

    if (m00 := catalog.get('m00', None)) is not None:
        catalog['Energy_sum'] = m00
    if (m10 := catalog.get('m10', None)) is not None:
        catalog['Frequency_centroid'] = m10
    if (m01 := catalog.get('m01', None)) is not None:
        catalog['Time_centroid'] = m01
    if (m11 := catalog.get('m11', None)) is not None:
        catalog['Time_Frequency_covar'] = m11
    if (m20 := catalog.get('m20', None)) is not None:
        catalog['Frequency_std'] = np.sqrt(m20)
    if (m02 := catalog.get('m02', None)) is not None:
        catalog['Time_std'] = np.sqrt(m02)
    if (((m30 := catalog.get('m30', None)) is not None) and
       ((f_std := catalog.get('Frequency_std', None)) is not None)):
        catalog['Frequency_skew'] = m30 / (f_std ** 3 + EPS)
    if (((m03 := catalog.get('m03', None)) is not None) and
       ((t_std := catalog.get('Time_std', None)) is not None)):
        catalog['Time_skew'] = m03 / (t_std ** 3 + EPS)
    if (((m40 := catalog.get('m40', None)) is not None) and
       ((m20 := catalog.get('m20', None)) is not None)):
        catalog['Frequency_kurtosis'] = m40 / (m20 ** 2 + EPS)
    if (((m04 := catalog.get('m04', None)) is not None) and
       ((m02 := catalog.get('m02', None)) is not None)):
        catalog['Time_kurtosis'] = m04 / (m02 ** 2 + EPS)

    if (((m11 := catalog.get('m11', None)) is not None) and
       ((m20 := catalog.get('m20', None)) is not None) and
       ((m02 := catalog.get('m02', None)) is not None)):
        angle = 0.5 * np.arctan2(2 * m11, m20 - m02)
        catalog['Ellipse_angle'] = angle

        root = np.sqrt((catalog['m20'] - catalog['m02']) ** 2 + 4 * catalog['m11'] ** 2)
        eigvals = [0.5 * (catalog['m20'] + catalog['m02'] + root),
                   0.5 * (catalog['m20'] + catalog['m02'] - root)]
        ecc = np.sqrt(1 - eigvals[1] ** 2 / (eigvals[0] ** 2 + EPS))  # eigvals[0] > eigvals[1]
        catalog['Ellipse_eccentricity'] = ecc


def calculate_moments(freq, time, values_dict, inds, order, interpretable_only,
                      freq_octaves=False, f_octaves_zero=1e-8, aggr_func=np.max):
    """The energy-weighted moments of one cluster up to `order` in time and frequency (`central_moments`),
    interpreted."""
    energy = values_dict['spectrogram']
    aggr_axes = tuple(range(energy.ndim - 1))
    energy = aggr_func(energy, axis=aggr_axes) if energy.ndim > 1 else energy

    freq = np.log2(np.where(freq == 0.0, f_octaves_zero, freq)) if freq_octaves else freq

    moments = central_moments(freq, time, energy, inds, order=order, interpretable_only=interpretable_only)
    naming = "m{0}{1}".format
    moment_dicts = {naming(*ind): mij for ind, mij in np.ndenumerate(moments)}
    del moments
    interpret_central_moments(moment_dicts, interpretable_only=interpretable_only)

    # add suffix for octaves
    if freq_octaves:
        moment_dicts_octaves = {}
        for kw, v in moment_dicts.items():
            moment_dicts_octaves[kw + "_octaves"] = v

        moment_dicts = moment_dicts_octaves

    return moment_dicts
