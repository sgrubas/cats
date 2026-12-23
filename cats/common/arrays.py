"""Array helpers shared by the package: folding of batch dimensions (`ReshapeArraysDecorator`), index and
interval formatting, dictionary helpers and the interval divisions of the B-E-DATE blocks."""

import numpy as np
import numba as nb
from functools import wraps
from typing import Union, Dict, List, Set, Tuple


#  Generic decorator for formatting inputs & outputs of function when N-dimensional array
#  must be reshaped to predefined number of dimensions `dim`
def _ReshapeInputs(inputs, dim, input_num, methodfunc):
    mf = methodfunc * 1
    d = dim - 1
    input_num = input_num if input_num >= 0 else len(inputs)
    new_args = [inputs[0]] if mf else []
    preshapes = []
    for i, X in enumerate(inputs[mf: input_num + mf]):
        flatten = (X.ndim == d)
        Y = np.expand_dims(X, axis=0) if flatten else X
        preshapes.append(Y.shape[:-d])  # input shape remembering
        n_folded = int(np.prod(Y.shape[:-d]))  # not -1: ambiguous for an array without elements
        new_args.append(Y.reshape(n_folded, *Y.shape[-d:]))  # Reshaping to `dim`-dimensional
    new_args += list(inputs[input_num + mf:])
    return preshapes, new_args


def _ReshapeOutputs(outputs, dim, output_num, methodfunc, first_shape, preshapes, inputs):
    mf = methodfunc * 1
    d = dim - 1
    if output_num == 0:
        V = outputs
    elif (output_num > 0) and (not isinstance(outputs, tuple)):
        postshape = outputs.shape[1:]
        # back to the input's batch shape; a batch-free input gets `postshape` alone, its
        # one-frame or one-row axes kept
        V = outputs.reshape(*postshape) if inputs[mf].ndim == d else outputs.reshape(*(preshapes[0] + postshape))
    else:
        out_num = min(len(outputs), output_num)
        V = []
        for i, zi in enumerate(outputs[: out_num]):
            postshape = zi.shape[1:]
            preshape_i = preshapes[i * (not first_shape)]
            zndim = inputs[mf + i * (not first_shape)].ndim
            V.append(zi.reshape(*postshape) if zndim == d else zi.reshape(*(preshape_i + postshape)))
        V = tuple(V) + tuple(outputs[out_num:])
    return V


def ReshapeArraysDecorator(dim: int, input_num: int = 1, methodfunc: bool = False,
                           output_num: int = 1, first_shape: bool = True):
    """
        Decorator for reshaping input **positional arguments only** and output arrays to a predefined number
        of dimensions `dim`. The last axis is always main axis over which all the computations are performed.

        Arguments:
            dim : int : number of dimensions to be used for computations
            input_num : int : number of first positional arguments (arrays) to be reshaped
            methodfunc : boolean : whether it is applied to a method of class or a standalone function
            output_num : int : number of first outputs (arrays) to be reshaped back to original shape
            first_shape : boolean : whether to use the shape of the first input array for reshaping outputs back
    """
    def decorator(function):
        @wraps(function)
        def wrapper(*inputs, **kwargs):
            preshapes, new_args = _ReshapeInputs(inputs, dim, input_num, methodfunc)
            outputs = function(*tuple(new_args), **kwargs)  # Executing the function
            Z = _ReshapeOutputs(outputs, dim, output_num, methodfunc, first_shape, preshapes, inputs)
            return Z
        return wrapper
    return decorator


@nb.njit("i8[:, :](i8, i8)", cache=True)
def get_interval_division(N, L):
    """
    `J` will be adjusted so that `N % J --> min` where the last frame will have `J + N % J`
    """
    if not (L > 0):
        raise ValueError("expected L > 0")

    if N < L:
        return np.array([[0, N - 1]])
    else:
        n, g = divmod(N, L)
        l, g = divmod(g, n)
        M = L + l
        inds = np.array([0] + [M] * (n - 1) + [M + g]).cumsum()
        intervals = np.stack((inds[:-1], inds[1:] - 1), axis=1)
        return intervals


@nb.njit("i8[:, :](i8, f8, i8)", cache=True)
def get_logarithmic_interval_division(N, log_step, log_base):
    """Intervals `[i1, i2]` covering `0..N-1` whose lengths grow by `log_base ** log_step` (the B-E-DATE octave
    groups)."""
    intervals = [[0, 0]]
    i2 = 0
    while i2 < N - 1:
        i1 = i2 + 1
        i2 = min(round(i1 * log_base ** log_step), N - 1)
        intervals.append([i1, i2])
    return np.array(intervals)


def count_slice_objects(tuple_sequence):
    """Number of slices in the index tuple."""
    return sum([1 for ii in tuple_sequence if isinstance(ii, slice)])


def replace_int_by_list(ind):
    """Every integer of the index as a one-element list, so that indexing keeps the dimension."""
    if isinstance(ind, (list, tuple)):
        return tuple(map(lambda i: [i] if isinstance(i, int) else i, ind))
    elif isinstance(ind, int):
        return [ind]
    elif isinstance(ind, slice):
        return ind
    else:
        raise ValueError(f"Invalid type of `ind` {type(ind) = }")


def replace_int_by_slice(ind, ind2slice):
    """The index with full slices at the positions `ind2slice` (the aggregated axes)."""
    if ind2slice is not None:
        ind2slice = ind2slice if isinstance(ind2slice, (tuple, list)) else [ind2slice]

        if isinstance(ind, (list, tuple)):
            if not (max(ind2slice) < len(ind)):
                raise ValueError("Index for slice is out of range")
            return tuple(map(lambda x: slice(None) if (x[0] in ind2slice) else x[1], enumerate(ind)))
        elif isinstance(ind, int):
            if not (max(ind2slice) < 1):
                raise ValueError("Index for slice is out of range")
            return slice(None) if (0 in ind2slice) else ind
        else:
            raise ValueError(f"Invalid type of `ind` {type(ind) = }")
    else:
        return ind


def give_trace_dim_names(ndims, aggr_clustering_axis=None, trace_dim_names=None):

    """Names of the catalog's trace index levels: `Trace_dim_i` for the axes that are not aggregated, or the given
    names checked against `ndims`."""
    if trace_dim_names is None:
        if aggr_clustering_axis is not None:
            axes = aggr_clustering_axis if isinstance(aggr_clustering_axis, (tuple, list)) else [aggr_clustering_axis]
            if not ((len(axes) <= ndims) and max(axes) < ndims):
                raise ValueError("Number of `aggr_clustering_axis` must match `ndims`")
            names = [("Aggregated" if i in axes else "Trace") + f"_dim_{i}"
                     for i in range(ndims)]
            if len(axes) == 1:
                names[axes[0]] = "Component"
                if ndims - len(axes) == 1:
                    names[1 - axes[0]] = "Station"
            return names
        else:
            return [f"Trace_dim_{i}" for i in range(ndims)]
    else:
        if not (isinstance(trace_dim_names, (list, tuple)) and len(trace_dim_names) == ndims):
            raise TypeError("Trace dim names must be list or tuple, and length must be equal to number of dimensions")

        return trace_dim_names


def format_index_by_dimensions(ind, shape, slice_dims, default_ind=0):
    """`ind` completed to index `shape` with the last `slice_dims` dimensions sliced: None or an int gives the default
    trace, a tuple is completed with defaults and full slices."""
    ndim = len(shape) - slice_dims
    if ind is None:
        ind = format_index_by_dimensions((default_ind,) * ndim, shape, slice_dims)
    elif isinstance(ind, (int, slice)):
        ind = format_index_by_dimensions((ind,) + (default_ind,) * (ndim - isinstance(ind, int)),
                                         shape, slice_dims)
    elif isinstance(ind, (list, tuple)):
        ind = tuple(ind)
        slice_count = count_slice_objects(ind)
        ind = ind + (default_ind,) * (ndim - len(ind) + slice_count)
        ind = ind + (slice(None),) * (slice_dims - slice_count)
        if not (len(ind) == len(shape)):
            raise ValueError("expected len(ind) == len(shape)")
    else:
        raise KeyError("Unknown 'ind' type")

    return ind


def normalize_index(ind, ndim, default_ind=0):
    """`ind` as a tuple of `ndim` indices: None gives the default, an int or slice is completed with full slices,
    a sequence is completed with full slices, an Ellipsis stays; the plotting's index (`format_index_by_dimensions`
    is the older form with a shape and a count of sliced dimensions)."""
    if ind is None:
        ind = (default_ind,)

    if isinstance(ind, (int, slice)):
        ind = normalize_index((ind,), ndim, default_ind)
    elif isinstance(ind, (list, tuple)):
        ind = tuple(ind)
        slice_dims = ndim - len(ind)
        ind = ind + (slice(None),) * slice_dims
        if not (len(ind) == ndim):
            raise ValueError("expected len(ind) == ndim")
    elif isinstance(ind, type(...)):
        ind = (ind,)
    else:
        raise KeyError(f"Unknown ind type {type(ind) = }")

    return ind


def format_interval_by_limits(interval, limits):
    """`(start, end)` with None replaced by the limits; None as a whole is the limits."""
    if isinstance(interval, tuple):
        t1 = limits[0] if (y := interval[0]) is None else y
        t2 = limits[1] if (y := interval[1]) is None else y
    elif interval is None:
        t1, t2 = limits
    else:
        t1, t2 = interval

    interval = tuple(map(lambda x: np.clip(x, *limits) if x is not None else x, (t1, t2)))
    # interval = tuple(np.clip((t1, t2), *limits))
    return interval


def give_index_slice_by_limits(interval, dt, t0=0):
    """The sample slice of the time interval `(t1, t2)` in seconds at step `dt` from `t0`."""
    t1, t2 = interval
    start = t1 if t1 is None else round((t1 - t0) / dt)
    end = t2 if t2 is None else round((t2 - t0) / dt) + 1
    return slice(start, end)


def cast_to_bool_dict(iterable: Union[bool, List[str], Tuple[str], Set[str], Dict[str, bool]],
                      reference_keys: Union[list, tuple, set]):
    """`{key: bool}` over `reference_keys` from a bool (every key), a list of keys (those True) or a dictionary."""
    if isinstance(iterable, bool):
        output_dict = dict.fromkeys(reference_keys, iterable)
    elif isinstance(iterable, (list, tuple, set, dict)):
        output_dict = iterable if isinstance(iterable, dict) else dict.fromkeys(iterable, True)
        for kw in reference_keys:
            output_dict.setdefault(kw, False)
    else:
        raise TypeError(f"Unknown input data type of `iterable` - {type(iterable)}, must be [bool, dict, list]")
    return output_dict


def del_vals_by_keys(dict_vals: dict,
                     dict_cond: Dict[str, bool],
                     keys: Union[list, tuple]):
    """Deletes from `dict_vals` the `keys` whose flag in `dict_cond` is False."""
    available_keys = dict_vals.keys()
    for kw in keys:
        if (not dict_cond[kw]) and (kw in available_keys):
            del dict_vals[kw]


AGGREGATORS = {"min": np.min,
               "mean": np.mean,
               "max": np.max,
               "median": np.median,
               "sum": np.sum,
               "prod": np.prod,
               "any": np.any,
               "all": np.all}


def aggregate_array_by_axis_and_func(array, axis, func, min_last_dims):
    """`func` of `array` over `axis` when the array has more than `min_last_dims` dimensions; the array itself
    otherwise."""
    if (array.ndim > min_last_dims) and (axis is not None) and (func is not None):
        max_axis = axis if isinstance(axis, int) else max(axis)  # max - to check if 'min_last_dims' axes are involved
        if not (max_axis < array.ndim - min_last_dims):
            raise ValueError("expected max_axis < array.ndim - min_last_dims")
        func = func if callable(func) else AGGREGATORS[func]
        array = func(array, axis=axis, keepdims=True)
    return array


@nb.njit(["List(UniTuple(f8, 4))(f8[:, :], f8, f8)",
          "List(Tuple((i8, f8, i8, f8)))(i8[:, :], f8, f8)"], cache=True)
def _give_rectangles(events, yloc, dy):
    rectangles = []
    for t1, t2 in events:
        rectangles.append((t1, yloc - dy, t2, yloc + dy))
    return rectangles


def give_rectangles(events, yloc, dy):
    """Rectangle corners `(x0, y0, x1, y1)` of the events' intervals per trace at the heights `yloc` with the
    half-height `dy`, for drawing."""
    rectangles = []
    if len(events) > 0:
        for trace, yi in zip(events, yloc):
            if len(trace) > 0:
                rectangles += _give_rectangles(trace, yi, dy)
    return rectangles


def give_nonzero_limits(array, initials=(1e-1, 1e1)):
    """Smallest and largest positive value of `array` (masked reductions, no copy), or `initials` if none."""
    array = np.asarray(array)
    positive = array > 0
    if not positive.any():
        return initials
    return np.min(array, initial=array.max(), where=positive), np.max(array, initial=array.min(), where=positive)


@nb.vectorize(["f8(c16)", "f4(c8)"], cache=True)
def complex_abs_square(x):
    """`|x|^2` of a complex array without the square root."""
    return x.real ** 2 + x.imag ** 2


def intervals_intersection_inds(intervals_array, reference_interval):
    """Boolean mask of the intervals `(start, end)` that intersect `reference_interval`."""
    t1, t2 = reference_interval
    interval_inside = (t1 <= intervals_array) & (intervals_array <= t2)
    interval_inside = interval_inside[:, 0] | interval_inside[:, 1]
    interval_outside = (intervals_array[:, 0] <= t1) & (t2 <= intervals_array[:, 1])  # wider than (t1, t2)
    interval_inds = interval_inside | interval_outside
    return interval_inds


def intervals_intersection(intervals_array, reference_interval):
    """The intervals that intersect `reference_interval`."""
    if len(intervals_array) > 0:
        inds = intervals_intersection_inds(intervals_array, reference_interval)
        return intervals_array[inds]
    else:
        return np.zeros((0, 2))


def to2d_array_with_num_columns(array, num_columns=2):
    """`array` as `(n, num_columns)`: one row for a one-dimensional array, `(0, num_columns)` when empty."""
    if array.size == 0:
        arr = array.reshape((0, num_columns))
    else:
        arr = np.expand_dims(array, 0) if array.ndim == 1 else array
    return arr


def make_default_index_if_outrange(tuple_ind, shape, default_ind_value=0):
    """`tuple_ind` fitted to the trace dimensions `shape`: an index beyond a dimension (an aggregated axis of size
    1) becomes the default, extra indices are dropped, and missing ones (a one-dimensional record whose maps carry
    a trace axis of length one) are the default."""
    fixed_ind = tuple(map(lambda x, y: default_ind_value if x >= y else x, tuple_ind, shape))
    return fixed_ind + (default_ind_value,) * (len(shape) - len(fixed_ind))


def make_default_index_on_axis(tuple_ind, ax, default_ind_value=0):
    """The index with the default at the position `ax` (an aggregated axis); unchanged for `ax` None."""
    if ax is not None:
        ind = list(tuple_ind)
        ind[ax] = default_ind_value
        ind = tuple(ind)
    else:
        ind = tuple_ind
    return ind
