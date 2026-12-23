"""Readers of seismic data: obspy formats, the `.mat` records, stream conversions, the legacy pickles, and the
per-file reader of the multi-file runners."""

from cats.io.mat import read_mat
from cats.common.lazy_imports import obspy  # imported on first use; the `[io]` extra
import numpy as np
from pathlib import Path
import pickle


def is_stream(x):
    """True for an `obspy.Stream` without importing obspy."""
    return type(x).__name__ == "Stream" and type(x).__module__.split(".")[0] == "obspy"


def read_data(path, format=None, convert_obspy=True, allow_pickle=False, **kwargs):
    """
        Reads data with various formats supported by `obspy.read` and `.mat` format.

        Arguments:
            path : str : path to data
            format : str / None : data format to read. The data format can be inferred automatically, but sometimes it
                                  fails. Formats that are not always inferred properly (require explicit specification):
                                    - `SEG2`
            convert_obspy : bool : Whether to convert `obspy.Stream` to dict with Numpy.ndarray.
                                   Used for any format other than `.mat`
            allow_pickle : bool : a `.pickle` / `.pkl` file is refused unless True: unpickling runs any code the
                                  file carries, so only a file you wrote yourself is safe to load

            kwargs : dict : other keyword arguments for `obspy.read`

        Returns:
            data : dict : Read data in dictionary. There are two keys: 'data' - numpy array of data,
                                                                       'hdrc' or 'stats' - header info

    """
    path = Path(path)

    path_split = path.name.split('.')
    if not (len(path_split) > 1):
        raise ValueError(f"Data path must contain file format at the end, but it is {path.name}")
    path_format = path_split[-1]

    if path_format == 'mat':
        data = read_mat(path)
    elif (path_format == 'pkl') or (path_format == 'pickle'):
        refuse_pickle(path, allow_pickle, "the native .npz (`io.write_record_npz`)")
        data = load_pickle(path)
    else:
        data = read_by_obspy(path, format=format, **kwargs)
        if convert_obspy:
            data = convert_stream_to_dict(data)
    return data


def read_by_obspy(path, format=None, **kwargs):
    return obspy.read(path, format=format, **kwargs)


def list_to_object_numpy(list_obj, shape=None):
    N = len(list_obj)
    numpy_obj = np.empty(N, dtype=object)
    for i in range(N):
        numpy_obj[i] = list_obj[i]

    if shape is not None:
        numpy_obj = numpy_obj.reshape(shape)
    return numpy_obj


def convert_stream_to_dict(stream):
    """`data (n_traces, N)`, the per-trace `stats`, and `file_stats`: the stream-level headers a format carries
    (the SEG-Y textual and binary file headers), None for the others."""
    return {'data': np.array([tr.data for tr in stream]),
            'stats': list_to_object_numpy([getattr(tr, 'stats', None) for tr in stream]),
            'file_stats': getattr(stream, 'stats', None)}


def get_stats_by_index(stats, ind, shape=None):
    if stats is not None:
        return stats[ind]
    else:
        specifiers = ["{" f"0:0>{len(str(di))}d" "}" for di in shape]  # for keeping original sorting order in Stream
        return {"channel": "_".join(map(lambda x, y: y.format(x), ind, specifiers))}


def convert_dict_to_stream(data_in_dict):
    data = data_in_dict["data"]
    stats = data_in_dict.get("stats", None)
    if not isinstance(stats, np.ndarray) and (stats is not None):
        stats = list_to_object_numpy(stats)
    shape = data.shape[:-1]

    traces = [obspy.Trace(data=data[ind],
                          header=get_stats_by_index(stats, ind))
              for ind in np.ndindex(shape)]
    stream = obspy.Stream(traces)
    return stream


def save_pickle(obj, filename):
    """Pickles `obj` to `<filename>.pickle`; the file loads only with `allow_pickle=True` (`refuse_pickle`)."""
    with open(f'{filename}.pickle', 'wb') as handle:
        pickle.dump(obj, handle)


def refuse_pickle(path, allow_pickle, replacement):
    """Raises `ValueError` for a pickle path unless `allow_pickle`: unpickling runs any code the
    file carries, so only a file its reader wrote is safe to load; `replacement` names the format to save it as."""
    if Path(path).suffix.lower() in (".pickle", ".pkl") and not allow_pickle:
        raise ValueError(f"{path} is a pickle: unpickling runs any code the file carries, so only a file you wrote "
                         f"yourself is safe to load. Pass allow_pickle=True to load it, then save it as {replacement}.")


def load_pickle(filename):
    """Unpickles `filename`: runs any code the file carries, so only for files you wrote yourself. The readers and
    loaders call it after `refuse_pickle`, that is only with `allow_pickle=True`."""
    with open(filename, 'rb') as handle:
        obj = pickle.load(handle)
    return obj


def read_traces(path):
    """The traces of a data file (`io.read_data`), the reader of `detect_on_files` and `denoise_on_files`."""
    return read_data(path)["data"]
