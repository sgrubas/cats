"""Versioned file formats of models and results.

Models are JSON: `{"format_version": 1, "cats_version": "<version>", "class": "module:Class",
"params": {...}}`, the parameters as `main_params` with tuples, numpy scalars, functions
(`{"__callable__": "module:qualname"}`), attribute kernels (`{"__kernel__": ..., "kwargs": ...}`),
pydantic models such as phase separators (`{"__model__": ..., "params": ...}`) and `null` defaults.
A callable that cannot be named by an import path (a lambda, a closure, something defined in
`__main__`) raises `ValueError` naming the field; `save(path, format='pickle')` is the explicit
escape.

Results are one `.npz` file: every array field as an entry, ragged per-trace arrays (intervals,
picks) as CSR pairs `<field>_values` / `<field>_offsets`, and one entry `meta` holding JSON text
with the format version, the class, the model's parameters, the run history, `memory_info`, the
scalars, the traces' `stats` (obspy `Stats` as dicts, `UTCDateTime` as ISO 8601 strings) and the
cluster catalog as CSV text with its dtypes. Everything opens with `numpy.load` and `json.loads`.

Loaders accept `format_version <= FORMAT_VERSION` (a migration table per version), refuse newer
files, rename parameters through `PARAMETER_RENAMES`, drop `DROPPED_PARAMETERS`, and warn about
keys the class does not declare (they are kept, as `extra='allow'` keeps them). Class names are
resolved through `MODEL_CLASSES` and `RESULT_CLASSES`: when a class moves, its old
path gets an alias there instead of breaking files. Old pickles load through the legacy branch only
with `allow_pickle=True` (and a `DeprecationWarning`): unpickling runs any code the file carries, so a
pickle from another source must never be loaded, and a stem never resolves to a pickle. A model file
names its callables by import path and the loader imports those modules: load model files you trust.
"""

import importlib
import io
import json
import pickle
import warnings
from pathlib import Path

import numpy as np

from cats.io.readers import refuse_pickle

FORMAT_VERSION = 1
MODEL_EXTENSIONS = (".json",)
RESULT_EXTENSIONS = (".npz",)
PICKLE_EXTENSIONS = (".pickle", ".pkl")  # written on request, loaded only with `allow_pickle=True`
# old "module:qualname" -> current one, for classes moved by the restructuring
MODEL_CLASSES = {}
RESULT_CLASSES = {}
# parameters renamed since CATS 0.3, accepted in the models it saved
PARAMETER_RENAMES = {"bedate_log_freq_grouping": "bedate_freq_grouping_octaves",
                     "cluster_size_f_logHz": "cluster_size_f_octaves",
                     "cluster_distance_f_logHz": "cluster_distance_f_octaves"}
# parameters that no longer exist and mean nothing to the current classes (`aggr_clustering_func`: the
# aggregation over `aggr_clustering_axis` is the maximum, no longer a parameter)
DROPPED_PARAMETERS = {"cluster_catalogs", "aggr_clustering_func"}
# ragged object arrays of results: one array per trace, stored as CSR
RAGGED_FIELDS = ("detected_intervals", "picked_features", "picks")
# fields that are not data and are not stored (plot objects kept on a result by the plotting methods)
UNSTORED_FIELDS = ("picks_stream",)


def package_version():
    """The package's version string."""
    from cats._version import CATS_VERSION
    return CATS_VERSION


# ----------------------------------------------------------------------------- paths and classes
def import_path(obj):
    """`module:qualname` of a function or class, or `ValueError` when it cannot be imported back."""
    module, qualname = getattr(obj, "__module__", None), getattr(obj, "__qualname__", None)
    if not module or not qualname or "<" in qualname or module == "__main__":
        raise ValueError(f"{obj!r} cannot be named by an import path (a lambda, a closure or an object defined "
                         "in __main__); define it in a module, or save with format='pickle'")
    return f"{module}:{qualname}"


def resolve_path(text, aliases=None):
    """The object at `module:qualname`, through `aliases` for moved classes."""
    text = (aliases or {}).get(text, text)
    module, _, qualname = text.partition(":")
    obj = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def with_extension(filename, format=None, default=".json", allowed=MODEL_EXTENSIONS):
    """The path to write: the explicit `format` ('json', 'npz', 'pickle') wins, else the file's extension when
    it is one of `allowed`, else `default` appended."""
    path = Path(filename)
    if format is not None:
        ext = "." + str(format).lower().lstrip(".")
        if ext not in allowed:
            raise ValueError(f"format must be one of {tuple(e.lstrip('.') for e in allowed)}, got {format!r}")
        return path.with_suffix(ext) if path.suffix.lower() in allowed else Path(str(path) + ext)
    if path.suffix.lower() in allowed:
        return path
    return Path(str(path) + default)


def find_saved(filename, allowed):
    """The file to read: `filename` itself, or the stem with each of `allowed` tried in order (never a pickle)."""
    path = Path(filename)
    if path.is_file():
        return path
    for ext in allowed:
        candidate = Path(str(path) + ext)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no file {path} (also tried the extensions {allowed})")


# ----------------------------------------------------------------------------- parameter encoding
def encode_value(value, field=""):
    """JSON-able form of a parameter value (module docstring)."""
    from cats.stages.attributes import AttributeKernel
    from pydantic import BaseModel
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return {"__array__": value.tolist(), "dtype": str(value.dtype)}
    if isinstance(value, tuple):
        return {"__tuple__": [encode_value(v, field) for v in value]}
    if isinstance(value, list):
        return [encode_value(v, field) for v in value]
    if isinstance(value, dict):
        return {str(k): encode_value(v, f"{field}.{k}" if field else str(k)) for k, v in value.items()}
    if isinstance(value, AttributeKernel):
        from cats.stages.attributes import ATTRIBUTE_KERNELS
        name = getattr(type(value), "name", None)
        registered = name if ATTRIBUTE_KERNELS.get(name) is type(value) else import_path(type(value))
        return {"__kernel__": registered, "kwargs": encode_value(value.to_spec(), field)}
    if isinstance(value, BaseModel):
        return {"__model__": import_path(type(value)), "params": encode_value(value.model_dump(), field)}
    if callable(value):
        try:
            return {"__callable__": import_path(value)}
        except ValueError as error:
            raise ValueError(f"parameter {field!r}: {error}") from None
    raise ValueError(f"parameter {field!r} of type {type(value).__name__} cannot be stored in JSON; "
                     "save with format='pickle'")


def decode_value(obj):
    """A JSON value back to Python: lists element-wise, the tagged dictionaries of `encode_value` (tuples, arrays,
    dtypes, paths, callables by import path), plain values as they are."""
    if isinstance(obj, list):
        return [decode_value(v) for v in obj]
    if not isinstance(obj, dict):
        return obj
    if "__tuple__" in obj:
        return tuple(decode_value(v) for v in obj["__tuple__"])
    if "__array__" in obj:
        return np.asarray(obj["__array__"], dtype=obj.get("dtype"))
    if "__callable__" in obj:
        return resolve_path(obj["__callable__"])
    if "__kernel__" in obj:
        from cats.stages.attributes import ATTRIBUTE_KERNELS
        kernel_class = ATTRIBUTE_KERNELS.get(obj["__kernel__"]) or resolve_path(obj["__kernel__"])
        return kernel_class.from_spec(decode_value(obj["kwargs"]))
    if "__model__" in obj:
        return resolve_path(obj["__model__"])(**decode_value(obj["params"]))
    return {k: decode_value(v) for k, v in obj.items()}


def encode_params(params):
    """`main_params` as JSON-able values (`encode_value`)."""
    return {name: encode_value(value, name) for name, value in params.items()}


def decode_params(obj):
    """`encode_params` undone."""
    return {name: decode_value(value) for name, value in obj.items()}


def migrate_params(params, cls, source=""):
    """Renames and drops the parameters of older files and warns about the ones `cls` does not declare."""
    params = dict(params)
    for old, new in PARAMETER_RENAMES.items():
        if old in params:
            params[new] = params.pop(old) if new not in params else params[new]
            if old in params:
                del params[old]
    for name in DROPPED_PARAMETERS:
        params.pop(name, None)
    declared = dict(getattr(cls, "model_fields", {}))
    for field in list(declared.values()):  # the older names a field accepts (`param(aliases=...)`) are declared too
        for alias in getattr(getattr(field, "validation_alias", None), "choices", ()):
            declared.setdefault(alias, field)
    unknown = sorted(name for name in params if declared and name not in declared)
    if unknown:
        forbids = getattr(cls, "model_config", {}).get("extra") == "forbid"
        warnings.warn(f"{cls.__name__} does not declare the parameter(s) {unknown} found in {source or 'the file'}; "
                      + ("they are dropped" if forbids else "they are kept as extras and ignored by the model"))
        if forbids:
            for name in unknown:
                del params[name]
    return params


def check_version(document, path):
    """Raises when the document has no valid `format_version` or one newer than this package writes."""
    version = document.get("format_version")
    if not isinstance(version, int) or version < 1:
        raise ValueError(f"{path}: no valid format_version in the file")
    if version > FORMAT_VERSION:
        raise ValueError(f"{path}: format_version {version} is newer than this package reads ({FORMAT_VERSION}); "
                         "update cats")
    return version


def class_for(document, expected, aliases, path):
    """The class named in a document, resolved through `aliases`, checked against `expected` (a class or None)."""
    klass = resolve_path(document["class"], aliases)
    if expected is not None and not issubclass(klass, expected):
        raise TypeError(f"{path} holds a {klass.__name__}, not a {expected.__name__}")
    return klass


# ----------------------------------------------------------------------------- models
def model_document(model, params=None):
    """The JSON document of a model: the format version, the package version, the class path and the encoded
    parameters."""
    return {"format_version": FORMAT_VERSION, "cats_version": package_version(),
            "class": import_path(type(model) if not isinstance(model, type) else model),
            "params": encode_params(model.main_params if params is None else params)}


def save_model_json(model, path):
    """Writes `model_document(model)` to `path`."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(model_document(model), indent=1), encoding="utf-8")


def load_model_json(path, cls=None):
    """A model from its JSON document: the class (or `cls`), the parameters migrated by `migrate_params`."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    check_version(document, path)
    klass = class_for(document, cls, MODEL_CLASSES, path)
    params = migrate_params(decode_params(document["params"]), klass, str(path))
    return klass(**params)


def save_model(model, filename, format=None):
    """`model.save`: JSON by default, pickle of the instance when asked (`format='pickle'` or a `.pickle` name; the
    file then loads only with `allow_pickle=True`)."""
    path = with_extension(filename, format, ".json", MODEL_EXTENSIONS + PICKLE_EXTENSIONS)
    if path.suffix.lower() == ".json":
        save_model_json(model, path)
    else:
        with open(path, "wb") as handle:
            pickle.dump(model, handle)
    return path


def load_model(cls, filename, by_param_set="main_params", allow_pickle=False):
    """`cls.load`: the JSON format (a stem resolves to `.json`), or a legacy pickle (a parameter dict or an
    instance) only with `allow_pickle=True`, with a deprecation warning."""
    path = find_saved(filename, MODEL_EXTENSIONS)
    if path.suffix.lower() == ".json":
        return load_model_json(path, cls)
    refuse_pickle(path, allow_pickle, "JSON (`model.save(path)`)")
    warnings.warn(f"{path} is a pickle; models are saved as JSON (`model.save(path)`), pickles keep loading "
                  "but are bound to class paths", DeprecationWarning, stacklevel=3)
    with open(path, "rb") as handle:
        loaded = pickle.load(handle)
    if isinstance(loaded, dict):
        params = loaded
    else:
        if by_param_set not in ("all_params", "main_params", "init_params", None):
            raise ValueError(f"by_param_set must be 'all_params', 'main_params', 'init_params' or None, got {by_param_set!r}")
        if by_param_set is None:
            return loaded
        params = getattr(loaded, by_param_set)
    return cls(**migrate_params(params, cls, str(path)))


# ----------------------------------------------------------------------------- results
def ragged_to_csr(obj_array):
    """`values (total, width)`, `offsets (n + 1,)`, the array's shape and the inner ndim of a ragged object array."""
    flat = [np.asarray(a) for a in np.asarray(obj_array, dtype=object).ravel()]
    inner_ndim = max((a.ndim for a in flat), default=1)
    rows = []
    for a in flat:  # every per-trace array as (n_rows, width)
        if a.ndim <= 1:
            a = a.reshape(-1, 1)
        elif a.ndim > 2:
            a = a.reshape(a.shape[0], -1)
        rows.append(a)
    width = max((r.shape[1] for r in rows), default=1)
    rows = [r if r.shape[1] == width else np.zeros((0, width), dtype=r.dtype) for r in rows]  # empties may differ
    offsets = np.concatenate([[0], np.cumsum([r.shape[0] for r in rows])]).astype(np.int64)
    values = np.concatenate(rows, axis=0) if rows else np.zeros((0, width))
    return values, offsets, list(np.shape(obj_array)), inner_ndim


def csr_to_ragged(values, offsets, shape, inner_ndim):
    """Object array of `shape` whose element `k` is the block `values[offsets[k]:offsets[k + 1]]` (rows of
    `inner_ndim`)."""
    out = np.empty(int(np.prod(shape)) if shape else 1, dtype=object)
    for k in range(len(offsets) - 1):
        block = values[offsets[k]:offsets[k + 1]]
        out[k] = block.reshape(-1) if inner_ndim == 1 else block
    return out.reshape(shape) if shape else out[0]


def stats_to_json(stats):
    """The traces' `stats` (an object array of obspy `Stats` or dicts) as JSON-able dicts, or None."""
    if stats is None:
        return None
    array = np.asarray(stats, dtype=object)

    def convert(value, key):
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, np.generic):
            return value.item()
        if type(value).__name__ == "UTCDateTime":
            return {"__utcdatetime__": str(value)}
        if isinstance(value, dict) or hasattr(value, "items"):
            return {str(k): convert(v, f"{key}.{k}") for k, v in value.items()}
        if isinstance(value, (list, tuple, np.ndarray)):
            return [convert(v, key) for v in value]
        warnings.warn(f"stats field {key!r} of type {type(value).__name__} is stored as text (repr)")
        return {"__repr__": repr(value)}

    return {"shape": list(array.shape),
            "items": [None if s is None else convert(s, "stats") for s in array.ravel()]}


def stats_from_json(obj):
    """The traces' `Stats` (obspy) back from their JSON form; None without obspy or for None."""
    if obj is None:
        return None
    try:
        from obspy.core.trace import Stats
        from obspy.core.util import AttribDict
        from obspy import UTCDateTime
    except ImportError:  # the [io] extra is optional: plain dicts then
        Stats = AttribDict = UTCDateTime = None

    def restore(value):
        if isinstance(value, dict):
            if "__utcdatetime__" in value:
                return UTCDateTime(value["__utcdatetime__"]) if UTCDateTime else value["__utcdatetime__"]
            if "__repr__" in value:
                return value["__repr__"]
            return {k: restore(v) for k, v in value.items()}
        if isinstance(value, list):
            return [restore(v) for v in value]
        return value

    def to_stats(item):
        if item is None:
            return None
        fields = restore(item)
        if Stats is None:
            return fields
        fields.pop("endtime", None)  # derived from starttime, npts and delta
        fmt = fields.pop("_format", None)
        stats = Stats({k: (AttribDict(v) if isinstance(v, dict) else v) for k, v in fields.items()})
        if fmt is not None:
            stats._format = fmt
        return stats

    out = np.empty(int(np.prod(obj["shape"])) if obj["shape"] else 1, dtype=object)
    for k, item in enumerate(obj["items"]):
        out[k] = to_stats(item)
    return out.reshape(obj["shape"]) if obj["shape"] else out[0]


def catalog_to_json(df):
    """A catalog DataFrame as CSV text plus what `read_csv` needs to give it back exactly."""
    import pandas as pd
    text = df.to_csv(float_format="%.17g")
    return {"csv": text, "index_names": [None if n is None else str(n) for n in df.index.names],
            "index_levels": df.index.nlevels,
            "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
            "index_dtypes": [str(t) for t in (df.index.dtypes if isinstance(df.index, pd.MultiIndex) else [df.index.dtype])]}


def catalog_from_json(obj):
    """The cluster catalog back from its JSON form: a CSV text with `index_levels` index columns."""
    import pandas as pd
    if not obj["csv"].strip():
        return pd.DataFrame()
    index_col = list(range(obj["index_levels"]))
    df = pd.read_csv(io.StringIO(obj["csv"]), index_col=index_col, float_precision="round_trip")
    df.index = df.index.set_names([None if n in (None, "") or n.startswith("Unnamed") else n for n in obj["index_names"]])
    for column, dtype in obj["dtypes"].items():
        if column in df.columns and str(df[column].dtype) != dtype:
            try:
                df[column] = df[column].astype(dtype)
            except (TypeError, ValueError):
                pass
    if isinstance(df.index, pd.MultiIndex):
        levels = [df.index.get_level_values(k).astype(t) for k, t in enumerate(obj["index_dtypes"])]
        df.index = pd.MultiIndex.from_arrays(levels, names=df.index.names)
    else:
        df.index = df.index.astype(obj["index_dtypes"][0])
    return df


def result_to_entries(result):
    """`(arrays, meta)` of a result: the npz entries and the JSON document."""
    fields = dict(object.__getattribute__(result, "__dict__"))  # no MissingIntermediateError on empty fields
    arrays, scalars = {}, {}
    meta = {"format_version": FORMAT_VERSION, "cats_version": package_version(), "class": import_path(type(result)),
            "ragged": {}, "scalars": scalars}
    for name, value in fields.items():
        if value is None or name in UNSTORED_FIELDS:
            continue
        if name == "cluster_catalogs":
            meta["catalog"] = catalog_to_json(value)
        elif name == "stats":
            meta["stats"] = stats_to_json(value)
        elif name == "history":
            meta["history"] = {"verbose": bool(getattr(value, "verbose", False)),
                               "history": {k: float(v) for k, v in getattr(value, "history", {}).items()}}
        elif name == "main_params":
            meta["main_params"] = encode_params(value)
        elif name == "memory_info":
            meta["memory_info"] = encode_value(value, name)
        elif name in RAGGED_FIELDS and isinstance(value, np.ndarray) and value.dtype == object:
            values, offsets, shape, inner_ndim = ragged_to_csr(value)
            arrays[f"{name}_values"], arrays[f"{name}_offsets"] = values, offsets
            meta["ragged"][name] = {"shape": shape, "inner_ndim": inner_ndim}
        elif isinstance(value, np.ndarray) and value.dtype != object:
            arrays[name] = value
        elif isinstance(value, (bool, int, float, str, np.generic)):
            scalars[name] = encode_value(value, name)
        else:
            try:
                scalars[name] = encode_value(value, name)
            except ValueError as error:
                warnings.warn(f"result field {name!r} is not stored: {error}")
    return arrays, meta


def save_result_npz(result, path, compress=False):
    """Writes a result as one `.npz`: the arrays as entries, everything else in the `meta` JSON entry."""
    arrays, meta = result_to_entries(result)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    arrays["meta"] = np.array(json.dumps(meta))
    (np.savez_compressed if compress else np.savez)(path, **arrays)


def load_result_npz(path, cls=None):
    """A result from its `.npz` (`save_result_npz`): the class (or `cls`), the arrays and the meta entries."""
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["meta"]))
        check_version(meta, path)
        klass = class_for(meta, cls, RESULT_CLASSES, path)
        fields = {name: archive[name] for name in archive.files if name != "meta"
                  and not (name.endswith("_values") or name.endswith("_offsets"))}
        for name, spec in meta.get("ragged", {}).items():
            fields[name] = csr_to_ragged(archive[f"{name}_values"], archive[f"{name}_offsets"], spec["shape"],
                                         spec["inner_ndim"])
    fields.update(decode_params(meta.get("scalars", {})))
    if "catalog" in meta:
        fields["cluster_catalogs"] = catalog_from_json(meta["catalog"])
    if meta.get("stats") is not None:
        fields["stats"] = stats_from_json(meta["stats"])
    if "history" in meta:
        from cats.common.status import StatusKeeper
        keeper = StatusKeeper(verbose=meta["history"]["verbose"])
        keeper.history = dict(meta["history"]["history"])
        fields["history"] = keeper
    if "main_params" in meta:
        fields["main_params"] = decode_params(meta["main_params"])
    if "memory_info" in meta:
        fields["memory_info"] = decode_value(meta["memory_info"])
    return klass(**fields)


def save_result(result, filepath, compress=False):
    """`result.save`: `.npz` by default, a pickle of the instance when asked (a `.pickle` name; the file then loads
    only with `allow_pickle=True`)."""
    path = with_extension(filepath, None, ".npz", RESULT_EXTENSIONS + PICKLE_EXTENSIONS)
    if path.suffix.lower() == ".npz":
        save_result_npz(result, path, compress)
    else:
        with open(path, "wb") as handle:
            pickle.dump(result, handle)
    return path


def load_result(cls, filepath, allow_pickle=False):
    """`cls.load`: the `.npz` format (a stem resolves to `.npz`), or a legacy pickle only with `allow_pickle=True`,
    with a deprecation warning."""
    path = find_saved(filepath, RESULT_EXTENSIONS)
    if path.suffix.lower() == ".npz":
        return load_result_npz(path, cls)
    refuse_pickle(path, allow_pickle, ".npz (`result.save(path)`)")
    warnings.warn(f"{path} is a pickle; results are saved as .npz (`result.save(path)`), pickles keep loading "
                  "but are bound to class paths", DeprecationWarning, stacklevel=3)
    with open(path, "rb") as handle:
        return pickle.load(handle)
