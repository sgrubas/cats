"""Parameter metadata, the parameter catalogue and the derived quantities of the models.

Every tunable field of a model is declared with `param(...)`, a `pydantic.Field` carrying the stage of
the pipeline it belongs to, its level (`major`: high sensitivity on the results; `minor`: low; `secondary`:
no known sensitivity or exotic), its unit, whether the tuner may search it and over what range, and a
one-line meaning. `ParameterCatalogMixin.parameter_catalog()` reads that metadata back as a table,
`tunable_parameters()` is what the tuner (`tune.tuners.BaseScoring`) searches, `describe()` prints the
grouped table, and `derived_quantities()` lists what `_set_params` computed from the parameters (hop
lengths, cluster sizes in frames and bins, the frequency groups), which are read-only.

Unknown parameters are rejected at construction (`extra='forbid'`) with the closest valid name
(`UnknownParameterError`), so a typo such as `cluster_size_f_hz` cannot be accepted and ignored.
"""

import difflib
from dataclasses import fields
from typing import Any, ClassVar, NamedTuple

from pydantic import AliasChoices, Field

STAGES = ("data", "stft", "cwt", "modwt", "bedate", "clustering", "catalog", "inverse", "misc")
LEVELS = ("major", "minor", "secondary")
UNITS = ("sec", "Hz", "octaves", "bins", "frames", "samples", "traces", "snr", "fraction", "probability",
         "bool", "text", "object", "scales", "levels", "stations", "km", "km/s", "g/cm3", "1/km")
_METADATA_KEY = "cats"


def param(default=..., *, stage, level, doc, unit=None, tunable=False, search=None, log=False, aliases=(),
          **bounds):
    """A model field with its metadata: `stage` and `level` from the sets above, `unit`, whether the tuner may
    search it (`tunable`) and over which `search` range (a `(low, high)` pair, a list of choices, or None when
    the range depends on the data), `log` for a logarithmic search, `aliases` (the field's own name first, then
    the older names a saved model may use for it), and pydantic bounds (`ge`, `gt`, `le`, `lt`) that validate
    every assignment."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    if unit is not None and unit not in UNITS:
        raise ValueError(f"unit must be one of {UNITS}, got {unit!r}")
    if search is not None:
        search = list(search) if isinstance(search, (list, tuple)) and not (len(search) == 2 and all(
            isinstance(v, (int, float)) for v in search)) else tuple(search)
    extra = {_METADATA_KEY: {"stage": stage, "level": level, "unit": unit, "tunable": bool(tunable),
                             "search": search, "log": bool(log), "aliases": tuple(aliases)}}
    if aliases:
        bounds["validation_alias"] = AliasChoices(*aliases)
    return Field(default, description=doc, json_schema_extra=extra, **bounds)


class ParameterInfo(NamedTuple):
    owner: str
    name: str
    stage: str
    level: str
    tunable: bool
    unit: Any
    doc: str
    bounds: dict
    search: Any
    log: bool
    default: Any
    value: Any


def field_metadata(model_field):
    """`(stage, level, unit, tunable, search, log)` of a field, `unclassified` when it has none."""
    extra = model_field.json_schema_extra if isinstance(model_field.json_schema_extra, dict) else {}
    meta = extra.get(_METADATA_KEY, {})
    return {"stage": meta.get("stage", "misc"), "level": meta.get("level", "unclassified"),
            "unit": meta.get("unit"), "tunable": meta.get("tunable", False), "search": meta.get("search"),
            "log": meta.get("log", False)}


def field_bounds(model_field):
    bounds = {}
    for constraint in model_field.metadata:
        for name in ("ge", "gt", "le", "lt"):
            if getattr(constraint, name, None) is not None:
                bounds[name] = getattr(constraint, name)
    return bounds


def parameter_infos(model, owner=None):
    """`ParameterInfo` of every declared field of a pydantic model instance (or class: values are the defaults)."""
    cls = model if isinstance(model, type) else type(model)
    owner = owner or cls.__name__
    infos = []
    for name, model_field in cls.model_fields.items():
        meta = field_metadata(model_field)
        default = None if model_field.is_required() else model_field.get_default(call_default_factory=True)
        value = default if isinstance(model, type) else getattr(model, name, default)
        infos.append(ParameterInfo(owner, name, meta["stage"], meta["level"], meta["tunable"], meta["unit"],
                                   model_field.description or "", field_bounds(model_field), meta["search"],
                                   meta["log"], default, value))
    return infos


class UnknownParameterError(ValueError):
    """An unknown parameter name, with the closest valid one."""


def raise_for_unknown(cls, error):
    """Re-raises a pydantic `ValidationError` whose errors are unknown parameters as `UnknownParameterError`
    naming the closest field; other validation errors are re-raised as they are."""
    unknown = [str(err["loc"][0]) for err in error.errors() if err.get("type") == "extra_forbidden"]
    if not unknown:
        raise error
    valid = sorted(cls.model_fields)
    hints = []
    for name in unknown:
        match = difflib.get_close_matches(name, valid, n=1, cutoff=0.6)
        hints.append(f"'{name}'" + (f" (did you mean '{match[0]}'?)" if match else ""))
    raise UnknownParameterError(f"unknown parameter{'s' if len(unknown) > 1 else ''} {', '.join(hints)} for "
                                f"{cls.__name__}; valid parameters: {', '.join(valid)}") from None


class ParameterStateMixin:
    """The parameter state every configurable model shares (the pipelines, the transforms, the baselines):
    `all_params` (every declared field), `main_params` (the ones that are not None: what `save` stores and a
    result records), `init_params` (the keyword arguments the instance was built with, when the class records
    them with `_remember_init` in its `__init__`; `main_params` otherwise) and `reset_params`, which rebuilds
    the instance from `init_params` updated by the given values and returns it."""

    @property
    def all_params(self):
        """Every declared field with its value, None included."""
        return {name: getattr(self, name, None) for name in type(self).model_fields}

    @property
    def main_params(self):
        """The declared fields whose value is not None."""
        return {name: value for name, value in self.all_params.items() if value is not None}

    @property
    def init_params(self):
        """The keyword arguments of `__init__` for a class that records them, else `main_params`."""
        recorded = getattr(self, "_init_params", None)
        return recorded if recorded is not None else self.main_params

    def _remember_init(self, kwargs):
        """Records the keyword arguments of `__init__` (before `_set_params`, which may raise)."""
        self._init_params = dict(kwargs)

    def reset_params(self, **params):
        """Rebuilds the instance from `init_params` updated by `params` (`__init__` again); returns it."""
        kwargs = dict(self.init_params)
        kwargs.update(params)
        self.__init__(**kwargs)
        return self


class ParameterCatalogMixin(ParameterStateMixin):
    """The catalogue of a model's parameters (module docstring). The model declares its fields with `param`,
    keeps its derived quantities in `self._resolved` (a `Derived` dataclass) and names its time-frequency
    operator attribute in `_operator_attribute` so that the operator's fields are listed too."""

    _operator_attribute: ClassVar[Any] = None  # a ClassVar: pydantic must not turn it into a private attribute

    def parameter_infos(self):
        infos = parameter_infos(self)
        operator = getattr(self._resolved, self._operator_attribute, None) if self._operator_attribute else None
        if operator is not None and hasattr(type(operator), "model_fields"):
            infos += parameter_infos(operator, owner=getattr(type(operator), "name", self._operator_attribute))
        return infos

    def parameter_catalog(self, level=None, stage=None, tunable=None):
        """A `pandas.DataFrame` of the parameters (owner, name, stage, level, tunable, unit, value, default,
        bounds, search, log, doc), the model's first, sorted by stage and level; filtered by `level`, `stage`,
        `tunable` when given."""
        import pandas as pd
        rows = [info._asdict() for info in self.parameter_infos()
                if (level is None or info.level == level) and (stage is None or info.stage == stage)
                and (tunable is None or info.tunable == tunable)]
        frame = pd.DataFrame(rows, columns=list(ParameterInfo._fields))
        if len(frame):
            order = {s: k for k, s in enumerate(STAGES)}
            level_order = {lv: k for k, lv in enumerate(LEVELS + ("unclassified",))}
            frame = frame.assign(_s=frame["stage"].map(order), _l=frame["level"].map(level_order),
                                 _o=(frame["owner"] != type(self).__name__).astype(int))
            frame = frame.sort_values(["_o", "_s", "_l"], kind="stable").drop(columns=["_s", "_l", "_o"])
            frame = frame.reset_index(drop=True)
        return frame

    def tunable_parameters(self):
        """Name -> `ParameterInfo` of the model's own tunable parameters (what the tuner searches)."""
        return {info.name: info for info in parameter_infos(self) if info.tunable}

    def derived_quantities(self):
        """A `pandas.DataFrame` (name, unit, value) of what `_set_params` computed from the parameters."""
        import pandas as pd
        resolved = self._resolved
        rows = [{"name": f.name, "unit": resolved.UNITS.get(f.name, ""), "value": getattr(resolved, f.name)}
                for f in fields(resolved)]  # "" not None: pandas versions render a missing unit differently
        return pd.DataFrame(rows, columns=["name", "unit", "value"])

    def describe(self, level=None, file=None):
        """Prints the parameters grouped by stage and level, with unit, value, bounds, search range and meaning."""
        frame = self.parameter_catalog(level=level)
        print(f"{type(self).__name__} parameters" + (f" (level {level})" if level else ""), file=file)
        for (owner, stage), group in frame.groupby(["owner", "stage"], sort=False):
            print(f"\n[{owner}: {stage}]", file=file)
            for row in group.itertuples(index=False):
                bounds = " ".join(f"{k} {v}" for k, v in row.bounds.items())
                search = f" search {row.search}" if row.search is not None else ""
                flags = ("tunable" if row.tunable else "") + (" log" if row.log else "")
                print(f"  {row.name:32s} {row.level:12s} {str(row.unit or ''):12s} = {row.value!r}"
                      f"{('  [' + bounds + ']') if bounds else ''}{search}{('  ' + flags) if flags.strip() else ''}",
                      file=file)
                if row.doc:
                    print(f"  {'':32s} {row.doc}", file=file)

    @property
    def resolved(self):
        """The derived quantities and the resolved values of the parameters that default from the data."""
        return self._resolved


