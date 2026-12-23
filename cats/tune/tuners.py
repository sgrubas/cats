"""Optuna scoring classes of the CATS models (`BaseScoring`, `DetectorScoring`, `DenoiserScoring`): the search space from the parameter catalogue and the objective on reference data."""

from pydantic import BaseModel
from typing import Union, Any, Callable, Dict
from cats.metrics import linalg_metric_func, binary_metric_func, find_word_starting_with
import numpy as np
import inspect
from functools import wraps


# TODO:
#   - picks introspection for Detector is needed


class BaseScoring(BaseModel):
    """Scores a model over a data generator: `update_operator` sets a trial's parameters, `evaluate` runs the model on
    every `(x, y, *attributes)` and applies the metric functions; the objective of the Optuna tuning."""
    operator: Any
    generator_x_and_y: Union[Callable, Any]
    metric_functions: Dict[str, Callable]
    fixed_params: dict = {}
    param_parser: Union[Callable, None] = None
    prepare_operator: Union[Callable, None] = None

    @property
    def main_params(self):
        """The operator's parameters (the scoring object's own fields are not what a study records)."""
        return self.operator.main_params

    def search_space(self, names=None, ranges=None):
        """The search space from the operator's parameter catalogue (`tunable_parameters()`): name ->
        `(kind, low, high, log)` for a float or integer range, `('categorical', choices)` for a list of
        choices. `names` restricts it; `ranges` (name -> (low, high) or choices) sets or overrides ranges,
        which is how tunables without a range (`search=None`, e.g. `stationary_frame_sec`, whose range
        depends on the data) enter the space."""
        ranges = dict(ranges or {})
        space, skipped = {}, []
        for name, info in self.operator.tunable_parameters().items():
            if names is not None and name not in names:
                continue
            search = ranges.get(name, info.search)
            if info.unit == "bool":
                space[name] = ("categorical", [False, True])
                continue
            if search is None:
                skipped.append(name)
                continue
            if isinstance(search, list):
                space[name] = ("categorical", list(search))
            else:
                low, high = search
                kind = "int" if info.unit in ("traces", "bins", "samples", "frames", "scales") else "float"
                space[name] = (kind, low, high, bool(info.log))
        if skipped and (names is None or any(n in names for n in skipped)):
            print(f"no search range for {skipped}: pass ranges={{name: (low, high)}} to search them")
        return space

    def suggest(self, trial, names=None, ranges=None):
        """Suggests every parameter of `search_space(names, ranges)` from an Optuna `trial` and returns the
        dict to pass to `update_operator`."""
        params = {}
        for name, spec in self.search_space(names, ranges).items():
            if spec[0] == "categorical":
                params[name] = trial.suggest_categorical(name, spec[1])
            elif spec[0] == "int":
                params[name] = trial.suggest_int(name, int(spec[1]), int(spec[2]), log=spec[3])
            else:
                params[name] = trial.suggest_float(name, float(spec[1]), float(spec[2]), log=spec[3])
        return params

    def update_operator(self, **kwargs):
        """Resets the model with the trial's parameters (through `param_parser` when given) and the fixed ones."""
        if self.param_parser is not None:
            kwargs = self.param_parser(kwargs)
        kwargs.update(self.fixed_params)
        self.operator.reset_params(**kwargs)

    @staticmethod
    def parse_data_generator(data_generator):
        """The iterable of `(x, y, ...)`: a generator function or a callable is called."""
        if inspect.isgeneratorfunction(data_generator) or callable(data_generator):
            return data_generator()
        else:
            return data_generator

    def evaluate(self, x_and_y=None):
        """Runs the model on every item of the generator; returns the metrics per item with the elapsed time."""
        x_and_y = self.parse_data_generator(self.generator_x_and_y if x_and_y is None else x_and_y)

        metrics = {name: [] for name in self.metric_functions.keys()}
        metrics["Elapsed_time_sec"] = []

        for xi, yi, *attrs in x_and_y:
            attrs = (attrs or [{}])[0]
            if self.prepare_operator is not None:
                self.prepare_operator(self.operator, xi)
            operator_result = self.operator * xi
            for name, func in self.metric_functions.items():
                kwargs = {kw: attrs.get(kw, None) for kw in inspect.getfullargspec(func).args[2:]}

                metrics[name].append(func(yi, operator_result, **kwargs))
            if hasattr(operator_result, 'history') and ('Total' in operator_result.history.history):
                metrics["Elapsed_time_sec"].append(operator_result.history.history['Total'])

        return metrics


class DenoiserScoring(BaseScoring):
    """`BaseScoring` for denoisers: metrics on `signal_denoised` against the clean reference (`metrics.linalg` by
    name)."""
    metric_functions: Union[str, Callable, Dict[str, Callable], Dict[str, str]] = "rel l2"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.set_metric_functions()

    @staticmethod
    def metric_wrapper(func):
        """`func(y, result.signal_denoised, ...)` from a metric on two arrays."""
        sig = inspect.signature(func)

        @wraps(func)
        def wrapper(yi, operator_result, *args, **kwargs):
            return func(yi, operator_result.signal_denoised, *args[2:], **kwargs)
        wrapper.__signature__ = sig

        return wrapper

    def set_metric_functions(self):
        """`metric_functions` as `{name: callable}` from a name, a callable or a dictionary of either."""
        if isinstance(self.metric_functions, str):
            func = self.metric_wrapper(linalg_metric_func(self.metric_functions, axis=-1))
            self.metric_functions = {self.metric_functions: func}

        elif callable(self.metric_functions):
            self.metric_functions = {"metric": self.metric_wrapper(self.metric_functions)}

        elif isinstance(self.metric_functions, dict):
            metric_functions = {}

            for name, func_or_str in self.metric_functions.items():
                if callable(func_or_str):
                    func = func_or_str
                elif isinstance(func_or_str, str):
                    func = linalg_metric_func(func_or_str, axis=-1)
                else:
                    raise ValueError(f"Passed metric function {name} is of unknown type {type(func_or_str) = }")
                metric_functions[name] = self.metric_wrapper(func)
            self.metric_functions = metric_functions

        else:
            raise ValueError(f"Unknown input type for {type(self.metric_functions) = }")


class DetectorScoring(BaseScoring):
    """`BaseScoring` for detectors: metrics on the picks or the intervals against the reference (`metrics.binary` by
    name)."""
    metric_functions: Union[str, Callable, Dict[str, Callable], Dict[str, str]] = "picks2.5 f0.5"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.set_metric_functions()

    @staticmethod
    def metric_wrapper(func, picks=True):
        """`func(y, the picks or the intervals of the result, ...)` from a metric on two sequences."""
        sig = inspect.signature(func)

        @wraps(func)
        def wrapper(yi, operator_result, *args, **kwargs):
            if picks:
                features = operator_result.picked_features
                y_pred = np.empty(features.shape, dtype=object)
                for ind in np.ndindex(*features.shape):
                    y_pred[ind] = features[ind][:, 0]
            else:
                raise NotImplementedError("Metrics not based on pick haven't been implemented yet")
                # y_pred = ProjectIntervals(detector_result.detected_intervals)

            return func(yi, y_pred, *args[2:], **kwargs)

        wrapper.__signature__ = sig

        return wrapper

    def set_metric_functions(self):
        """`metric_functions` as `{name: callable}` from a name, a callable or a dictionary of either."""
        if isinstance(self.metric_functions, str):
            picks = find_word_starting_with(self.metric_functions, "pick", case_insensitive=True)
            func = self.metric_wrapper(binary_metric_func(self.metric_functions), picks)
            self.metric_functions = {self.metric_functions: func}

        elif callable(self.metric_functions):
            self.metric_functions = self.metric_wrapper(self.metric_functions,
                                                        picks=True)  # NOTE: introspection for 'picks' !!

        elif isinstance(self.metric_functions, dict):
            metric_functions = {}
            for name, func_or_str in self.metric_functions.items():
                if callable(func_or_str):
                    func = func_or_str
                    picks = True  # NOTE: introspection for 'picks' !!

                elif isinstance(func_or_str, str):
                    func = binary_metric_func(func_or_str)
                    picks = find_word_starting_with(func_or_str, "pick", case_insensitive=True)

                else:
                    raise ValueError(f"Passed metric function {name} is of unknown type {type(func_or_str) = }")

                metric_functions[name] = self.metric_wrapper(func, picks=picks)

            self.metric_functions = metric_functions

        else:
            raise ValueError(f"Unknown input type for {type(self.metric_functions) = }")
