"""Synthetic augmentation of traces for tuning (`TraceAugmenter`) and the Optuna callbacks."""

from pydantic import BaseModel, Field, PrivateAttr
from typing import Any, Union, List, Dict, Callable
import numpy as np
from cats.common.noise import powerlaw_psd_gaussian
from itertools import product
from cats.common.progress import tqdm
import gc


class TraceAugmenter(BaseModel):
    """Yields `(data_in, data_out, attributes)` for every trace: the trace plus random noise of every level and
    colour (`random_noise_levels` times `reference_level`, power-law colours through `common.noise`, repeated
    `random_noise_repeats` times) and plus every reference noise at every level, traces dropped at
    `trace_dropout_rate`. `rng` is a seed, a `numpy.random.Generator` or a `RandomState`: the same value gives
    the same augmented data; None draws a fresh
    generator. `len(augmenter)` is the number of yields."""
    traces: List[Any]
    reference_outputs: Union[List[Any], None] = None
    attributes: Union[List[Dict], None] = None
    reference_level: Union[List[float], None] = None
    random_noise_levels: Union[List[float], List[List[float]]] = [0.5]
    random_noise_colors: Union[List[float], List[List[float]]] = [0.0]
    random_noise_repeats: int = 2
    product_levels_and_colors: bool = True
    reference_noise: List[Any] = []
    reference_noise_levels: Union[List[float], List[List[float]]] = [0.5]
    reference_noise_normalize: bool = True
    reference_noise_name: str = "reference"
    trace_dropout_rate: float = Field(0.0, ge=0, lt=1.0)
    # shuffle_traces: bool = False
    # shuffle_axis: Union[int, None] = None
    progress_bar: bool = False
    callbacks: List[Callable] = []
    rng: Any = None
    _rng: Any = PrivateAttr(default=None)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._rng = self.rng if isinstance(self.rng, (np.random.Generator, np.random.RandomState)) \
            else np.random.default_rng(self.rng)

        self.reference_outputs = self.reference_outputs or self.traces
        self.attributes = self.attributes or [{}] * len(self.traces)
        self.reference_level = self.reference_level or [1] * len(self.traces)

        self._set_nested_list('random_noise_levels', len(self.traces))
        self._set_nested_list('random_noise_colors', len(self.traces))
        self._set_nested_list('reference_noise_levels', len(self.reference_noise))

        if not (len(self.attributes) == len(self.traces)):
            raise ValueError("attributes and traces must have the same length")
        if not (len(self.reference_outputs) == len(self.traces)):
            raise ValueError("reference_outputs and traces must have the same length")
        if not (len(self.random_noise_levels) == len(self.traces)):
            raise ValueError("random_noise_levels and traces must have the same length")
        if not (len(self.random_noise_colors) == len(self.traces)):
            raise ValueError("random_noise_colors and traces must have the same length")
        if not (len(self.reference_noise_levels) == len(self.reference_noise)):
            raise ValueError("reference_noise_levels and reference_noise must have the same length")
        if not self.product_levels_and_colors:
            if not (sum(self._len_of_nested_list(self.random_noise_levels)) == sum(self._len_of_nested_list(self.random_noise_colors))):
                raise ValueError("expected sum(self._len_of_nested_list(self.random_noise_levels)) == sum(self._len_of_nested_list(self.random_noise_colors))")

        if self.reference_noise_normalize:
            self.reference_noise = [n_ref / np.std(n_ref) for n_ref in self.reference_noise]

    def _set_nested_list(self, attr, ref_len):
        val = getattr(self, attr)
        if (len(val) == 0) or (not isinstance(val[0], list)):
            setattr(self, attr, [val] * ref_len)

    @staticmethod
    def _len_of_nested_list(nested_list: List[List[Any]]):
        return [len(nli) for nli in nested_list]

    @property
    def get_total_iterations(self):
        if self.product_levels_and_colors:
            levels_len = self._len_of_nested_list(self.random_noise_levels)
            colors_len = self._len_of_nested_list(self.random_noise_colors)
            random_len = sum([l1 * l2 for l1, l2 in zip(levels_len, colors_len)]) * self.random_noise_repeats
        else:
            random_len = sum(self._len_of_nested_list(self.random_noise_levels)) * self.random_noise_repeats
        reference_len = sum(self._len_of_nested_list(self.reference_noise_levels)) * len(self.traces)
        return random_len + reference_len

    def __len__(self):
        return self.get_total_iterations

    def generate_noise(self, shape, level, color):
        """Noise of `shape` at `level` times the unit variance: white for colour 0, power-law `1 / f ** color`
        otherwise, or one colour per trace for an array of colours; drawn from the augmenter's generator."""
        if isinstance(color, (float, int)):
            if color:
                noise = powerlaw_psd_gaussian(color, shape, rng=self._rng)
            else:
                noise = self._rng.standard_normal(shape)
        elif isinstance(color, np.ndarray):
            noise = np.zeros(shape)
            for ind in np.ndindex(color.shape):
                noise[ind] = self.generate_noise(noise[ind].shape, level, color[ind])
        else:
            raise ValueError(f"noise colour must be a number or an array of numbers, got {type(color).__name__}")

        return level * noise

    def shuffle_dropout(self, traces, output):
        """Whole traces zeroed at `trace_dropout_rate` (the output untouched), from the augmenter's generator."""
        if self.trace_dropout_rate > 0.0:
            dropout_c = self._rng.choice([0.0, 1.0], size=traces.shape[:-1] + (1,),
                                         p=[self.trace_dropout_rate, 1 - self.trace_dropout_rate])
            return dropout_c * traces, output
        else:
            return traces, output

    def __call__(self):
        repeats = self.random_noise_repeats
        ref_name = self.reference_noise_name
        rand_prod = self.product_levels_and_colors
        cntr = 0
        zipped = zip(enumerate(self.traces), self.reference_outputs, self.reference_level,
                     self.attributes, self.random_noise_levels, self.random_noise_colors)
        with (tqdm(desc="Augmenter", total=len(self), display=self.progress_bar) as pbar):
            for ((i, tr), out, r_l, attrs, nls_rand, ncs) in zipped:
                traces = tr.copy()
                output = out.copy()

                random_noise_opts = (product(nls_rand * repeats, ncs) if rand_prod
                                     else zip(nls_rand * repeats, ncs * repeats))

                for n_l, n_c in random_noise_opts:
                    noise = self.generate_noise(traces.shape, n_l * r_l, n_c)
                    cntr = self.report_to_callbacks(cntr, trace=i, noise_level=n_l, noise_color=n_c,
                                                    noise_name='random')
                    data_in, data_out = self.shuffle_dropout(traces + noise, output)
                    pbar.update()
                    yield data_in, data_out, attrs

                for n_ref, nls_ref in zip(self.reference_noise, self.reference_noise_levels):
                    for n_l in nls_ref:
                        noise = n_ref * n_l * r_l

                        cntr = self.report_to_callbacks(cntr, trace=i, noise_level=n_l, noise_color=None,
                                                        noise_name=ref_name)
                        data_in, data_out = self.shuffle_dropout(traces + noise, output)
                        pbar.update()
                        yield data_in, data_out, attrs

    def report_to_callbacks(self, cntr, **kwargs):
        cntr += 1
        kwargs.setdefault("counter", cntr)
        for cb in self.callbacks:
            cb(**kwargs)
        return cntr


class Recorder:
    """
        Records auxiliary outputs such as iter number
    """
    container: Dict

    def __init__(self):
        self.restart()

    def __call__(self, **kwargs):
        for kw, val in kwargs.items():
            if self.container.get(kw, None) is None:
                self.container[kw] = [val]
            else:
                self.container[kw].append(val)

    def restart(self):
        self.container = {}


class GC_callback:
    """
        Run garbage collector every 'gc_every' iterations of something to free out RAM
    """
    def __init__(self, gc_every=500):
        self.gc_every = gc_every
        self.counter = 0

    def __call__(self, **kwargs) -> None:
        self.counter += 1
        if (self.counter % self.gc_every) == 0:
            gc.collect()
