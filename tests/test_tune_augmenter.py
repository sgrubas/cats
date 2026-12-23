"""`TraceAugmenter` with a generator: the same `rng` gives the same augmented data,
so a tuning run can be repeated; before, the unseeded global generator was used."""

import numpy as np

from cats.tune.utils import TraceAugmenter


def make(rng):
    traces = [np.ones((2, 300), np.float32), np.zeros((2, 300), np.float32)]
    return TraceAugmenter(traces=traces, random_noise_levels=[0.5, 1.0], random_noise_colors=[0.0, 1.0],
                          random_noise_repeats=2, trace_dropout_rate=0.3, rng=rng)


def collect(augmenter):
    return [(data_in.copy(), data_out.copy(), attrs) for data_in, data_out, attrs in augmenter()]


def test_the_same_rng_gives_the_same_data():
    first, second = collect(make(0)), collect(make(0))
    assert len(first) == len(second) == len(make(0)) == 16  # 2 traces x 2 levels x 2 colours x 2 repeats
    for (x, y, attrs), (u, v, other) in zip(first, second):
        np.testing.assert_array_equal(x, u)
        np.testing.assert_array_equal(y, v)
        assert attrs == other


def test_another_rng_gives_other_data():
    first, other = collect(make(0)), collect(make(1))
    assert any(not np.array_equal(x, u) for (x, _, _), (u, _, _) in zip(first, other))
    fresh, again = collect(make(None)), collect(make(None))
    assert any(not np.array_equal(x, u) for (x, _, _), (u, _, _) in zip(fresh, again))
    generator = np.random.default_rng(3)
    assert make(generator)._rng is generator
