"""The clustering kernels (`cats.stages.clustering`) against a traversal over the pixels."""

import numpy as np
import pytest

from cats.stages.clustering import Clustering


def reference_labels(mask, q, s, freq_octaves):
    """Labels of one mask `(Nc, Nf, Nt)`: every pixel visited one by one, its neighbours taken from the lookout box."""
    q_c, q_f, q_t = q
    width_octaves, distance_octaves = freq_octaves
    Nc, Nf, Nt = mask.shape
    labels, label = np.zeros(mask.shape, dtype=np.int32), 0
    left = mask.copy()  # the pixels not visited yet
    for seed in map(tuple, np.argwhere(mask)):
        if not left[seed]:
            continue
        left[seed] = False
        stack, pixels = [seed], []
        while stack:
            k, i, j = stack.pop()
            pixels.append((k, i, j))
            if distance_octaves > 0.0:
                i1 = min(i - 1, round(i * 2 ** (-distance_octaves)))
                i2 = max(i + 1, round(i * 2 ** distance_octaves)) + 1
            else:
                i1, i2 = i - q_f, i + q_f + 1
            corner = np.maximum((k - q_c, i1, j - q_t), 0)
            box = tuple(slice(a, b) for a, b in zip(corner, (k + q_c + 1, i2, j + q_t + 1)))
            found = np.argwhere(left[box]) + corner
            left[box] = False
            stack.extend(map(tuple, found))
        k, i, j = np.array(pixels).T
        octaves = np.log2((i.max() + 1) / (i.min() + 1e-8))
        if (len(np.unique(k)) >= s[0] and np.ptp(i) + 1 >= s[1] and np.ptp(j) + 1 >= s[2] and octaves >= width_octaves):
            label += 1
            labels[k, i, j] = label
    return labels


@pytest.mark.parametrize("freq_octaves", [(-1.0, -1.0), (0.5, -1.0), (-1.0, 0.1), (0.5, 0.25), (-1.0, 1.0)])
@pytest.mark.parametrize("density", [0.01, 0.05, 0.2, 0.6])
def test_labels_equal_the_traversal_over_pixels(density, freq_octaves):
    rng = np.random.default_rng(int(density * 100))
    for _ in range(12):
        shape = tuple(rng.integers((1, 1, 2, 3), (3, 5, 25, 60)))
        mask = rng.random(shape) < density
        q = tuple(int(v) for v in rng.integers((0, 0, 0), (3, 4, 6)))
        s = tuple(int(v) for v in rng.integers(1, 4, 3))
        multitrace = Clustering(mask, q=q, s=s, freq_octaves=freq_octaves)
        assert multitrace.dtype == np.int32 and multitrace.shape == shape
        assert np.array_equal(multitrace, np.stack([reference_labels(m, q, s, freq_octaves) for m in mask]))
        single = Clustering(mask, q=q[1:], s=s[1:], freq_octaves=freq_octaves)
        q1, s1 = (0, *q[1:]), (1, *s[1:])
        assert np.array_equal(single, [[reference_labels(m[k:k + 1], q1, s1, freq_octaves)[0] for k in range(shape[1])]
                                       for m in mask])


def test_empty_full_and_single_pixel_masks():
    for shape in ((1, 2, 5, 7), (1, 1, 1, 1)):
        for value in (False, True):
            labels = Clustering(np.full(shape, value), q=(1, 1, 1), s=(1, 1, 1), freq_octaves=(-1.0, -1.0))
            assert np.array_equal(labels, np.full(shape, int(value)))
    mask = np.zeros((1, 1, 6, 9), dtype=bool)
    mask[..., -1, -1] = mask[..., 0, 0] = True  # the corners of the map
    labels = Clustering(mask, q=(0, 1, 2), s=(1, 1, 1), freq_octaves=(-1.0, -1.0))
    assert labels.sum() == 3 and labels[0, 0, 0, 0] == 1 and labels[0, 0, -1, -1] == 2
