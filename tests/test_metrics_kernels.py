"""Detection-metric kernels (`cats.metrics.binary`): parallel per-trace evaluation and interval recall."""

import numpy as np

from cats.metrics.binary import EvaluateDetection, _evaluateDetection, true_false_missed_intervals


def test_evaluate_detection_parallel_equals_serial():
    rng = np.random.default_rng(0)
    y_true = rng.random((6, 500)) > 0.7
    y_pred = rng.random((6, 500)) > 0.7
    labels, R = EvaluateDetection(y_true, y_pred, fn_max=3.0, fp_max=2)
    assert labels.shape == y_true.shape and R.shape == (6, 4)
    for i in range(6):
        labels_i, R_i = _evaluateDetection(y_true[i], y_pred[i], 3.0, 2)
        assert np.array_equal(labels[i], labels_i) and np.array_equal(R[i], R_i)


def test_true_false_missed_intervals_counts():
    intervals = np.array([[1.0, 2.0], [4.0, 5.0], [8.0, 9.0]])
    picks = np.array([1.5, 1.7, 4.2, 12.0])  # two picks in the first interval, none in the third
    TP, FP, FN = true_false_missed_intervals(intervals, picks)
    assert (TP, FP, FN) == (3, 1, 1)


def test_evaluate_detection_guards_and_word_search():
    """`fp_max=0` is refused; `find_word_starting_with` takes its characters literally."""
    import pytest
    from cats.metrics.linalg import find_word_starting_with
    y = np.zeros(20, dtype=bool)
    with pytest.raises(ValueError, match="positive"):
        EvaluateDetection(y[None], y[None], 0.5, 0)
    assert find_word_starting_with("Pick_F1 pick_recall -pickx other", "pick") == ["Pick_F1", "pick_recall", "-pickx"]
    assert find_word_starting_with("Pick_F1 pick_recall", "pick", case_insensitive=False) == ["pick_recall"]
