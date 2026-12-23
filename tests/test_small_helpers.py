"""Small helpers against their legacy implementations."""

import numpy as np
import pytest
from scipy.special import i0e

from cats.core.clustering import sort_feature_names
from cats.core.date import _Xi, _xi, bandpass_frequency_groups
from cats.core.utils import give_nonzero_limits


def legacy_xi(d, rho):
    unique = np.unique(d).ravel()
    table = {di: _xi(di, rho) for di in unique}
    out = np.empty_like(d, dtype=float)
    for ind, di in np.ndenumerate(d):
        out[ind] = table[di]
    return out


def legacy_bandpass_groups(groups, bandpass):
    if isinstance(bandpass, slice):
        f1 = bandpass.start or groups.min()
        f2 = bandpass.stop
        f2 = f2 - 1 if f2 else groups.max()
    else:
        f1, f2 = bandpass
    inds = np.argwhere((f1 <= groups[:, 1]) & (groups[:, 0] <= f2))
    return slice(inds.min(), inds.max() + 1)


def legacy_sort(cols):
    sorted_cols = ["Event_ID", "Cluster_ID"]
    sorted_cols += [ci for ci in cols if "time" in ci.casefold() and ci not in sorted_cols]
    sorted_cols += [ci for ci in cols if "frequency" in ci.casefold() and ci not in sorted_cols]
    sorted_cols += [ci for ci in cols if ci not in sorted_cols]
    return sorted_cols


@pytest.mark.parametrize("d", [np.array([[3.0, 3.0], [3.0, 3.0]]), np.array([[1.0, 2.0, 5.0], [2.0, 1.0, 5.0]]),
                               np.arange(1, 7, dtype=float).reshape(2, 3)])
def test_xi_array_matches_legacy(d):
    rho = 2.5
    got = _Xi(d, rho)
    assert got.shape == d.shape and got.dtype == np.float64
    assert np.array_equal(got, legacy_xi(d, rho))
    assert np.array_equal(_Xi(d, rho, d_unique=np.unique(d)), got)
    assert _Xi(3.0, rho) == _xi(3.0, rho)


@pytest.mark.parametrize("d", [1, 2, 3, 8])
@pytest.mark.parametrize("rho", [0.1, 1.0, 8.0, 25.0, 28.0, 35.0, 100.0, 1000.0])
def test_xi_at_any_minimum_snr(d, rho):
    """The equation of the threshold in logarithms, against elementary forms: the closed form for one degree of
    freedom, `log(I0)` and the elementary `sinh` form for two and three, the asymptotic `rho / 2` for any. The
    minimiser used before returned a wrong threshold from `minSNR` 28 (one degree) and 34.5 (two degrees)."""
    xi = _xi(d, rho)
    z, target = rho * xi, rho ** 2 / 2
    log_hyp0f1 = {1: lambda: np.logaddexp(z, -z) - np.log(2.0),  # cosh(z)
                  2: lambda: np.log(i0e(z)) + z,  # I0(z)
                  3: lambda: z + np.log(-np.expm1(-2.0 * z)) - np.log(2.0 * z)}  # sinh(z) / z
    if d in log_hyp0f1:
        assert log_hyp0f1[d]() == pytest.approx(target, rel=1e-9)
    if d == 1:
        assert xi == pytest.approx((target + np.log1p(np.sqrt(-np.expm1(-rho ** 2)))) / rho, rel=1e-9)
    assert rho / 2 < xi < rho / 2 + 1.001 * np.sqrt(d)
    if rho == 1000.0:
        assert xi == pytest.approx(rho / 2, rel=1e-3 * d)


@pytest.mark.parametrize("bandpass", [slice(None, None), slice(5, 40), slice(0, 9), (12, 30), (0, 3), (33, 39)])
def test_bandpass_frequency_groups_matches_legacy(bandpass):
    groups = np.array([[0, 3], [4, 7], [8, 15], [16, 23], [24, 31], [32, 39]])
    assert bandpass_frequency_groups(groups, bandpass) == legacy_bandpass_groups(groups, bandpass)


def test_sort_feature_names_matches_legacy():
    cols = ["SNR_peak", "Frequency_start_Hz", "Time_end_sec", "Cluster_ID", "Time_Frequency_SNR_covar", "Event_ID",
            "Onset_peak_freq_0_sec", "Frequency_SNR_peak_Hz", "Nonzero_Bins", "Time_start_sec", "my_attribute"]
    assert sort_feature_names(cols) == legacy_sort(cols)
    assert sort_feature_names([]) == ["Event_ID", "Cluster_ID"]


def test_give_nonzero_limits():
    array = np.array([[0.0, -1.0, 2.5], [0.5, 4.0, 0.0]], dtype=np.float32)
    cmin, cmax = give_nonzero_limits(array)
    assert (cmin, cmax) == (0.5, 4.0) and cmin.dtype == np.float32 and cmax.dtype == np.float32
    assert give_nonzero_limits(np.zeros(5)) == (1e-1, 1e1)
    assert give_nonzero_limits(np.array([-3.0, -1.0]), initials=(1.0, 2.0)) == (1.0, 2.0)
    assert give_nonzero_limits(np.array([[1, 0], [7, 3]])) == (1, 7)


def test_reshape_outputs_keep_singleton_axes_and_index_padding():
    """The reshaping decorator removes only the batch axes of a batch-free input's output (a one-frame STFT keeps its
    frame axis). `make_default_index_if_outrange` pads a short index
    (a one-dimensional record whose maps carry a trace axis of one)."""
    from cats.tf.operators import STFTOperator
    from cats.common.arrays import make_default_index_if_outrange
    operator = STFTOperator(window_specs=("hann", 0.5), overlap=0.75, dt_sec=0.01)
    one_frame = operator.forward(np.zeros(5, dtype=np.float32))
    assert one_frame.shape == (operator.nfft // 2 + 1, 1)
    assert operator.forward(np.zeros((2, 5), dtype=np.float32)).shape == (2, operator.nfft // 2 + 1, 1)
    assert make_default_index_if_outrange((), (1,)) == (0,)
    assert make_default_index_if_outrange((5,), (1,)) == (0,) and make_default_index_if_outrange((1, 2), (3,)) == (1,)


def test_matching_rejects_a_bad_max_dist():
    from cats.stages.association import MinWeightBipartiteMatching
    sequence = np.array([[0.0, 1.0], [2.0, 3.0]])
    with pytest.raises(ValueError, match="max_dist must be"):
        MinWeightBipartiteMatching(sequence, sequence, max_dist="far", order=2)
