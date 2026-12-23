"""Power-law noise generator: parity with colorednoise and spectral slope."""

import numpy as np
import pytest

from cats.common.noise import powerlaw_psd_gaussian


@pytest.mark.parity
@pytest.mark.parametrize("exponent", [0.0, 1.0, 2.0])
def test_matches_colorednoise_for_same_seed(exponent):
    cn = pytest.importorskip("colorednoise")
    ours = powerlaw_psd_gaussian(exponent, (5, 4096), rng=0)
    theirs = cn.powerlaw_psd_gaussian(exponent, (5, 4096), random_state=0)
    assert ours.shape == theirs.shape == (5, 4096)
    assert np.array_equal(ours, theirs)
    # odd length and fmin cutoff
    ours = powerlaw_psd_gaussian(exponent, 4097, fmin=0.01, rng=1)
    theirs = cn.powerlaw_psd_gaussian(exponent, 4097, fmin=0.01, random_state=1)
    assert np.array_equal(ours, theirs)


@pytest.mark.parametrize("exponent", [0.0, 1.0, 2.0])
def test_spectral_slope(exponent):
    n = 2 ** 16
    y = powerlaw_psd_gaussian(exponent, (32, n), rng=int(exponent))
    f = np.fft.rfftfreq(n)
    psd = np.mean(np.abs(np.fft.rfft(y, axis=-1)) ** 2, axis=0)
    band = (f > 1e-3) & (f < 0.4)
    slope = np.polyfit(np.log(f[band]), np.log(psd[band]), 1)[0]
    assert abs(slope + exponent) < 0.1


def test_white_noise_unit_variance():
    y = powerlaw_psd_gaussian(0.0, (64, 4096), rng=3)
    assert abs(y.var() - 1.0) < 0.02
    assert abs(y.mean()) < 0.01
