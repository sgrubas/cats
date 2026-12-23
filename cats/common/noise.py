"""Gaussian noise with a power-law spectrum, S(f) ~ 1 / f ** exponent (Timmer and Koenig, 1995).

Same construction and random-draw order as `colorednoise.powerlaw_psd_gaussian` 2.2.0, so the
output is identical for the same seed.
"""

import numpy as np


def powerlaw_psd_gaussian(exponent, size, fmin=0.0, rng=None):
    """Noise with power spectrum proportional to `f ** -exponent` along the last axis.

    Arguments:
        exponent: 0 white, 1 pink (flicker), 2 brown; any real value.
        size: number of samples, or shape whose last axis is time.
        fmin: low-frequency cutoff in cycles per sample within [0, 0.5]; the spectrum is flat
            below it. 0 means the lowest resolvable frequency, 1 / samples.
        rng: seed, `numpy.random.Generator` or `numpy.random.RandomState`; None draws a fresh
            generator.

    Returns:
        float64 array of shape `size`, unit variance in the white case.
    """
    size = [int(size)] if np.isscalar(size) else [int(s) for s in size]
    samples = size[-1]
    if not 0 <= fmin <= 0.5:
        raise ValueError(f"fmin must be within [0, 0.5], got {fmin}")
    fmin = max(fmin, 1.0 / samples)

    f = np.fft.rfftfreq(samples)
    s_scale = f.copy()
    cutoff = int(np.sum(s_scale < fmin))
    if cutoff and cutoff < len(s_scale):
        s_scale[:cutoff] = s_scale[cutoff]
    s_scale = s_scale ** (-exponent / 2.0)

    weights = s_scale[1:].copy()
    weights[-1] *= (1 + (samples % 2)) / 2.0  # Nyquist bin counts once for even lengths
    sigma = 2 * np.sqrt(np.sum(weights ** 2)) / samples

    size[-1] = len(f)
    s_scale = s_scale[(np.newaxis,) * (len(size) - 1) + (Ellipsis,)]
    if not isinstance(rng, (np.random.Generator, np.random.RandomState)):
        rng = np.random.default_rng(rng)
    real = rng.normal(scale=s_scale, size=size)
    imag = rng.normal(scale=s_scale, size=size)
    if not (samples % 2):
        imag[..., -1] = 0
        real[..., -1] *= np.sqrt(2)
    imag[..., 0] = 0
    real[..., 0] *= np.sqrt(2)

    return np.fft.irfft(real + 1j * imag, n=samples, axis=-1) / sigma
