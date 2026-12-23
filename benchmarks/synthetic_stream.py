"""Synthetic long stream for benchmarks: power-law noise plus Ricker and chirp events.

Generated at run time from a seed, so nothing large is stored in the repository. Every event is
placed on all traces with a random per-trace delay of up to `max_delay_sec`, a random centre
frequency, duration and peak SNR against the noise RMS of the trace.

Usage: `from synthetic_stream import synthetic_stream` (benchmarks directory on the path) or
`python synthetic_stream.py` to print the event table.
"""

import numpy as np
import pandas as pd

from cats.common.noise import powerlaw_psd_gaussian


def ricker(t, f0):
    """Ricker wavelet with centre frequency `f0` Hz at times `t` (seconds, zero at the peak)."""
    a = (np.pi * f0 * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def synthetic_stream(n_traces=10, duration_sec=1800.0, fs=500.0, n_events=50, seed=0,
                     noise_exponent=1.0, max_delay_sec=0.5):
    """Noise plus events; returns `(data float32 (n_traces, N), dt_sec, events DataFrame)`.

    Arguments:
        n_traces: number of traces.
        duration_sec: record length in seconds.
        fs: sampling rate in Hz.
        n_events: number of events, half Ricker wavelets and half linear chirps (f0 to 1.5 f0).
        seed: seed of the random generator; the same seed gives the same stream.
        noise_exponent: power-law exponent of the noise spectrum (1 is pink noise).
        max_delay_sec: largest per-trace delay of an event.

    Returns:
        data: float32 array (n_traces, N).
        dt_sec: sampling interval in seconds.
        events: DataFrame with onset_sec, kind, f0_hz, duration_sec, snr per event.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / fs
    n_samples = int(round(duration_sec * fs))
    data = powerlaw_psd_gaussian(noise_exponent, (n_traces, n_samples), rng=rng).astype(np.float32)
    noise_rms = data.std(axis=-1)

    onsets = np.sort(rng.uniform(5.0, duration_sec - 10.0, n_events))
    kinds = np.where(rng.random(n_events) < 0.5, "ricker", "chirp")
    f0 = rng.uniform(5.0, 80.0, n_events)
    durations = rng.uniform(0.3, 3.0, n_events)
    snr = rng.uniform(3.0, 30.0, n_events)

    for k in range(n_events):
        t = np.arange(0.0, durations[k], dt)
        envelope = np.hanning(len(t))
        if kinds[k] == "ricker":
            waveform = ricker(t - durations[k] / 2, f0[k]) * envelope
        else:
            rate = 0.5 * f0[k] / durations[k]  # linear chirp from f0 to 1.5 f0
            waveform = np.sin(2 * np.pi * (f0[k] * t + 0.5 * rate * t ** 2)) * envelope
        waveform /= np.abs(waveform).max()
        delays = rng.uniform(0.0, max_delay_sec, n_traces)
        for m in range(n_traces):
            i0 = int(round((onsets[k] + delays[m]) / dt))
            data[m, i0:i0 + len(t)] += (snr[k] * noise_rms[m] * waveform).astype(np.float32)

    events = pd.DataFrame({"onset_sec": onsets, "kind": kinds, "f0_hz": f0,
                           "duration_sec": durations, "snr": snr})
    return data, dt, events


if __name__ == "__main__":
    x, dt_sec, table = synthetic_stream()
    print(f"data {x.shape} {x.dtype}, dt {dt_sec} s, {len(table)} events")
    print(table.to_string(index=False))
