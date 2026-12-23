"""Synthetic streams with ground truth for the accuracy benchmark.

Pink noise plus Ricker and linear-chirp events whose onset, centre frequency, duration and SNR are
known per event and per trace. SNR is the peak amplitude of the event over the noise RMS of the
trace. Every event appears on all traces with a per-trace delay of up to `max_delay_sec`; the
clean events are kept separately so a denoised trace can be compared with them.
"""

import dataclasses

import numpy as np
import pandas as pd

from cats.common.noise import powerlaw_psd_gaussian


@dataclasses.dataclass
class SyntheticEvents:
    data: np.ndarray        # float32 (n_traces, n_samples): noise plus events
    clean: np.ndarray       # float32 (n_traces, n_samples): the events alone
    dt_sec: float
    noise_rms: np.ndarray   # (n_traces,)
    events: pd.DataFrame    # one row per event: event_id, kind, onset_sec (nominal), f0_hz, duration_sec, snr
    arrivals: pd.DataFrame  # one row per event and trace: event_id, trace, onset_sec, duration_sec, snr, kind

    @property
    def fs(self):
        return 1.0 / self.dt_sec

    def noise_intervals_sec(self, n_max=10, margin_sec=3.0):
        """Gaps between consecutive events, `(start, end)` in seconds, for noise models of the baselines."""
        ev = self.events.sort_values("onset_sec")
        gaps = []
        previous_end = 1.0
        for _, row in ev.iterrows():
            start = previous_end + margin_sec
            end = float(row["onset_sec"]) - margin_sec
            if end - start >= 2 * margin_sec:
                gaps.append((start, end))
            previous_end = float(row["onset_sec"]) + float(row["duration_sec"]) + 0.5  # the largest per-trace delay
        return gaps[:n_max]


def ricker(t, f0):
    """Ricker wavelet with centre frequency `f0` Hz at times `t` (seconds, zero at the peak)."""
    a = (np.pi * f0 * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def make_stream(n_traces=10, duration_sec=1800.0, fs=500.0, n_events=60, snr_grid=None, seed=0,
                noise_exponent=1.0, max_delay_sec=0.5, min_gap_sec=15.0):
    """A stream of `n_events` events with SNRs from `snr_grid` (default `geomspace(1, 50, 12)`, each value
    used the same number of times), onsets at least `min_gap_sec` apart, reproducible from `seed`."""
    rng = np.random.default_rng(seed)
    snr_grid = np.geomspace(1.0, 50.0, 12) if snr_grid is None else np.asarray(snr_grid, dtype=float)
    dt = 1.0 / fs
    n_samples = int(round(duration_sec * fs))
    slot = (duration_sec - 30.0) / n_events
    assert slot >= min_gap_sec, f"{n_events} events need {n_events * min_gap_sec + 30:.0f} s, the stream has {duration_sec:.0f} s"

    noise = powerlaw_psd_gaussian(noise_exponent, (n_traces, n_samples), rng=rng).astype(np.float32)
    noise_rms = noise.std(axis=-1)
    clean = np.zeros_like(noise)

    snr = rng.permutation(np.resize(snr_grid, n_events))
    onsets = 15.0 + slot * np.arange(n_events) + rng.uniform(-0.2 * slot, 0.2 * slot, n_events)
    kinds = np.where(rng.random(n_events) < 0.5, "ricker", "chirp")
    f0 = rng.uniform(5.0, 80.0, n_events)
    durations = rng.uniform(0.3, 3.0, n_events)
    arrivals = []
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
            onset = onsets[k] + delays[m]
            i0 = int(round(onset / dt))
            clean[m, i0:i0 + len(t)] += (snr[k] * noise_rms[m] * waveform).astype(np.float32)
            arrivals.append({"event_id": k, "trace": m, "onset_sec": onset, "duration_sec": durations[k],
                             "snr": snr[k], "kind": kinds[k], "f0_hz": f0[k]})
    events = pd.DataFrame({"event_id": np.arange(n_events), "kind": kinds, "onset_sec": onsets, "f0_hz": f0,
                           "duration_sec": durations, "snr": snr})
    return SyntheticEvents(data=noise + clean, clean=clean, dt_sec=dt, noise_rms=noise_rms, events=events,
                           arrivals=pd.DataFrame(arrivals))
