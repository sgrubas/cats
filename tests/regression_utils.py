"""Shared helpers for the numerical regression suite and its reference generator."""

import hashlib
import json
import pathlib

import numpy as np
import pandas as pd

import cats

REF_DIR = pathlib.Path(__file__).parent / "reference"
BLOCK_LEN = 700  # samples per block for the block-RMS summary of denoised traces
WINDOW_TRACES = [(0, 0), (1, 5), (2, 9)]  # (station, channel) traces stored for the STFT denoiser

# Catalog column tiers. A: integer identifiers, exact. B: grid-aligned times and frequencies,
# reproduced exactly by the same code, rtol 1e-6. D: higher moments and entropies, rtol 1e-3.
# Everything else is tier C, rtol 1e-4 (float32 pipeline).
TIER_A = ["Component", "Station", "Event_ID", "Cluster_ID", "Interval_ID", "Nonzero_Bins"]
TIER_B = ["Time_start_sec", "Time_end_sec", "Time_duration_sec", "Time_SNR_peak_sec", "Time_peak_sec",
          "Frequency_start_Hz", "Frequency_end_Hz", "Frequency_bandwidth_Hz", "Frequency_SNR_peak_Hz",
          "Frequency_peak_Hz", "Interval_start_sec", "Interval_end_sec"]
TIER_D_SUFFIXES = ("_skewness", "_kurtosis", "_entropy", "_flatness",
                   "_skewness_sec", "_kurtosis_sec", "_entropy_sec", "_flatness_sec",
                   "_skewness_Hz", "_kurtosis_Hz", "_entropy_Hz", "_flatness_Hz")
RTOL = {"A": 0.0, "B": 1e-6, "C": 1e-4, "D": 1e-3}


def column_tier(name):
    if name in TIER_A:
        return "A"
    if name in TIER_B:
        return "B"
    if name.endswith(TIER_D_SUFFIXES):
        return "D"
    return "C"


def load_model(kind, dt_sec, base="STFT", **params):
    """Pretuned model with the sample data's dt, the default 'fft' STFT backend, and overrides.

    The pretuned models carry `stft_backend='ssqueezepy'`; the references were generated with
    it, and running the suite on 'fft' is the end-to-end parity check of the two backends.
    """
    model = cats.load_pretuned_CATS(kind, time_frequency_base=base)
    overrides = dict(dt_sec=dt_sec)
    if base == "STFT":
        overrides["stft_backend"] = "fft"
    overrides.update(params)
    model.reset_params(**overrides)
    return model


def merge_intervals(intervals_sec, gap_sec):
    """Union of [start, end] intervals across traces, merging those closer than gap_sec."""
    pairs = sorted((float(a), float(b)) for a, b in intervals_sec)
    merged = []
    for a, b in pairs:
        if merged and a - merged[-1][1] < gap_sec:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def event_windows_samples(detection, pad_samples, n_samples):
    """Sample windows around every merged event of a detection result, padded on both sides."""
    all_intervals = [iv for ind in np.ndindex(detection.detected_intervals.shape)
                     for iv in np.asarray(detection.detected_intervals[ind]).reshape(-1, 2)]
    merged = merge_intervals(all_intervals, gap_sec=1.0)
    dt = detection.dt_sec
    return [[max(int(round(a / dt)) - pad_samples, 0), min(int(round(b / dt)) + pad_samples, n_samples)]
            for a, b in merged]


def block_rms(x, block_len=BLOCK_LEN):
    n = (x.shape[-1] // block_len) * block_len
    blocks = x[..., :n].reshape(x.shape[:-1] + (-1, block_len)).astype(np.float64)
    return np.sqrt((blocks ** 2).mean(-1))


def intervals_table(detection):
    """One row per detected interval; values as float64 so CSV round trips reproduce them exactly."""
    rows = []
    for ind in np.ndindex(detection.detected_intervals.shape):
        for k, (a, b) in enumerate(np.asarray(detection.detected_intervals[ind], dtype=np.float64).reshape(-1, 2)):
            rows.append({"ind": "_".join(map(str, ind)), "k": k, "start_sec": float(a), "end_sec": float(b)})
    return pd.DataFrame(rows, columns=["ind", "k", "start_sec", "end_sec"])


def picks_table(detection):
    """One row per pick with its feature columns f0, f1, ... as float64."""
    rows = []
    for ind in np.ndindex(detection.picked_features.shape):
        feats = np.asarray(detection.picked_features[ind], dtype=np.float64)
        for k, row in enumerate(feats.reshape(-1, feats.shape[-1]) if feats.size else []):
            rows.append({"ind": "_".join(map(str, ind)), "k": k,
                         **{f"f{j}": float(v) for j, v in enumerate(row)}})
    return pd.DataFrame(rows)


def catalog_table(catalog):
    """Cluster catalog with its (multi-)index turned into leading integer columns."""
    return catalog.reset_index()


def sha256_of(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def load_reference(ref_dir=REF_DIR):
    ref_dir = pathlib.Path(ref_dir)

    def read(name):  # exact float64 round trip of the %.17g values written by make_reference.py
        return pd.read_csv(ref_dir / name, float_precision="round_trip")

    return {
        "meta": json.loads((ref_dir / "meta.json").read_text(encoding="utf-8")),
        "intervals": read("detector_intervals.csv"),
        "picks": read("detector_picks.csv"),
        "catalog": read("detector_catalog.csv"),
        "phases_2d": read("phases_2d_catalog.csv"),
        "phases_1d": read("phases_1d_catalog.csv"),
        "denoiser": dict(np.load(ref_dir / "denoiser_windows.npz")),
    }
