"""Scores of detections and denoisings against the ground truth of `generate.SyntheticEvents`.

Detection: every (event, trace) arrival is a truth; a detected interval whose start lies within
`tolerance_sec` of the arrival's onset matches it (one-to-one, `core.association.MatchSequences`).
Recall is per SNR bin (every arrival has an SNR), precision and F1 over the stream (a false alarm
has no SNR), the onset error (matched start minus true onset) per bin as median and 90th
percentile of its absolute value.

Denoising: per arrival, the window from the onset minus `margin_sec` to the onset plus the duration
plus `margin_sec`; the signal-to-residual SNR `10 log10(||clean||^2 / ||y - clean||^2)` of the
input and of the output (gain in dB) and the correlation of the output with the clean waveform.
"""

import numpy as np
import pandas as pd

from cats.stages.association import MatchSequences


def snr_bin(values, grid):
    """Nearest grid value of every SNR, as the bin label."""
    grid = np.asarray(grid, dtype=float)
    return grid[np.abs(np.log(np.asarray(values, dtype=float))[:, None] - np.log(grid)[None, :]).argmin(axis=1)]


def detection_scores(result, stream, tolerance_sec=1.0, grid=None):
    """Per-bin recall and onset errors, and the stream-level confusion counts of a detection result."""
    grid = np.unique(stream.events["snr"]) if grid is None else grid
    arrivals = stream.arrivals
    rows, false_alarms = [], 0
    per_trace = np.asarray(result.detected_intervals, dtype=object).reshape(-1)  # (traces,) or (traces, 1)
    assert len(per_trace) == stream.data.shape[0], f"{len(per_trace)} interval sets for {stream.data.shape[0]} traces"
    for m in range(stream.data.shape[0]):
        truth = arrivals[arrivals["trace"] == m].sort_values("onset_sec")
        intervals = np.asarray(per_trace[m]).reshape(-1, 2)
        starts = np.sort(intervals[:, 0]) if len(intervals) else np.zeros(0)
        true_onsets = truth["onset_sec"].to_numpy()
        matched_start = np.full(len(true_onsets), np.nan)
        if len(starts) and len(true_onsets):
            pairs = MatchSequences(true_onsets, starts, max_dist=tolerance_sec, verbose=False).reshape(2, -1)
            ok = np.isfinite(pairs[0]) & np.isfinite(pairs[1])
            for t_true, t_pred in zip(pairs[0][ok], pairs[1][ok]):
                matched_start[np.argmin(np.abs(true_onsets - t_true))] = t_pred
            false_alarms += int(np.isnan(pairs[0]).sum())
        else:
            false_alarms += len(starts)
        for (_, row), start in zip(truth.iterrows(), matched_start):
            rows.append({"trace": m, "event_id": row["event_id"], "snr": row["snr"], "kind": row["kind"],
                         "f0_hz": row["f0_hz"], "detected": np.isfinite(start),
                         "onset_error_sec": start - row["onset_sec"] if np.isfinite(start) else np.nan})
    table = pd.DataFrame(rows)
    table["snr_bin"] = snr_bin(table["snr"], grid)
    per_bin = table.groupby("snr_bin").agg(
        n=("detected", "size"), recall=("detected", "mean"),
        onset_error_median_sec=("onset_error_sec", lambda e: np.nanmedian(e) if e.notna().any() else np.nan),
        onset_error_p90_abs_sec=("onset_error_sec", lambda e: np.nanpercentile(np.abs(e), 90) if e.notna().any() else np.nan),
    ).reset_index()
    tp = int(table["detected"].sum())
    fn = int(len(table) - tp)
    precision = tp / max(tp + false_alarms, 1)
    recall = tp / max(tp + fn, 1)
    summary = {"tp": tp, "fp": false_alarms, "fn": fn, "precision": precision, "recall": recall,
               "f1": 2 * precision * recall / max(precision + recall, 1e-12),
               "onset_error_median_sec": float(np.nanmedian(table["onset_error_sec"])) if tp else np.nan}
    for kind, group in table.groupby("kind"):  # the event kinds differ in bandwidth, which a detector's cluster limits see
        summary[f"recall_{kind}"] = float(group["detected"].mean())
    return per_bin, summary, table


def _window(stream, row, margin_sec):
    fs = stream.fs
    a = max(int((row["onset_sec"] - margin_sec) * fs), 0)
    b = min(int((row["onset_sec"] + row["duration_sec"] + margin_sec) * fs), stream.data.shape[-1])
    return int(row["trace"]), a, b


def signal_to_residual_db(y, clean):
    residual = np.sum((y - clean) ** 2)
    return 10.0 * np.log10(np.sum(clean ** 2) / max(residual, 1e-30))


def denoising_scores(result, stream, margin_sec=1.0, grid=None):
    """Per-bin medians of the input and output signal-to-residual SNR, the gain and the correlation."""
    grid = np.unique(stream.events["snr"]) if grid is None else grid
    denoised = np.asarray(result.signal_denoised, dtype=np.float64).reshape(stream.data.shape)
    rows = []
    for _, row in stream.arrivals.iterrows():
        m, a, b = _window(stream, row, margin_sec)
        clean = stream.clean[m, a:b].astype(np.float64)
        x = stream.data[m, a:b].astype(np.float64)
        y = denoised[m, a:b]
        corr = np.corrcoef(y, clean)[0, 1] if y.std() > 0 and clean.std() > 0 else 0.0
        rows.append({"trace": m, "event_id": row["event_id"], "snr": row["snr"],
                     "snr_in_db": signal_to_residual_db(x, clean), "snr_out_db": signal_to_residual_db(y, clean),
                     "correlation": corr})
    table = pd.DataFrame(rows)
    table["gain_db"] = table["snr_out_db"] - table["snr_in_db"]
    table["snr_bin"] = snr_bin(table["snr"], grid)
    per_bin = table.groupby("snr_bin").agg(n=("gain_db", "size"), snr_in_db=("snr_in_db", "median"),
                                           snr_out_db=("snr_out_db", "median"), gain_db=("gain_db", "median"),
                                           correlation=("correlation", "median")).reset_index()
    summary = {"gain_db": float(table["gain_db"].median()), "correlation": float(table["correlation"].median()),
               "snr_in_db": float(table["snr_in_db"].median()), "snr_out_db": float(table["snr_out_db"].median())}
    return per_bin, summary, table


def long_format(method, seed, per_bin, summary):
    """Rows `(method, seed, snr_bin, metric, value)` from a per-bin table and a summary dict."""
    rows = []
    for _, row in per_bin.iterrows():
        for metric, value in row.items():
            if metric != "snr_bin":
                rows.append({"method": method, "seed": seed, "snr_bin": row["snr_bin"], "metric": metric, "value": value})
    for metric, value in summary.items():
        rows.append({"method": method, "seed": seed, "snr_bin": np.nan, "metric": metric, "value": value})
    return rows
