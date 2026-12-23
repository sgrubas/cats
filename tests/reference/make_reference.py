"""Regenerate the numerical regression references in tests/reference/.

Usage (from the repository root):
    python tests/reference/make_reference.py

Rule: references are regenerated only in a commit whose message names the intended numerical
change; the CSV diff is reviewed; never regenerate to silence an unexplained failure; CI never
runs this script.
"""

import datetime as dt
import importlib.resources
import json
import pathlib
import platform
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numba  # noqa: E402
import obspy  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import ssqueezepy  # noqa: E402

import cats  # noqa: E402
from cats.stages.phaseseparation import TopoPhaseSeparator1D, TopoPhaseSeparator2D  # noqa: E402
from tests.regression_utils import (BLOCK_LEN, REF_DIR, RTOL, WINDOW_TRACES, block_rms,  # noqa: E402
                                    catalog_table, event_windows_samples, intervals_table, load_model,
                                    picks_table, sha256_of)


def main():
    sample = cats.import_sample_data()
    x, dt_sec = sample["data"], float(sample["dt"])
    n_samples = x.shape[-1]

    detector = load_model("detector", dt_sec)
    detection = detector.detect(x, verbose=False, full_info=True)
    windows = event_windows_samples(detection, pad_samples=int(detector.stft_window_len), n_samples=n_samples)
    if len(windows) != 3:
        sys.exit(f"expected 3 merged event windows on the sample data, got {len(windows)}: {windows}")

    # the topological phase separators on the first trace: the phases as catalog rows
    separated = {}
    for name, separator_class in (("2d", TopoPhaseSeparator2D), ("1d", TopoPhaseSeparator1D)):
        separator = separator_class(dt_sec=dt_sec, on_distribution_name="spectrogram_SNR", infer_params_from_cats=True)
        separated[name] = load_model("detector", dt_sec, phase_separation=separator).detect(x[0, :1], verbose=False)

    denoiser = load_model("denoiser", dt_sec)
    denoised = denoiser.denoise(x, verbose=False).signal_denoised
    denoiser_cwt = load_model("denoiser", dt_sec, base="CWT")
    denoised_cwt = denoiser_cwt.denoise(x[:, 0, :], verbose=False).signal_denoised

    REF_DIR.mkdir(exist_ok=True)
    intervals_table(detection).to_csv(REF_DIR / "detector_intervals.csv", index=False, float_format="%.17g")
    picks_table(detection).to_csv(REF_DIR / "detector_picks.csv", index=False, float_format="%.17g")
    catalog_table(detection.cluster_catalogs).to_csv(REF_DIR / "detector_catalog.csv", index=False,
                                                     float_format="%.17g")
    for name, result in separated.items():
        catalog_table(result.cluster_catalogs).to_csv(REF_DIR / f"phases_{name}_catalog.csv", index=False,
                                                      float_format="%.17g")

    arrays = {"stft_block_rms": block_rms(denoised), "cwt_block_rms": block_rms(denoised_cwt)}
    for w, (a, b) in enumerate(windows):
        arrays[f"stft_w{w}"] = np.stack([denoised[i, j, a:b] for i, j in WINDOW_TRACES])
        arrays[f"cwt_w{w}"] = denoised_cwt[:, a:b]
    np.savez_compressed(REF_DIR / "denoiser_windows.npz", **arrays)

    data_dir = importlib.resources.files("cats.data")
    meta = {
        "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "system": platform.system(),
        "numba_threads": numba.get_num_threads(),
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "numba": numba.__version__,
                     "pandas": pd.__version__, "obspy": obspy.__version__, "ssqueezepy": ssqueezepy.__version__,
                     "cats": cats.__version__},
        "sha256": {"SampleDataset.zip": sha256_of(data_dir / "SampleDataset.zip"),
                   "detector_CATS.json": sha256_of(data_dir / "pretuned" / "detector_CATS.json"),
                   "denoiser_CATS.json": sha256_of(data_dir / "pretuned" / "denoiser_CATS.json"),
                   "denoiser_CATS_CWT.json": sha256_of(data_dir / "pretuned" / "denoiser_CATS_CWT.json")},
        "dt_sec": dt_sec,
        "data_shape": list(x.shape),
        "stft_hop_len": int(detector.stft_hop_len),
        "stft_window_len": int(detector.stft_window_len),
        "windows_samples": windows,
        "window_traces": WINDOW_TRACES,
        "block_len": BLOCK_LEN,
        "stages": list(detection.history.history),
        "phases": {"data": "x[0, :1]", "separators": {  # the separators' JSON-able fields (the callables left out)
            name: {k: v for k, v in r.main_params["phase_separation"].model_dump(exclude={"counter"}).items()
                   if isinstance(v, (int, float, str, bool, list, type(None)))} for name, r in separated.items()}},
        "rtol": RTOL,
    }
    (REF_DIR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    sizes = {p.name: p.stat().st_size for p in REF_DIR.iterdir() if p.suffix in (".csv", ".npz", ".json")}
    print("reference written:", sizes, f"total {sum(sizes.values()) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
