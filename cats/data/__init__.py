"""Sample data and pretuned CATS models shipped with the package."""

import json
import zipfile
from importlib import resources
from typing import Literal

import numpy as np


def import_sample_data():
    """Bundled sample dataset: dict with `data` (3, 10, 70000) float32, `dt`, `time`, `x`. Synthetic, made by the
    author, no third-party terms (`data/README.md`)."""
    with resources.as_file(resources.files(__package__) / "SampleDataset.zip") as path:
        with zipfile.ZipFile(path) as zf:
            Data = {'data': np.load(zf.open('SampleDataset.npy'))}
            with zf.open('SampleDatasetMeta.json') as f:
                meta = json.load(f)
            Data.update({'dt': float(meta['dt']), 'time': np.asarray(meta['time'], dtype=np.float64),
                         'x': np.asarray(meta['x'], dtype=np.float64)})
    return Data


def load_pretuned_CATS(mode: Literal["detector", "denoiser"] = "denoiser",
                       multitrace: bool = False,
                       time_frequency_base: Literal["STFT", "CWT"] = "STFT",
                       **params):
    """Pretuned CATS model shipped with the package.

    Arguments:
        mode: 'detector' or 'denoiser'.
        multitrace: multi-trace (mCATS) variant.
        time_frequency_base: 'STFT' or 'CWT' (CWT for 'denoiser' only).
        params: parameter overrides applied through `reset_params`, e.g. `dt_sec` of the data.
            STFT models get `stft_backend='fft'` unless given: the models were tuned with the
            'ssqueezepy' backend, whose forward transform 'fft' reproduces bit for bit.

    Returns:
        CATSDetector, CATSDenoiser or CATSDenoiserCWT instance.
    """
    # local import: the package imports this module, so a module-level import would be a cycle
    from cats import CATSDenoiser, CATSDenoiserCWT, CATSDetector

    base = time_frequency_base
    cwt = (base == "CWT")
    name = 'm' * multitrace + "CATS"
    name = "_".join([name, base]) if cwt else name
    filename = "_".join([mode, name])

    if not (mode in ["detector", "denoiser"]):
        raise ValueError(f"Unknown {mode = }, only {['detector', 'denoiser']} are available")
    if not (base in ["STFT", "CWT"]):
        raise ValueError(f"Unknown {time_frequency_base = }, only {['STFT', 'CWT']} are available")
    if (mode == 'detector') and cwt:
        raise ValueError("CWT is available for `denoiser` mode only")

    with resources.as_file(resources.files(__package__) / "pretuned" / f"{filename}.json") as file:
        if mode == 'denoiser':
            cats_model = CATSDenoiser.load(file) if not cwt else CATSDenoiserCWT.load(file)
        else:
            cats_model = CATSDetector.load(file)
        print(f"Successfully loaded a pre-tuned CATS from {file}")

    if not cwt:
        params.setdefault("stft_backend", "fft")
    if params:
        cats_model.reset_params(**params)

    return cats_model
