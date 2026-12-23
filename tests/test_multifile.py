"""`detect_on_files` and `denoise_on_files` in every `concurrency` regime: the same result
files from the loop, the coroutine pipeline and the process pool, and the automatic choice."""

import numpy as np
import pytest
from scipy.io import savemat

import cats
from cats.baseclass import CATSResult
from cats.common import parallel
from cats.common.noise import powerlaw_psd_gaussian
from tests.regression_utils import load_model

FS = 500.0


def ricker_events(duration_sec, n_events, seed):
    """A short pink-noise stream with Ricker events, `(1, 3, N)` float32."""
    rng = np.random.default_rng(seed)
    n = int(duration_sec * FS)
    data = powerlaw_psd_gaussian(1.0, (3, n), rng=rng).astype(np.float32)
    t = np.arange(-0.25, 0.25, 1 / FS)
    wavelet = (1 - 2 * (np.pi * 12 * t) ** 2) * np.exp(-(np.pi * 12 * t) ** 2)
    for onset in np.linspace(3.0, duration_sec - 3.0, n_events):
        i0 = int(onset * FS)
        data[:, i0:i0 + len(wavelet)] += 20 * data.std() * wavelet
    return data[None]


@pytest.fixture(scope="module")
def data_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("streams")
    for k in range(4):
        savemat(folder / f"stream_{k}.mat", {"data": ricker_events(20.0, 2, seed=k)})
    return folder


@pytest.fixture(autouse=True)
def isolated_calibration(tmp_path, monkeypatch):
    monkeypatch.setenv(parallel.CALIBRATION_DIR_ENV, str(tmp_path / "calibration"))
    monkeypatch.setattr(parallel, "calibration", parallel.Calibration())


def load_results(folder):
    return {path.name: CATSResult.load(path) for path in sorted(folder.glob("*.npz"))}


def intervals_of(result):
    """The deliverable to compare: the denoised traces of a denoising result, the intervals of a detection."""
    denoised = getattr(result, "signal_denoised", None)
    return denoised if denoised is not None else result.detected_intervals


def same_results(a, b):
    assert list(a) == list(b) and a
    for name in a:
        va, vb = intervals_of(a[name]), intervals_of(b[name])
        if isinstance(va, np.ndarray) and va.dtype == object:
            for ia, ib in zip(va.ravel(), vb.ravel()):
                assert np.array_equal(ia, ib)
        else:
            assert np.allclose(va, vb)


def test_every_regime_writes_the_same_detections(data_folder, tmp_path):
    detector = load_model("detector", 1 / FS)
    written = {}
    for regime, workers in (("sequential", "auto"), ("asyncio", "auto"), ("processes", 2), ("auto", "auto")):
        out = tmp_path / regime
        used = detector.detect_on_files(str(data_folder), "mat", result_folder=str(out), concurrency=regime,
                                        workers=workers)
        assert used == regime or regime == "auto"
        written[regime] = load_results(out)
        assert len(written[regime]) == 4
    for regime in ("asyncio", "processes", "auto"):
        same_results(written["sequential"], written[regime])
    assert parallel.calibration.startup.get("files:2") is not None  # the pool run calibrated the start-up


def test_denoiser_pipeline_matches_the_loop(data_folder, tmp_path):
    denoiser = load_model("denoiser", 1 / FS)
    loop = denoiser.denoise_on_files(str(data_folder), "mat", result_folder=str(tmp_path / "loop"), concurrency="sequential")
    pipe = denoiser.denoise_on_files(str(data_folder), "mat", result_folder=str(tmp_path / "pipe"), concurrency="asyncio")
    assert (loop, pipe) == ("sequential", "asyncio")
    same_results(load_results(tmp_path / "loop"), load_results(tmp_path / "pipe"))


def test_auto_stays_sequential_for_tiny_files(data_folder, tmp_path):
    """20 s files detect in a few milliseconds: no pool and no pipeline can pay, nothing is spawned."""
    detector = load_model("detector", 1 / FS)
    used = detector.detect_on_files(str(data_folder), "mat", result_folder=str(tmp_path / "auto"), concurrency="auto")
    assert used == "sequential" and parallel.calibration.startup == {}


def test_bad_regime_rejected(data_folder, tmp_path):
    detector = load_model("detector", 1 / FS)
    with pytest.raises(ValueError, match="concurrency"):
        detector.detect_on_files(str(data_folder), "mat", result_folder=str(tmp_path / "x"), concurrency="threads")
