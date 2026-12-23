"""The estimator of `core.parallel`: the calibration priors, their update and persistence,
pinned values, the worker count and regime choices, and the coroutine runner."""

import asyncio
import json

import pytest

from cats.common import parallel
from cats.core import env_variables


@pytest.fixture
def fresh_calibration(tmp_path, monkeypatch):
    """A calibration with a 6 s import prior, its file in a temporary folder, no pinned values."""
    monkeypatch.setenv(parallel.CALIBRATION_DIR_ENV, str(tmp_path))
    monkeypatch.delenv(env_variables._POOL_STARTUP_NAME, raising=False)
    monkeypatch.delenv(env_variables._POOL_CONTENTION_NAME, raising=False)
    calibration = parallel.Calibration()
    calibration.import_seconds = 6.0
    monkeypatch.setattr(parallel, "calibration", calibration)
    return calibration


def test_priors_come_from_the_import_time(fresh_calibration):
    c = fresh_calibration
    assert c.startup_seconds(1) == 6.0
    assert c.startup_seconds(2) == pytest.approx(6.0 * (1 + parallel.STARTUP_PER_WORKER_PRIOR))
    assert c.startup_seconds(4) > c.startup_seconds(2)
    assert c.contention_factor(4) == parallel.CONTENTION_PRIOR
    c.import_seconds = None
    assert c.startup_seconds(1) == parallel.IMPORT_SECONDS_FALLBACK


def test_measurements_replace_the_priors_and_persist(fresh_calibration):
    c = fresh_calibration
    c.record(2, startup_seconds=3.0, contention=1.1)
    assert c.startup_seconds(2) == 3.0 and c.contention_factor(2) == 1.1
    c.record(2, startup_seconds=5.0, contention=1.5)  # moving average
    assert c.startup_seconds(2) == pytest.approx(4.0) and c.contention_factor(2) == pytest.approx(1.3)
    assert c.startup_seconds(4) == pytest.approx(6.0 * (1 + 3 * parallel.STARTUP_PER_WORKER_PRIOR))  # untouched
    saved = json.loads(parallel.calibration_path().read_text())[parallel.machine_key()]
    assert saved["startup"]["files:2"] == pytest.approx(4.0) and saved["import_seconds"] == 6.0
    again = parallel.Calibration()  # a new session reads the file
    assert again.startup_seconds(2) == pytest.approx(4.0) and again.contention_factor(2) == pytest.approx(1.3)


def test_kinds_and_warmup_are_separate(fresh_calibration):
    """Figure pools pay the plotting imports on top of the package import: their prior carries the warm-up the
    caller measured, and their measurements do not touch the file pools' values."""
    c = fresh_calibration
    assert c.startup_seconds(2, kind="figures", warmup=7.0) == pytest.approx(c.startup_seconds(2) + 7.0)
    c.record(2, startup_seconds=19.0, contention=1.0, kind="figures")
    assert c.startup_seconds(2, kind="figures", warmup=7.0) == 19.0  # measured: the warm-up is inside
    assert c.startup_seconds(2) == pytest.approx(6.0 * (1 + parallel.STARTUP_PER_WORKER_PRIOR))  # files untouched
    assert parallel.choose_workers(30, 0.55, cpus=8, kind="figures", warmup=7.0) == 1  # 30 windows: the loop
    assert parallel.choose_workers(300, 0.55, cpus=8, kind="figures", warmup=7.0) > 1  # 300 windows: a pool


def test_pinned_values_win_and_are_never_overwritten(fresh_calibration, monkeypatch):
    c = fresh_calibration
    env_variables.set_pool_startup_seconds(1.0)
    env_variables.set_pool_contention(1.0)
    c.record(2, startup_seconds=9.0, contention=2.0)
    assert c.startup_seconds(2) == 1.0 and c.contention_factor(2) == 1.0 and c.startup == {} and c.contention == {}
    env_variables.set_pool_startup_seconds(None)
    env_variables.set_pool_contention(None)
    assert env_variables.get_pool_startup_seconds() is None and c.contention_factor(2) == parallel.CONTENTION_PRIOR


def test_choose_workers_thresholds(fresh_calibration):
    # 6 s import prior, 0.6 s per window (the sample's windows), 8 CPUs: up to 4 workers
    assert parallel.choose_workers(2, 0.6, cpus=8) == 1     # the sample's two windows never start a pool
    assert parallel.choose_workers(10, 0.6, cpus=8) == 1
    assert parallel.choose_workers(60, 0.6, cpus=8) == 4    # the fastest pool, not the smallest winning one
    assert parallel.choose_workers(200, 0.6, cpus=8) == 4
    assert parallel.choose_workers(200, 0.6, cpus=4) == 2   # half the CPUs at most
    assert parallel.choose_workers(200, 0.001, cpus=8) == 1  # 0.2 s of work is never worth a pool


def test_choose_regime_on_the_measured_cases(fresh_calibration):
    # per-file read and process times measured on a laptop, 7 files after the first
    assert parallel.choose_regime(7, 0.02, 0.39, cpus=8) == ("sequential", None)  # 15-minute .npy: nothing to overlap
    assert parallel.choose_regime(7, 0.52, 0.37, cpus=8) == ("asyncio", None)     # miniSEED: reads as slow as detecting
    assert parallel.choose_regime(7, 1.0, 0.36, cpus=8) == ("asyncio", None)      # slow storage
    assert parallel.choose_regime(60, 0.02, 2.0, cpus=8)[0] == "processes"        # a long batch of heavy files
    assert parallel.choose_regime(0, 0.5, 0.5, cpus=8) == ("sequential", None)


def test_run_coroutine_inside_and_outside_a_loop():
    async def value():
        await asyncio.sleep(0)
        return 7

    assert parallel.run_coroutine(value()) == 7

    async def nested():
        return parallel.run_coroutine(value())  # a running loop: the helper thread runs it

    assert asyncio.run(nested()) == 7

    async def failing():
        raise ValueError("inside")

    with pytest.raises(ValueError, match="inside"):
        parallel.run_coroutine(failing())
