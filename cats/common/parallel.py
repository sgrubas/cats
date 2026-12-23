"""Automatic parallelism for batches: when a process pool pays, how many workers, and
whether the coroutine pipeline beats the plain loop for many files.

Measured on an 8-core Windows machine: a spawned worker costs the interpreter plus the package import (6.4 s for 2 workers, 8 to 10 s for 4,
importing in parallel), warm workers reach 2.5 to 3.6x on 4 cores (not 4x), and reads overlapped with the
detection pay only when reading is as slow as detecting. The two machine numbers the estimator needs, the
start-up of a pool of `w` workers and the contention of `w` workers sharing the machine, are not
constants of the code: the prior comes from the package's own import time (measured on every import by
`cats/__init__.py`), every pool run measures itself, and the results are kept per machine in
`~/.cats/parallel_calibration.json` (`CATS_CALIBRATION_DIR` moves the folder). Pinned values
(`env_variables.set_pool_startup_seconds`, `set_pool_contention`) win over both.

The pool always uses the `spawn` start method: Windows and macOS spawn anyway, and on Linux the default
`fork` copies a process that has run numba's parallel kernels, which its threading layers do not support.
Scripts therefore need the `if __name__ == '__main__':` guard on every platform; notebooks do not, because
the worker functions live in the package.
"""

import asyncio
import json
import multiprocessing
import os
import platform
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from cats.common.env import (get_max_memory_available_for_cats, set_max_memory_for_cats, get_pool_startup_seconds,
                             get_pool_contention)
from cats.common.progress import tqdm

# Policy margin: a pool or the pipeline must be predicted this much faster than the alternative before it
# is chosen; predicted gains inside the measurement noise are not worth a second code path.
POOL_MIN_GAIN = 0.2
# Prior for the extra start-up per additional worker, as a fraction of the import time: 2 workers
# 6.4 s and 4 workers 9 s for a 5.7 s import (workers importing in parallel). Replaced by the machine's own
# measurement after its first pool run.
STARTUP_PER_WORKER_PRIOR = 0.19
# Prior for the contention of workers sharing the machine: 4 warm workers reached 2.5 to 3.6x,
# i.e. the work took about 1.3 times the ideal `sum / workers`. Replaced after the first run.
CONTENTION_PRIOR = 1.3
# Import time assumed when the package did not time its own import (a module imported on its own):
# 5.7 s on a laptop, rounded up.
IMPORT_SECONDS_FALLBACK = 6.0
# Policy: a new measurement counts as much as all earlier ones, so a machine change is followed within
# two pool runs while a single odd run does not overturn the history.
CALIBRATION_WEIGHT = 0.5
# Policy: the contention of a run is recorded only when its work (the warm sequential time of all tasks) is at
# least this long; below it the pool's wall time is scheduling and pickling overhead, not contention (8 files
# of 0.07 s gave a "contention" of 2.3).
MIN_WORK_FOR_CONTENTION_SEC = 5.0
CALIBRATION_FILE = "parallel_calibration.json"
CALIBRATION_DIR_ENV = "CATS_CALIBRATION_DIR"


def calibration_path():
    folder = os.environ.get(CALIBRATION_DIR_ENV) or (Path.home() / ".cats")
    return Path(folder) / CALIBRATION_FILE


def machine_key():
    """Calibration entries are per machine, operating system and Python version."""
    return f"{platform.node()}-{platform.system()}-py{sys.version_info.major}.{sys.version_info.minor}"


class Calibration:
    """Start-up and contention of a pool of `w` workers on this machine: the prior from the import time until
    measured, then the moving average of the measurements, persisted in the calibration file.

    Values are kept per `kind` of pool: `'files'` (workers import the package and run a model) and `'figures'`
    (workers also import the plotting libraries and draw a first figure, about 7 s more), keyed
    `"<kind>:<workers>"`. Until a kind is measured, its prior is the import-time prior plus the `warmup` the
    caller measured in this process (its first call against its second: the same libraries and caches a
    worker will load)."""

    def __init__(self):
        self.import_seconds = None  # set by `cats/__init__.py`
        self.startup = {}           # "kind:workers" -> seconds
        self.contention = {}        # "kind:workers" -> factor
        self._loaded = False

    @staticmethod
    def key(kind, workers):
        return f"{kind}:{int(workers)}"

    # -- file
    def load(self):
        """Reads this machine's entry of the calibration file once (later calls return at once)."""
        if self._loaded:
            return
        self._loaded = True
        try:
            entry = json.loads(calibration_path().read_text(encoding="utf-8")).get(machine_key(), {})
        except (OSError, ValueError):
            return
        self.startup = {str(k): float(v) for k, v in entry.get("startup", {}).items() if ":" in str(k)}
        self.contention = {str(k): float(v) for k, v in entry.get("contention", {}).items() if ":" in str(k)}

    def save(self):
        """Writes this machine's entry; the file is a cache, an unwritable home is not an error."""
        path = calibration_path()
        try:
            data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except (OSError, ValueError):
            data = {}
        data[machine_key()] = {"startup": dict(self.startup), "contention": dict(self.contention),
                               "import_seconds": self.import_seconds}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=1), encoding="utf-8")
        except OSError:
            pass

    # -- values
    def startup_seconds(self, workers, kind="files", warmup=0.0):
        """Measured for this kind and pool size if available, else the import-time prior plus `warmup`."""
        pinned = get_pool_startup_seconds()
        if pinned is not None:
            return pinned
        self.load()
        key = self.key(kind, workers)
        if key in self.startup:
            return self.startup[key]
        import_seconds = self.import_seconds if self.import_seconds else IMPORT_SECONDS_FALLBACK
        return import_seconds * (1.0 + STARTUP_PER_WORKER_PRIOR * (workers - 1)) + max(0.0, warmup)

    def contention_factor(self, workers, kind="files"):
        pinned = get_pool_contention()
        if pinned is not None:
            return pinned
        self.load()
        return self.contention.get(self.key(kind, workers), CONTENTION_PRIOR)

    def record(self, workers, startup_seconds=None, contention=None, kind="files"):
        """Moving average of a pool run's measurements; pinned values are left as they are."""
        self.load()
        key = self.key(kind, workers)
        changed = False
        if startup_seconds is not None and get_pool_startup_seconds() is None:
            old = self.startup.get(key)
            self.startup[key] = startup_seconds if old is None else \
                (1 - CALIBRATION_WEIGHT) * old + CALIBRATION_WEIGHT * startup_seconds
            changed = True
        if contention is not None and get_pool_contention() is None:
            old = self.contention.get(key)
            self.contention[key] = contention if old is None else \
                (1 - CALIBRATION_WEIGHT) * old + CALIBRATION_WEIGHT * contention
            changed = True
        if changed:
            self.save()


calibration = Calibration()


# ----------------------------------------------------------------------------- estimates
def pool_seconds(n_tasks, seconds_per_task, workers, kind="files", warmup=0.0):
    """Predicted wall time of `n_tasks` of `seconds_per_task` (warm, uncontended) on a fresh pool of `workers`
    of `kind`; `warmup` is what this process's first call cost beyond a warm one (see `Calibration`)."""
    return calibration.startup_seconds(workers, kind, warmup) + \
        calibration.contention_factor(workers, kind) * n_tasks * seconds_per_task / workers


def max_workers(cpus=None):
    """Half the CPUs (each worker runs numba kernels on several threads), two at least."""
    return max(2, (cpus or os.cpu_count() or 2) // 2)


def choose_workers(n_tasks, seconds_per_task, cpus=None, kind="files", warmup=0.0):
    """The pool size with the shortest predicted time when it beats the sequential loop by `POOL_MIN_GAIN`;
    1 (no pool) otherwise. Ties go to fewer workers."""
    sequential = n_tasks * seconds_per_task
    best, best_seconds = 1, sequential * (1 - POOL_MIN_GAIN)
    for workers in range(2, max_workers(cpus) + 1):
        predicted = pool_seconds(n_tasks, seconds_per_task, workers, kind, warmup)
        if predicted < best_seconds:
            best, best_seconds = workers, predicted
    return best


def choose_regime(n_files, t_read, t_process, t_save=0.0, ahead=2, cpus=None, warmup=0.0):
    """`('processes', workers)`, `('asyncio', None)` or `('sequential', None)` for `n_files` more files after the
    timed ones: the pipeline overlaps `ahead` reads and the saves with the processing, the pool runs whole
    files; `warmup` is the first file's extra cost in this process (a worker pays it too)."""
    per_file = t_read + t_process + t_save
    t_sequential = n_files * per_file
    t_pipeline = n_files * max(t_process, t_read / ahead, t_save)
    workers = choose_workers(n_files, per_file, cpus, warmup=warmup)
    t_pool = pool_seconds(n_files, per_file, workers, warmup=warmup) if workers > 1 else float("inf")
    if t_pool < t_pipeline * (1 - POOL_MIN_GAIN):
        return "processes", workers
    if t_pipeline < t_sequential * (1 - POOL_MIN_GAIN):
        return "asyncio", None
    return "sequential", None


def numba_threads(workers):
    """numba threads per worker so that the pool does not oversubscribe the machine."""
    return max(1, (os.cpu_count() or 1) // workers)


def worker_budget(workers):
    """The memory each worker may plan its chunks with: the budget of this process divided by the workers."""
    return int(get_max_memory_available_for_cats() // workers)


def run_coroutine(coroutine):
    """`asyncio.run`, also inside a running event loop (a notebook cell): the coroutine then runs in a helper
    thread's loop, so the synchronous functions of the package work everywhere."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    outcome = {}

    def runner():
        try:
            outcome["result"] = asyncio.run(coroutine)
        except BaseException as error:  # re-raised in the calling thread
            outcome["error"] = error

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("result")


# ----------------------------------------------------------------------------- the pool
_WORKER_STATE = {"ready_at": None, "tasks_done": 0}  # per worker: when its initializer finished, tasks run


def _pool_initializer(threads, budget_bytes, initializer, initargs):
    import numba
    numba.set_num_threads(threads)
    if budget_bytes:
        set_max_memory_for_cats(budget_bytes)
    if initializer is not None:
        initializer(*initargs)
    _WORKER_STATE["ready_at"] = time.time()


def _pool_task(index, task, args):
    t0 = time.perf_counter()
    result = task(*args)
    _WORKER_STATE["tasks_done"] += 1
    return index, _WORKER_STATE["ready_at"], _WORKER_STATE["tasks_done"] == 1, time.perf_counter() - t0, result


def _startup_and_contention(created, wall, workers, reports, sequential_seconds):
    """Start-up: the last worker ready, plus what its first task cost beyond a warm one (lazy imports and
    caches inside the first call belong to the start-up, not to the work). Contention: the work's wall time
    against the ideal `sequential_seconds / workers`."""
    per_worker = {}
    for ready_at, first, seconds in reports:
        per_worker.setdefault(ready_at, {"first": None, "warm": []})
        if first:
            per_worker[ready_at]["first"] = seconds
        else:
            per_worker[ready_at]["warm"].append(seconds)
    startup = None
    for ready_at, times in per_worker.items():
        warm = sorted(times["warm"])[len(times["warm"]) // 2] if times["warm"] else times["first"]
        extra = max(0.0, (times["first"] or 0.0) - (warm or 0.0))
        startup = max(startup or 0.0, ready_at - created + extra)
    contention = None
    if sequential_seconds and startup is not None and sequential_seconds >= MIN_WORK_FOR_CONTENTION_SEC:
        contention = max(wall - startup, 1e-6) * workers / sequential_seconds
    return startup, contention


def run_pool(workers, task, task_args, desc="Tasks", initializer=None, initargs=(), sequential_seconds=None,
             divide_budget=True, kind="files"):
    """Runs `task(*args)` for every entry of `task_args` in a spawned pool of `workers`; returns the results in order.

    `initializer(*initargs)` runs once per worker after numba's thread count and the memory budget are set.
    The run measures the pool's start-up (the workers' ready stamps against the pool's creation, plus their
    first task's cost beyond a warm one) and, when `sequential_seconds` (the warm, uncontended time of all
    tasks from the caller's timing) is given, the contention, and records both in the calibration under
    `kind`. Worker exceptions propagate.
    """
    if task_args and not callable(task):
        raise TypeError("task must be a module-level function (the workers are spawned)")
    created = time.time()
    t0 = time.perf_counter()
    results = [None] * len(task_args)
    reports = []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_pool_initializer,
                             initargs=(numba_threads(workers), worker_budget(workers) if divide_budget else None,
                                       initializer, tuple(initargs))) as pool:
        futures = [pool.submit(_pool_task, k, task, args) for k, args in enumerate(task_args)]
        bar = tqdm(total=len(futures), desc=desc)
        try:
            for future in as_completed(futures):
                index, ready_at, first, seconds, result = future.result()
                results[index] = result
                reports.append((ready_at, first, seconds))
                bar.update(1)
        finally:
            bar.close()
    wall = time.perf_counter() - t0
    startup, contention = _startup_and_contention(created, wall, workers, reports, sequential_seconds)
    calibration.record(workers, startup, contention, kind=kind)
    return results
