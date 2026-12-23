"""Running a model over many files: the loop, the coroutine pipeline, the process pool, and
the automatic choice between them.

`process_files` is the driver behind `detect_on_files` and `denoise_on_files`. `read(path)` returns the
traces, `process(x, save_path, **kwargs)` is the model's `*_to_file` method (it keeps its own memory chunking
and writes the result). Regimes (`concurrency`):

- `'sequential'`: read, process, next file.
- `'asyncio'`: `ahead` reads in flight in threads (`asyncio.to_thread`) while the event-loop thread processes
  the current file; numba's kernels release the GIL, so the pending reads progress meanwhile. Measured:
  2.1x on miniSEED (parsing as slow as detecting), 1.7 to 1.9x on slow storage, 1.0x on local
  `.npy`, never slower.
- `'processes'`: a spawned pool over the files (`parallel.run_pool`), the model pickled once per worker
  (21 kB), `cpus // workers` numba threads and the memory budget divided per worker. Warm: 1.5 to 3.6x;
  cold: 6 to 10 s of start-up, so only batches pay.
- `'auto'` (default): the first file runs in this process with its read and process times taken, then
  `parallel.choose_regime` picks the regime for the rest from the calibrated start-up and contention;
  nothing is spawned unless the pool is predicted to pay.
"""

import asyncio
import time
from pathlib import Path

from cats.common.parallel import choose_regime, choose_workers, run_coroutine, run_pool
from cats.common.progress import tqdm

REGIMES = ("auto", "asyncio", "processes", "sequential")
# Reads kept in flight by the pipeline: with one read ahead a 1 s storage latency stayed at 1.05x,
# with two it reached 1.9x; more only costs memory (one file per read in flight).
AHEAD = 2


def files_and_save_paths(data_folder, data_format, result_folder, suffix):
    """The data files of `data_format` under `data_folder` (recursively) and, mirroring the folder tree under
    `result_folder` (the data folder when None), the result path of each: the file name with `suffix`."""
    folder = Path(data_folder)
    data_format = "." * ("." not in data_format) + data_format
    result_folder = Path(result_folder) if result_folder is not None else folder
    files = sorted(folder.rglob("*" + data_format))
    save_paths = [result_folder / fi.relative_to(folder).parent / fi.name.replace(data_format, suffix) for fi in files]
    return files, save_paths


def _run_sequential(paths, save_paths, read, process, kwargs, bar):
    for path, save_path in zip(paths, save_paths):
        bar.set_postfix({"File": path})
        process(read(path), save_path, **kwargs)
        bar.update(1)


async def _pipeline(paths, save_paths, read, process, kwargs, bar, ahead):
    reads = [asyncio.create_task(asyncio.to_thread(read, path)) for path in paths[:ahead]]
    for k, (path, save_path) in enumerate(zip(paths, save_paths)):
        x = await reads[k]
        if k + ahead < len(paths):
            reads.append(asyncio.create_task(asyncio.to_thread(read, paths[k + ahead])))
        bar.set_postfix({"File": path})
        process(x, save_path, **kwargs)  # its own save inside; the pending reads run in their threads meanwhile
        bar.update(1)


_WORKER = {}


def _init_files_worker(read, process, kwargs):
    _WORKER.update(read=read, process=process, kwargs=kwargs)


def _process_file_task(path, save_path):
    _WORKER["process"](_WORKER["read"](path), save_path, **_WORKER["kwargs"])
    return str(save_path)


def process_files(paths, save_paths, read, process, kwargs=None, concurrency="auto", workers="auto", ahead=AHEAD,
                  desc="Files", verbose=False):
    """Runs `process(read(path), save_path, **kwargs)` over `paths` in the chosen regime (module docstring).

    `read` and `process` must be picklable for `'processes'` (a module-level function and a bound method of
    a model are). `workers`: `'auto'` or an integer for the pool. Returns the regime used for the files
    after the first one.
    """
    if concurrency not in REGIMES:
        raise ValueError(f"concurrency must be one of {REGIMES}, got {concurrency!r}")
    kwargs = dict(kwargs or {})
    paths, save_paths = list(paths), list(save_paths)
    if not paths:
        return "sequential"
    bar = tqdm(total=len(paths), desc=desc)
    try:
        regime, pool_workers, sequential_seconds = concurrency, workers, None
        start = 0
        if concurrency == "auto":
            # the first two files in this process, timed: the first pays the lazy loads of a fresh process (the
            # model's compiled kernels, the reader's libraries), which a worker would pay too, so the second
            # file's read and process times set the regime for the rest and the difference is the warm-up
            timings = []
            for path, save_path in zip(paths[:2], save_paths[:2]):
                bar.set_postfix({"File": path})
                t0 = time.perf_counter()
                x = read(path)
                t_read = time.perf_counter() - t0
                t0 = time.perf_counter()
                process(x, save_path, **kwargs)
                timings.append((t_read, time.perf_counter() - t0))
                del x
                bar.update(1)
            start = len(timings)
            t_read, t_process = timings[-1]
            warmup = max(0.0, sum(timings[0]) - sum(timings[-1]))
            regime, pool_workers = choose_regime(len(paths) - start, t_read, t_process, ahead=ahead, warmup=warmup)
            sequential_seconds = (len(paths) - start) * (t_read + t_process)
            if verbose:
                print(f"{desc}: a file reads in {t_read:.2f} s and is processed in {t_process:.2f} s "
                      f"(first-call warm-up {warmup:.2f} s); the remaining {len(paths) - start} run {regime}"
                      + (f" on {pool_workers} workers" if regime == "processes" else ""))
        rest, rest_saves = paths[start:], save_paths[start:]
        if not rest:
            return regime
        if regime == "sequential":
            _run_sequential(rest, rest_saves, read, process, kwargs, bar)
        elif regime == "asyncio":
            run_coroutine(_pipeline(rest, rest_saves, read, process, kwargs, bar, ahead))
        else:
            if pool_workers == "auto":
                # an explicit 'processes' without a measured file: the first file gives the timing
                t0 = time.perf_counter()
                process(read(rest[0]), rest_saves[0], **kwargs)
                per_file = time.perf_counter() - t0
                bar.update(1)
                rest, rest_saves = rest[1:], rest_saves[1:]
                pool_workers = max(2, choose_workers(len(rest), per_file))
                sequential_seconds = len(rest) * per_file
            if rest:
                bar.close()
                run_pool(int(pool_workers), _process_file_task, list(zip(rest, rest_saves)), desc=desc,
                         initializer=_init_files_worker, initargs=(read, process, kwargs),
                         sequential_seconds=sequential_seconds)
        return regime
    finally:
        bar.close()
