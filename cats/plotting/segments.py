"""Saving many windows of a result to files: each window drawn here or in a pool of spawned workers when
the pool is predicted to be faster (`save_windows_to_file`)."""

import gc
import pickle
import time
import warnings

from cats.common.lazy_imports import hv
from cats.common.progress import tqdm
from cats.common.parallel import choose_workers, run_pool
from cats.common.env import get_max_memory_available_for_cats
from cats.plotting.figures import FigureBuilder

def save_windows_to_file(result, plot_function_name, windows, image_format="png", dpi=100, gc_every_iterations=5,
                         figure_opts=None, renderer="figure", fontsize=11, workers="auto"):
    """Draws `result.<plot_function_name>(**kwargs)` for every `(kwargs, filepath)` of `windows` and saves it as
    `<filepath>.<image_format>`: with `renderer="figure"` straight into one matplotlib figure reused between the
    windows (`FigureBuilder`), otherwise through `hv.save`. `workers="auto"` times the first two windows here and
    hands the rest to a pool of spawned workers when the pool is predicted to be faster (`common.parallel`); an
    integer forces that many workers."""
    # Here, and in a pool when it pays. The first two windows are always drawn here: the first
    # pays the plotting imports and caches of a fresh process (7.3 s against 0.55 s for the second on a
    # laptop), which is also what every worker would pay, so the second window's
    # time is the per-window estimate and the difference is the workers' warm-up in the prediction.
    builder = FigureBuilder(dpi=dpi, fontsize=fontsize) if renderer == 'figure' else None
    bar = tqdm(total=len(windows), desc="Windows")
    pool_workers, drawn_here, seconds = 1, 0, []
    for i, (kwargs_i, filepath) in enumerate(windows):
        t0 = time.perf_counter()
        _draw_window(result, plot_function_name, kwargs_i, filepath, image_format, dpi, figure_opts, builder)
        seconds.append(time.perf_counter() - t0)
        drawn_here += 1
        bar.update(1)
        if (i % gc_every_iterations) == 0:
            gc.collect()
        if i == 1 and builder is not None and len(windows) > 3:
            pool_workers = _pool_workers(workers, len(windows) - 2, seconds[1], max(0.0, seconds[0] - seconds[1]),
                                         result, figure_opts)
            if pool_workers > 1:
                break
    if builder is not None:
        builder.close()
    if pool_workers > 1:
        bar.close()
        blob = pickle.dumps(result)
        run_pool(pool_workers, _draw_window_task,
                 [(plot_function_name, kwargs_i, filepath, image_format, dpi) for kwargs_i, filepath in windows[drawn_here:]],
                 desc="Windows in workers", initializer=_init_windows_worker,
                 initargs=(blob, figure_opts, dpi, fontsize), sequential_seconds=(len(windows) - drawn_here) * seconds[1],
                 divide_budget=False, kind="figures")
    bar.close()
    gc.collect()


def _draw_window(result, plot_function_name, kwargs, filepath, image_format, dpi, figure_opts, builder):
    fig = getattr(result, plot_function_name)(**kwargs)
    if figure_opts is not None:
        fig = fig.opts(figure_opts)
    if builder is not None:
        builder.draw(fig).savefig(f"{filepath}.{image_format}", dpi=dpi)
    else:
        hv.save(fig, filepath, fmt=image_format, dpi=dpi)


def _pool_workers(workers, n_remaining, seconds_per_window, warmup, result, figure_opts):
    """The pool size for the remaining windows: the estimator for 'auto' (figure pools, with this process's
    warm-up), the given integer otherwise; 1 when the workers' copies of the result would not fit the memory
    budget or the options cannot be pickled."""
    if workers == 'auto':
        chosen = choose_workers(n_remaining, seconds_per_window, kind="figures", warmup=warmup)
    else:
        chosen = min(int(workers), n_remaining)
    if chosen <= 1:
        return 1
    try:
        result_bytes = len(pickle.dumps(result))
        pickle.dumps(figure_opts)
    except Exception as error:  # noqa: BLE001 - anything unpicklable keeps the drawing here
        warnings.warn(f"the windows are drawn in this process: the result or figure_opts cannot be sent to "
                      f"workers ({error})")
        return 1
    figure_bytes = 50e6  # a reused figure with a few 3200-row images: about 50 MB (sample, dpi 100)
    if chosen * (result_bytes + figure_bytes) > get_max_memory_available_for_cats():
        warnings.warn(f"the windows are drawn in this process: {chosen} workers would need "
                      f"{chosen * (result_bytes + figure_bytes) / 1e9:.1f} GB, above the memory budget")
        return 1
    return chosen


_WINDOWS_WORKER = {}


def _init_windows_worker(blob, figure_opts, dpi, fontsize):
    """Once per worker: the plotting libraries imported (so that they count as start-up, not as work), the result
    unpickled, one reused figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot  # noqa: F401
    _ = hv.Layout  # the lazy holoviews import
    _WINDOWS_WORKER.update(result=pickle.loads(blob), figure_opts=figure_opts,
                           builder=FigureBuilder(dpi=dpi, fontsize=fontsize))


def _draw_window_task(plot_function_name, kwargs, filepath, image_format, dpi):
    _draw_window(_WINDOWS_WORKER['result'], plot_function_name, kwargs, filepath, image_format, dpi,
                 _WINDOWS_WORKER['figure_opts'], _WINDOWS_WORKER['builder'])
    return f"{filepath}.{image_format}"


