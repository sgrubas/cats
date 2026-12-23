"""The notice and the progress bar of the first import, which compiles the numba kernels of the package.

The kernels declare their signatures and are cached on disk (`cache=True`), so numba compiles them once per
machine, during the first `import cats`, and loads them afterwards. numba compiles silently; the package wraps its
imports in `compilation_notice`, which

- listens to numba's `numba:compile` event. It is broadcast for a kernel that actually compiles and never for one
  loaded from the cache, so an import with a warm cache prints nothing;
- when the first cached kernel compiles, counts the kernels expected (`kernel_modules` reads the sources, `is_cold`
  looks for numba's cache files), prints the number and the expected time and opens a progress bar;
- at the end prints the time taken and stores it per module (`update_record`), so that the next estimate, after an
  update of the package, is this machine's own.

One declared signature is one kernel: numba compiles them one by one. The kernels numba compiles inside another one
(sorting, linear algebra) belong to the caller and are not counted. Neither are a kernel without a cache, which
compiles at every import (the package has none), and an eager `vectorize`, for which numba broadcasts no event.

The messages are INFO records of the logger `cats`. The environment variable `CATS_COMPILE_NOTICE=0` disables them and
the bar. A failure of the notice never reaches the import it reports on.
"""

import ast
import contextlib
import glob
import hashlib
import json
import logging
import os
import pickle
import sys
import time
from typing import NamedTuple

import numba
from numba.core import event as numba_event

from cats.common.env import get_compile_notice
from cats.common.progress import tqdm

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGGER_NAME = os.path.basename(PACKAGE_ROOT)
RECORD_NAME = "cats_compile_times.json"
PYTHON_TAG = f"py{sys.version_info[0]}{sys.version_info[1]}"  # numba's index files are per Python version

# seconds per kernel measured on a laptop, for a machine without a record of its own; a `parallel=True` kernel
# takes longer
SECONDS_PER_KERNEL = 1.4
SECONDS_PER_PARALLEL_KERNEL = 2.0


class KernelModule(NamedTuple):
    """A module with cached kernels: its source file and the number of kernels its import compiles, `parallel` of
    them with `parallel=True`."""

    path: str
    kernels: int
    parallel: int


class CompileCounter(numba_event.Listener):
    """Counts the cached kernels numba compiles: `count` of them in `seconds`, and per source file
    `measured[path] = [kernels, seconds]`. An event inside another one is part of the outer kernel and of its time.
    `on_compiling(dispatcher)` and `on_compiled(dispatcher)` are called around every counted kernel."""

    def __init__(self, on_compiling=None, on_compiled=None):
        self.count = 0
        self.seconds = 0.0
        self.measured = {}
        self.on_compiling = on_compiling
        self.on_compiled = on_compiled
        self._depth = 0
        self._started = 0.0

    @staticmethod
    def _is_cached(event):
        return event.data["dispatcher"].stats.cache_path is not None

    def on_start(self, event):
        self._depth += 1
        if self._depth == 1 and self._is_cached(event):
            self._started = time.perf_counter()
            if self.on_compiling is not None:
                self.on_compiling(event.data["dispatcher"])

    def on_end(self, event):
        self._depth -= 1
        if self._depth == 0 and self._is_cached(event):
            dispatcher, seconds = event.data["dispatcher"], time.perf_counter() - self._started
            self.count += 1
            self.seconds += seconds
            entry = self.measured.setdefault(dispatcher.py_func.__code__.co_filename, [0, 0.0])
            entry[0] += 1
            entry[1] += seconds
            if self.on_compiled is not None:
                self.on_compiled(dispatcher)


# --------------------- the kernels of the package --------------------- #

def _count_kernels(source):
    """`(kernels, parallel)` of one source: the declared signatures of its cached `njit` functions, a list of
    signatures being one kernel per entry."""
    kernels = parallel = 0
    for node in ast.walk(ast.parse(source)):
        for decorator in getattr(node, "decorator_list", ()):
            if not isinstance(decorator, ast.Call) or not decorator.args:
                continue
            if getattr(decorator.func, "attr", getattr(decorator.func, "id", "")) not in ("njit", "jit"):
                continue
            options = {keyword.arg for keyword in decorator.keywords if getattr(keyword.value, "value", None) is True}
            if "cache" not in options:
                continue
            signatures = decorator.args[0]
            count = len(signatures.elts) if isinstance(signatures, (ast.List, ast.Tuple)) else 1
            kernels += count
            parallel += count * ("parallel" in options)
    return kernels, parallel


def kernel_modules(root=PACKAGE_ROOT, skip=()):
    """`{name: KernelModule}` of the modules with cached kernels in the directory `root`, without those in its
    sub-directories `skip`; `name` is the path relative to `root`. The sources are read, nothing is imported."""
    found = {}
    for path in sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True)):
        name = os.path.relpath(path, root).replace(os.sep, "/")
        if name.split("/")[0] in skip:
            continue
        with open(path, encoding="utf-8") as source_file:
            source = source_file.read()
        if "cache=True" in source:  # the other files are not parsed
            kernels, parallel = _count_kernels(source)
            if kernels:
                found[name] = KernelModule(path, kernels, parallel)
    return found


# --------------------- numba's cache on disk --------------------- #

def cache_directories(source):
    """The directories where numba may keep the cache of the module `source`, in numba's order: the one set by
    `NUMBA_CACHE_DIR`, else the module's `__pycache__` or, when that is not writable, the user's cache directory."""
    from numba.misc.appdirs import AppDirs
    directory = os.path.dirname(os.path.abspath(source))
    subdirectory = f"{os.path.basename(directory)}_{hashlib.sha1(directory.encode()).hexdigest()}"
    if numba.config.CACHE_DIR:
        return [os.path.join(numba.config.CACHE_DIR, subdirectory)]
    return [os.path.join(directory, "__pycache__"),
            os.path.join(AppDirs(appname="numba", appauthor=False).user_cache_dir, subdirectory)]


def is_cold(path):
    """Whether numba has to compile the kernels of the module `path`: no index file of its cache was written by this
    numba version for this source. An index file, `<module>.<function>-<line>.py3xx.nbi`, holds the version and a
    stamp of the source, its sha256 or, in older numba versions, its modification time and size."""
    with open(path, "rb") as source_file:
        digest = hashlib.sha256(source_file.read()).digest()
    status = os.stat(path)
    stamps = (digest, (status.st_mtime, status.st_size))
    stem = os.path.splitext(os.path.basename(path))[0]
    for directory in cache_directories(path):
        for entry in glob.glob(os.path.join(glob.escape(directory), f"{stem}.*.{PYTHON_TAG}*.nbi")):
            try:
                with open(entry, "rb") as index_file:
                    if pickle.load(index_file) == numba.__version__ and pickle.load(index_file)[0] in stamps:
                        return False
            except Exception:  # not readable: numba compiles the kernel again
                continue
    return True


# --------------------- the times measured on this machine --------------------- #

def compile_record():
    """The compilation times measured on this machine, `{name: {"kernels": n, "seconds": s}}`; empty when nothing
    has been measured or the file cannot be read."""
    for directory in cache_directories(__file__):
        try:
            with open(os.path.join(directory, RECORD_NAME), encoding="utf-8") as record_file:
                record = json.load(record_file)
            return {str(name): {"kernels": int(entry["kernels"]), "seconds": float(entry["seconds"])}
                    for name, entry in record.items() if int(entry["kernels"]) > 0}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return {}


def update_record(measured):
    """Merges `measured` (`{name: (kernels, seconds)}`) into this machine's record, in the first cache directory
    that can be written."""
    record = compile_record()
    record.update({name: {"kernels": int(kernels), "seconds": round(float(seconds), 3)}
                   for name, (kernels, seconds) in measured.items()})
    for directory in cache_directories(__file__):
        try:
            os.makedirs(directory, exist_ok=True)
            with open(os.path.join(directory, RECORD_NAME), "w", encoding="utf-8") as record_file:
                json.dump(record, record_file, indent=1, sort_keys=True)
            return
        except OSError:
            continue


def expected_compilation(modules, record=None):
    """`(kernels, seconds, measured)`: the kernels numba will compile for `modules` (`kernel_modules`), those of the
    modules without a valid cache, and the time expected. The time per kernel is the module's own of the record,
    else the record's average, else the laptop's figures; `measured` tells whether the record gave it. Asked when a
    kernel is compiling: if no module looks cold, the cache is another processor's and all of them are counted."""
    record = compile_record() if record is None else record
    recorded = sum(entry["kernels"] for entry in record.values())
    average = sum(entry["seconds"] for entry in record.values()) / recorded if recorded else None
    kernels, seconds = 0, 0.0
    cold = {name: module for name, module in modules.items() if is_cold(module.path)}
    for name, module in (cold or modules).items():
        kernels += module.kernels
        if name in record:
            seconds += module.kernels * record[name]["seconds"] / record[name]["kernels"]
        elif average is not None:
            seconds += module.kernels * average
        else:
            seconds += (module.kernels - module.parallel) * SECONDS_PER_KERNEL
            seconds += module.parallel * SECONDS_PER_PARALLEL_KERNEL
    return kernels, seconds, average is not None


# --------------------- the notice --------------------- #

def package_logger():
    """The logger `cats`. When nothing in the process has configured logging, it gets a handler that prints the
    messages to stderr; an application with its own logging configuration keeps it."""
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        if logger.level == logging.NOTSET:
            logger.setLevel(logging.INFO)
    return logger


def _duration(seconds):
    """`seconds` below 90 s, minutes above."""
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min"


def notice_message(kernels, seconds, measured):
    """The message printed when the first kernel starts compiling."""
    source = "from the last compilation on this machine" if measured else "estimated, it depends on the machine"
    return (f"CATS compiles its {kernels} numba kernels, which happens once after the installation: about "
            f"{_duration(seconds)} ({source}). Later imports load them from the cache in a few seconds.")


@contextlib.contextmanager
def compilation_notice(root=PACKAGE_ROOT, skip=()):
    """Reports the kernels numba compiles inside the block and stays silent when all of them come from the cache.
    `root` and `skip` select the modules whose kernels are expected (`kernel_modules`). Yields the
    `CompileCounter`."""
    if not get_compile_notice():
        yield CompileCounter()
        return
    state = {"bar": None, "modules": {}}

    def compiling(dispatcher):
        try:
            if state["bar"] is None:
                state["modules"] = kernel_modules(root, skip)
                kernels, seconds, measured = expected_compilation(state["modules"])
                package_logger().info(notice_message(kernels, seconds, measured))
                state["bar"] = tqdm(total=kernels, desc="numba kernels", unit="kernel")
            state["bar"].set_postfix(kernel=dispatcher.py_func.__name__)
        except Exception as error:
            logging.getLogger(LOGGER_NAME).debug("the compilation notice failed: %r", error)
            counter.on_compiling = None

    def compiled(dispatcher):
        if state["bar"] is not None:
            state["bar"].update(1)

    counter = CompileCounter(compiling, compiled)
    try:
        with numba_event.install_listener("numba:compile", counter):
            yield counter
    finally:
        if state["bar"] is not None:
            try:
                state["bar"].total = counter.count  # the estimate is off after an interrupted import
                state["bar"].close()
                update_record({name: counter.measured[module.path] for name, module in state["modules"].items()
                               if module.path in counter.measured})
                package_logger().info(f"CATS compiled {counter.count} numba kernels in {_duration(counter.seconds)}.")
            except Exception as error:
                logging.getLogger(LOGGER_NAME).debug("the compilation notice failed: %r", error)
