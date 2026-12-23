"""The notice and the progress bar of the first import (`cats.common.compilation`): the count of the kernels, the cold
cache and the estimate, and the cold and the warm import of a scratch package, each in a process of its own."""

import ast
import os
import pathlib
import subprocess
import sys

import numba
import pytest

import cats
from cats.common import arrays, compilation
from cats.common.compilation import (cache_directories, compile_record, expected_compilation, is_cold, kernel_modules,
                                     notice_message, update_record)

PACKAGE = pathlib.Path(cats.__file__).parent
NOT_IMPORTED = ("baselines", "metrics", "tune")  # what `import cats` leaves for the first access

KERNELS = '''import numba as nb
import numpy as np


@nb.njit(["f8(f8[:])", "f4(f4[:])"], cache=True)
def total(x):
    s = x[0]
    for v in x[1:]:
        s += v
    return s


@nb.njit("f8(f8[:])", parallel=True, cache=True)
def largest(x):
    return np.sort(x)[-1]  # numba compiles its sorting kernels inside this one


@nb.njit("f8(f8)", inline="always")
def doubled(x):
    return 2.0 * x  # not cached: compiles at every import
'''

IMPORT_SCRATCH = '''import sys
import numba
import numpy
from cats.common import compilation
numba.config.CACHE_DIR = sys.argv[1] + "/numba_cache"  # after `cats`, which loads from its own cache
sys.path.insert(0, sys.argv[1])
with compilation.compilation_notice(root=sys.argv[1] + "/scratch") as counter:
    from scratch import kernels
print("compiled", counter.count, "result", kernels.largest(numpy.ones(3)))
'''


@pytest.fixture
def scratch(tmp_path):
    """A package of one kernel module, its path."""
    (tmp_path / "scratch").mkdir()
    (tmp_path / "scratch" / "__init__.py").write_text("")
    path = tmp_path / "scratch" / "kernels.py"
    path.write_text(KERNELS)
    return path


def import_scratch(root, **env):
    """The import of the scratch package in `root` inside the notice, in a new process."""
    run = subprocess.run([sys.executable, "-c", IMPORT_SCRATCH, str(root)], env={**os.environ, **env},
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr
    return run.stdout.split(), run.stderr


def test_every_kernel_is_cached_and_declares_its_signatures():
    """What makes a later import load the kernels instead of compiling them."""
    exceptions = []
    for path in PACKAGE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            for decorator in getattr(node, "decorator_list", ()):
                call = isinstance(decorator, ast.Call)
                name = ast.unparse(decorator.func if call else decorator)
                if name.split(".")[-1] not in ("njit", "jit", "vectorize", "guvectorize"):
                    continue
                cached = call and any(k.arg == "cache" and ast.unparse(k.value) == "True" for k in decorator.keywords)
                if not (cached and decorator.args):
                    exceptions.append(f"{path.name}:{node.name}")
    assert exceptions == []


def test_kernel_modules_count_the_declared_signatures(scratch):
    modules = kernel_modules(str(scratch.parent))
    assert modules == {"kernels.py": (str(scratch), 3, 1)}
    scratch.write_text(KERNELS.replace('["f8(f8[:])", "f4(f4[:])"]', '"f8(f8[:])"'))
    assert kernel_modules(str(scratch.parent))["kernels.py"].kernels == 2

    imported = kernel_modules(skip=NOT_IMPORTED)
    assert {"stages/clustering.py", "tf/cwt.py", "common/arrays.py"} <= set(imported)
    assert set(kernel_modules()) - set(imported) == {"baselines/stalta.py", "metrics/binary.py"}


def test_the_cache_is_read_where_and_how_numba_writes_it(scratch, monkeypatch, tmp_path):
    kernel = arrays.get_interval_division
    assert os.path.normpath(kernel.stats.cache_path) in map(os.path.normpath, cache_directories(arrays.__file__))
    assert not is_cold(arrays.__file__)  # this process imported it

    monkeypatch.setattr(numba.config, "CACHE_DIR", "")
    in_tree, of_user = cache_directories(str(scratch))
    assert in_tree == str(scratch.parent / "__pycache__") and is_cold(str(scratch))

    import_scratch(tmp_path)  # numba writes the cache of the scratch module
    monkeypatch.setattr(numba.config, "CACHE_DIR", str(tmp_path / "numba_cache"))
    assert not is_cold(str(scratch))
    with monkeypatch.context() as context:
        context.setattr(numba, "__version__", "0.0")  # an update of numba makes the cache invalid
        assert is_cold(str(scratch))
    scratch.write_text(KERNELS + "\n")  # so does a change of the source
    assert is_cold(str(scratch))


def test_the_estimate_uses_the_times_of_this_machine(scratch, monkeypatch, tmp_path):
    monkeypatch.setattr(compilation, "cache_directories", lambda path: [str(tmp_path / "cache")])
    modules = kernel_modules(str(scratch.parent))
    assert compile_record() == {}
    kernels, seconds, measured = expected_compilation(modules)
    assert (kernels, measured) == (3, False)
    assert seconds == pytest.approx(2 * compilation.SECONDS_PER_KERNEL + compilation.SECONDS_PER_PARALLEL_KERNEL)

    update_record({"other.py": (2, 1.0)})
    assert expected_compilation(modules) == (3, pytest.approx(1.5), True)  # the average of the record
    update_record({"kernels.py": (2, 5.0)})
    assert expected_compilation(modules) == (3, pytest.approx(7.5), True)  # the module's own time
    assert set(compile_record()) == {"other.py", "kernels.py"}
    monkeypatch.setattr(compilation, "is_cold", lambda path: False)  # compiling although the cache looks valid
    assert expected_compilation(modules)[0] == 3
    (tmp_path / "cache" / compilation.RECORD_NAME).write_text("not json")
    assert compile_record() == {}


def test_the_message_tells_the_number_and_the_time():
    assert "110 numba kernels" in notice_message(110, 200.0, False) and "about 3 min" in notice_message(110, 200.0, False)
    assert "about 51 s (from the last compilation on this machine)" in notice_message(110, 51.0, True)


def test_the_first_import_reports_itself_and_the_next_one_is_silent(scratch, tmp_path):
    out, err = import_scratch(tmp_path)
    assert out == ["compiled", "3", "result", "1.0"]  # numba's own kernels inside `largest` are not counted
    assert "CATS compiles its 3 numba kernels" in err and "CATS compiled 3 numba kernels" in err
    assert "3/3" in err  # the progress bar ends at its total

    out, err = import_scratch(tmp_path)
    assert out[1] == "0" and "CATS" not in err  # the inlined helper compiles again, no reason for a notice


def test_the_environment_variable_disables_the_notice(scratch, tmp_path):
    out, err = import_scratch(tmp_path, CATS_COMPILE_NOTICE="0")
    assert out[1] == "0" and "CATS" not in err  # nothing listens


def test_a_failure_of_the_notice_does_not_reach_the_import(scratch, tmp_path, monkeypatch):
    def failing(*args, **kwargs):
        raise RuntimeError("no sources")
    monkeypatch.setattr(compilation, "kernel_modules", failing)
    monkeypatch.setattr(numba.config, "CACHE_DIR", str(tmp_path / "numba_cache"))
    with compilation.compilation_notice() as counter:
        @numba.njit("f8(f8)", cache=True)
        def plus_one(x):
            return x + 1.0
    assert counter.count == 1 and plus_one(1.0) == 2.0
