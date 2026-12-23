"""Re-exports at the import paths of CATS 0.3.

A module that moved whole is aliased: `alias("cats.stages.date", __name__)` in `cats/core/date.py` replaces the
shim in `sys.modules` by the target module itself, so both paths name one module object (a monkeypatch on either
reaches both, classes are the same objects, pickles and saved models naming the old path resolve). A module that
split into several is re-exported: `reexport("cats.common.arrays", globals())` copies every name of the target into
the shim (underscore names included, so `from cats.core.utils import _ReshapeInputs` and the `import *` of
`cats.core` keep working). A package's `__init__` is always a re-export, an alias would make its submodules load
twice under two names.
"""

import importlib
import sys


def alias(target, name):
    """Makes the module `name` (the shim being executed) the module `target` itself."""
    module = importlib.import_module(target)
    sys.modules[name] = module
    return module


def reexport(target, namespace, names=None):
    """Copies the names of module `target` (all of them, or `names`) into `namespace`."""
    module = importlib.import_module(target)
    selected = names if names is not None else [n for n in vars(module)
                                                if not (n.startswith("__") and n.endswith("__"))]
    for name in selected:
        namespace[name] = getattr(module, name)
