"""Lazy module proxies for heavy optional imports (plotting stack).

`hv` behaves like `holoviews` but the package is imported, and its plotting extensions loaded, on
the first attribute access instead of at `cats` import time.
"""

import importlib


class LazyModule:
    """Proxy that imports `name` on first attribute access and runs `on_load(module)` once.

    `extra` names the optional-dependency group that provides the package, for the error message.
    """

    def __init__(self, name, on_load=None, extra=None):
        self._name = name
        self._on_load = on_load
        self._extra = extra
        self._module = None

    def _load(self):
        if self._module is None:
            try:
                module = importlib.import_module(self._name)
            except ImportError as error:
                hint = f"; install it with `pip install \"cats[{self._extra}] @ git+https://github.com/sgrubas/cats.git\"`" if self._extra else ""
                raise ImportError(f"{self._name} is not installed{hint}") from error
            if self._on_load is not None:
                self._on_load(module)
            self._module = module
        return self._module

    def __getattr__(self, attr):
        return getattr(self._load(), attr)

    def __dir__(self):
        return dir(self._load())

    def __repr__(self):
        state = "loaded" if self._module is not None else "not loaded"
        return f"<LazyModule {self._name!r} ({state})>"


hv = LazyModule("holoviews", on_load=lambda module: module.extension("matplotlib"), extra="plot")
ssq = LazyModule("ssqueezepy")  # the optional 'ssqueezepy' STFT backend
obspy = LazyModule("obspy", extra="io")  # seismic formats, Stream input and output
