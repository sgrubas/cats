"""Progress bars: tqdm when installed (the `[notebook]` extra), otherwise a silent stand-in.

`tqdm(iterable, desc=..., total=..., display=..., disable=...)` keeps the call surface used in the
package; `display=False` disables the bar in terminals as well as in notebooks. tqdm itself is
imported on first use, not at package import.
"""

_tqdm = None


class _SilentBar:
    """No-op replacement with the tqdm methods the package calls."""

    def __init__(self, iterable=None, desc=None, total=None, disable=False, **kwargs):
        self.iterable = iterable
        self.n = 0
        self.total = total

    def __iter__(self):
        for item in self.iterable if self.iterable is not None else ():
            self.n += 1
            yield item

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def update(self, n=1):
        self.n += n

    def set_postfix(self, *args, **kwargs):
        pass

    def set_description(self, *args, **kwargs):
        pass

    def refresh(self):
        pass

    def close(self):
        pass


def _bar_class():
    global _tqdm
    if _tqdm is None:
        try:
            from tqdm.auto import tqdm as bar
        except ImportError:
            bar = _SilentBar
        _tqdm = bar
    return _tqdm


def tqdm(iterable=None, *, display=True, disable=False, **kwargs):
    """tqdm bar over `iterable`; `display=False` or `disable=True` turns it off."""
    return _bar_class()(iterable, disable=disable or not display, **kwargs)
