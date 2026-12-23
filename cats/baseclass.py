"""Old path of `cats.pipeline` (`CATSBase`, now `CATS`) and `cats.results` (re-export)."""

from cats.common.shim import reexport as _reexport

_reexport("cats.pipeline", globals())
_reexport("cats.results", globals())
