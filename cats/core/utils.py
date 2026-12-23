"""Old path of `cats.common.arrays`, `cats.common.status` (re-export)."""

from cats.common.shim import reexport as _reexport

_reexport("cats.common.arrays", globals())
_reexport("cats.common.status", globals())
