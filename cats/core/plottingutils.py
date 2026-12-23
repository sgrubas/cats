"""Old path of `cats.plotting.elements`, `cats.plotting.figures`, `cats.plotting.traces`, `cats.plotting.segments`, `cats.result_plotting` (re-export)."""

from cats.common.shim import reexport as _reexport

_reexport("cats.plotting.elements", globals())
_reexport("cats.plotting.figures", globals())
_reexport("cats.plotting.traces", globals())
_reexport("cats.plotting.segments", globals())
_reexport("cats.result_plotting", globals(), names=['save_all_segments_to_file'])
