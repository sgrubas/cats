"""Old import paths of the CATS helpers, now in the layered packages (re-exports)."""

from cats.common.shim import reexport as _reexport

_reexport("cats.tf.operators", globals())
_reexport("cats.stages.date", globals())
_reexport("cats.stages.attributes", globals())
_reexport("cats.stages.clustering", globals())
_reexport("cats.stages.projection", globals())
_reexport("cats.common.arrays", globals())
_reexport("cats.common.status", globals())
_reexport("cats.plotting.elements", globals())
_reexport("cats.plotting.figures", globals())
_reexport("cats.plotting.traces", globals())
_reexport("cats.plotting.segments", globals())
_reexport("cats.stages.association", globals())
_reexport("cats.common.env", globals())
_reexport("cats.stages.phaseseparation", globals())
_reexport("cats.result_plotting", globals(), names=["save_all_segments_to_file"])
