"""Cluster Analysis of Trimmed Spectrograms (CATS): the detector, the denoisers on the STFT and the CWT, their
results, the sample data and the pretuned models."""

import time as _time

_import_started = _time.perf_counter()  # the package times its own import: the prior of `common.parallel`

from cats.common.compilation import compilation_notice as _compilation_notice

# The first import on a machine compiles the kernels of these modules, one to a few minutes: the notice and the
# progress bar tell so. Later imports load the kernels from the cache and print nothing.
with _compilation_notice(skip=("baselines", "metrics", "tune")):
    from cats.tf import operators as timefrequency
    from cats.stages import date, clustering, projection, association, phaseseparation, attributes
    from cats.common import arrays as utils
    from cats.stages.attributes import describe_attributes, ATTRIBUTE_KERNELS
    from cats.common.parameters import UnknownParameterError
    from cats.plotting.traces import plot_traces
    from cats.stages.clustering import ClusterCatalogs
    from cats.stages.phaseseparation import SplinePhaseSeparator, TopoPhaseSeparator1D, TopoPhaseSeparator2D
    from .pipeline import CATS
    from .results import CATSResult
    from .detection import CATSDetector, CATSDetectionResult
    from .denoising import CATSDenoiser, CATSDenoisingResult
    from .denoising_cwt import CATSDenoiserCWT, CATSDenoisingCWTResult
    from .denoising_modwt import CATSDenoiserMODWT, CATSDenoisingMODWTResult
    from .data import import_sample_data, load_pretuned_CATS
    from cats import io
    from cats.io import read_data
    from cats.common import env as env_variables
    from cats.common.env import get_max_memory_available_for_cats, set_max_memory_for_cats
    from cats.common import parallel as _parallel
    from cats._version import CATS_VERSION as __version__

_parallel.calibration.import_seconds = _time.perf_counter() - _import_started


_ON_FIRST_ACCESS = {  # loaded on first access, not at import: they depend on this package, or are its old paths
    "misc": "cats.baselines", "tune": "cats.tune", "metrics": "cats.metrics", "core": "cats.core",
    "baseclass": "cats.baseclass"}


def __getattr__(name):
    if name in _ON_FIRST_ACCESS:
        import importlib
        return importlib.import_module(_ON_FIRST_ACCESS[name])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
