# Tests

Four tiers, selected with the pytest markers of `pyproject.toml`:

| Tier | Marker | What it checks |
|---|---|---|
| unit | none | kernels, transforms, pipelines, formats and plots against independent implementations or known values |
| regression | `regression` | the pretuned models on the sample data against the stored references of `tests/reference/` (tolerances in `regression_utils.py`) |
| parity | `parity` | equality with the libraries the native code replaces (ssqueezepy, colorednoise, PyWavelets); skipped without them |
| accuracy | `accuracy` | detection and denoising scores against the ground truth of a synthetic stream (`benchmarks/accuracy`) |
| measured | `measured` | numbers that depend on the machine: the memory estimate against the measured peak, the render times of the plots |

```
pip install -e .[dev]
python -m pytest tests -q -m "not measured"
python -m pytest tests -q -m measured -s        # locally, on an idle machine
```

The first import compiles the numba kernels, which takes one to a few minutes; they are cached afterwards.

The references are written by `python tests/reference/make_reference.py`, only together with a change that is meant to
alter the results. `tests/reference/legacy/` holds the pretuned models as CATS 0.3 shipped them (pickles):
`test_formats.py` checks that they still load and hold the same parameters as the JSON models.
