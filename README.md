# Cluster Analysis of Trimmed Spectrograms (CATS)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.13830300.svg)](https://zenodo.org/doi/10.5281/zenodo.13830300)

CATS is a signal processing technique and framework for detecting and denoising sparse signals in the time-frequency domain. 
Particularly, very useful for processing earthquakes. 
The method is described in [Grubas and van der Baan (2027)](https://doi.org/10.1190/geo-2025-1085).

## Key features of CATS
- **Versatile**. Any sparse signals in the time-frequency domain can be localized by CATS.
- **Flexible**. Fast detection with STFT or more accurate denoising with CWT or MODWT.
- **Fast** and **accurate**. Here will be links to our papers showing this.
- **Comprehensive quality control**. 
  - Autotunable parameters with direct physical interpretation.
  - Easy visualization of all intermediate workflow steps.
  - Collected cluster statistics allow for fine-grained QC and classification of signals.


# Installation
To install the package:
1. Short way: `pip install git+https://github.com/sgrubas/cats.git`
2. Other way:
   1. Clone repository: `git clone https://github.com/sgrubas/cats.git`
   2. Open the `cats` directory: `cd cats`
   3. Install: 1) `pip install .` or 2) `pip install -e .` (editable mode)
3. To update: `pip install -U git+https://github.com/sgrubas/cats.git`

The first `import cats` compiles the numba kernels, which takes one to a few minutes: a message tells the expected time and a progress bar follows the kernels. Later imports load them from the cache in a few seconds. Set the environment variable `CATS_COMPILE_NOTICE=0` to switch the message and the bar off.

## Dependencies
The package requires Python 3.11 or later and was tested on Python 3.11, 3.12 and 3.13. See other dependencies in [requirements.txt](https://github.com/sgrubas/cats/blob/main/requirements.txt).

## Upgrading from 0.3
See [CHANGELOG.md](https://github.com/sgrubas/cats/blob/main/CHANGELOG.md) for what has been fixed and what has changed. Models and results saved as `.pickle` by CATS 0.3 load with `load(path, allow_pickle=True)`; new files are saved as JSON and `.npz`.

# Quick start
```python
import cats

data = cats.import_sample_data()                                       # synthetic records of ten stations
detector = cats.load_pretuned_CATS("detector", dt_sec=data["dt"])
result = detector.detect(data["data"], full_info="plot")               # keeps the arrays the plots need

result.cluster_catalogs                                                # one row per detected cluster
result.plot(ind=(0, 5))                                                # the record, its spectrograms and the detections
detector.describe()                                                    # the parameters, their units and ranges
```

# Tutorials
- [Detection of seismic events](https://github.com/sgrubas/cats/blob/main/tutorials/DetectionTutorial.ipynb)
- [Autotuning CATS detector with Optuna](https://github.com/sgrubas/cats/blob/main/tutorials/DetectionAutotuner.ipynb)
- [Denoising seismic events](https://github.com/sgrubas/cats/blob/main/tutorials/DenoisingTutorial.ipynb)
- [Autotuning CATS denoising with Optuna](https://github.com/sgrubas/cats/blob/main/tutorials/DenoisingAutotuner.ipynb)

# Demos:
All figures show the same record of the sample data with noise added (white noise and a 50 Hz line).

## Signal detection with CATSDetector
<img src="https://github.com/sgrubas/cats/blob/main/figures/DemoDetection_CATS.png" width="500"/>

## Signal denoising with CATSDenoiser, CATSDenoiserCWT and CATSDenoiserMODWT
| `CATSDenoiser` (STFT) | `CATSDenoiserCWT` (CWT) |
|:---:|:---:|
| <img src="https://github.com/sgrubas/cats/blob/main/figures/DemoDenoising_CATS.png" width="400"/> | <img src="https://github.com/sgrubas/cats/blob/main/figures/DemoDenoising_CATS_CWT.png" width="400"/> |
| **`CATSDenoiserMODWT` (MODWT)** | |
| <img src="https://github.com/sgrubas/cats/blob/main/figures/DemoDenoising_CATS_MODWT.png" width="400"/> | |

# Citation
If you find CATS useful for your research, please cite our article:

> Grubas, S., and M. van der Baan, 2027, Detection of seismic events via cluster analysis of trimmed spectrograms: Geophysics, **92**(1), L1–L12, [doi:10.1190/geo-2025-1085](https://doi.org/10.1190/geo-2025-1085).

To cite the software itself, use its Zenodo record (this DOI covers all versions), [doi:10.5281/zenodo.13830300](https://doi.org/10.5281/zenodo.13830300). [CITATION.bib](https://github.com/sgrubas/cats/blob/main/CITATION.bib) has both entries.

# Authors
- Serafim Grubas
- Mirko van der Baan
