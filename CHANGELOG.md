# Changelog

## 0.4.1

- The demo figures of the README are drawn with the plot layout of 0.4.0, and `CATSDenoiserMODWT` has one too. All of them show the same record of the sample data with noise added.
- The README and `CITATION.bib` cite the software by the Zenodo DOI that covers all versions.
- The titles of the trimmed and the clustered spectrogram in the plots no longer have a double space. The rest of the code is the one of 0.4.0.

## 0.4.0

### Fixed
- `import cats` works in a fresh environment: `pkg_resources`, which current setuptools no longer has, is not used, and numpy 2, pandas 3 and Python 3.11 to 3.13 are supported.
- **Long records processed in chunks give the arrays of the whole record** (spectrogram maps, noise levels, masks, denoised signal). Every chunk carries whole noise-estimation frames of context on both sides. In 0.3.6 the denoised signal of a chunked run had the wrong length, and `time_frames` were not joined. A cluster that crosses a cut still has one catalog row in each chunk. When the memory limit leaves no room for the context, a warning says so and every chunk estimates its own noise.
- **The memory estimate follows the arrays that are alive at each stage, and chunked runs keep to the limit.** In 0.3.6 the estimate was 18 to 26 % below the measured peak, so runs exceeded the memory limit.
- **CWT band.** `freq_bandpass_Hz` is honoured: a band of 2 to 40 Hz kept 1.5 to 29.6 Hz on a record of 2^18 samples.
- **CWT inverse.** The amplitude is kept up to the Nyquist frequency (4 % was lost at 0.8 and 10 % at 0.92 of it). On the sample data the error of the pretuned CWT denoiser against the clean signal goes from 1.0 % to 0.04 % without noise, and from 12.7 % to 12.1 % with noise added.
- A CWT denoiser gives the same result whatever records it processed before; the scales of the first record were kept for the next ones.
- The SNR no longer depends on the unit of the data. With records in small units (velocity in m/s) the SNR values of the catalog and the likelihood were too low.
- The threshold of the noise estimation is correct for `minSNR` of about 30 and more. The special function it is computed from overflowed there, so the search ended at a wrong value (at `minSNR=35`, 45 times the noise level instead of 17.6).
- On a trace with several clusters an interval (`Interval_start_sec`, `detected_intervals`) starts with its first cluster; it started half a frame too early. Two clusters with one empty frame between them are therefore joined only within `cluster_distance_t_sec`; they were always joined before.
- A single trace of shape `(N,)` is accepted by the detector and the denoisers.
- A batch without traces, shape `(0, N)`, gives a result without traces, and a record without detections gives a catalog of zero rows with all its columns. The first raised an error and the second had no columns.
- 2D topological phase separation: phases of different clusters no longer share an ID, and a phase below the prominence threshold no longer survives where three clusters meet.
- Saving and loading a model, like `CATSDetector(**model.main_params)`, reproduces it. Each round trip shortened the STFT window by one sample and appended the catalog functions once more. A model saved by CATS 0.3 loads with the window CATS 0.3 would have given it.
- `BaseScoring.main_params` of the tuner raised a `TypeError`; the plot of the PSD denoiser's result raised an `AttributeError`.
- `plot()` of a window without clusters no longer raises "Invalid vmin or vmax". `plot(picks=True)` of a denoiser's result draws the peaks when the catalog has no arrivals; it drew nothing. The traces of `plot_multi()` have the colour range of their common colorbar; each was drawn in its own.

### Faster
Pretuned models on the sample data (3 components, 10 stations, 70 000 samples; two stations for the CWT), 4 cores, seconds:

| | 0.3.6 | 0.4.0 | 0.3.6, noise added | 0.4.0, noise added |
|---|---|---|---|---|
| Detector | 0.23 | 0.14 | 0.24 | 0.19 |
| Multitrace detector | 1.05 | 0.16 | 0.28 | 0.21 |
| Denoiser | 0.66 | 0.22 | 0.59 | 0.38 |
| Multitrace denoiser | 0.64 | 0.25 | 0.66 | 0.38 |
| CWT denoiser | 3.12 | 0.97 | 1.10 | 0.89 |

- The STFT, the CWT, the noise estimation, the clustering and the catalog have new numba kernels. The clustering works on runs of pixels instead of single ones.
- Results keep the intermediate arrays only when asked, and the number of chunks follows from a model of the memory each stage takes.
- `import cats` takes 1.7 s instead of 16 s once the kernels are compiled: all of them are cached, and the plotting libraries load on first use.
- Saving the figures of detected segments (`plot_all_segments_to_file`): 12 figures in 6 s instead of 26 s. The new `result.figure()` draws the panels of `plot()` straight into a matplotlib figure, 0.5 s for the whole sample record.
- Many files (`detect_on_files`, `denoise_on_files`) and many figures are processed in parallel when that is predicted to be faster.

### New
- `CATSDenoiserMODWT`: denoising on the maximal overlap discrete wavelet transform.
- `model.describe()`: the parameters with their units, ranges and meaning; `cats.describe_attributes()`: the columns of the catalog.
- More cluster attributes in the catalog: centroids, spreads, skewness, kurtosis, entropy and flatness in time and frequency, and arrival estimates.
- The first `import cats`, which compiles the numba kernels, tells the expected time and shows a progress bar. Later imports load the kernels from the cache and print nothing (`CATS_COMPILE_NOTICE=0` switches it off).
- `load_pretuned_CATS(..., dt_sec=...)` sets parameters, such as the sampling interval of the data, on loading.
- A test suite (`tests/`) and an accuracy benchmark on synthetic records with known events (`benchmarks/`).

### Changed
- Python 3.11 or later is required. `ssqueezepy` is no longer needed; the default `stft_backend` is `'fft'`, with the same coefficients. The old backend remains available with the `sparse` extra.
- Unknown parameter names and values out of range raise an error. They were ignored.
- Models are saved as JSON and results as `.npz`. Files saved as `.pickle` by CATS 0.3 load with `load(path, allow_pickle=True)`; unpickling runs code, so only load files you trust.
- Intermediate arrays (`spectrogram`, `coefficients`, ...) are returned when `full_info` names them; reading a missing one raises an error that says so.
- `CATSDenoiserCWT` estimates the noise in stationary frames of 30 s by default. The frame was a fraction of a second, which an event could fill.
- The catalog no longer has `Energy_peak`, `Energy_mean` and `Energy_sum` by default; the `SNR_*` columns remain. To get them back, add the kernel `EnergyStatistics("spectrogram")` of `cats.stages.attributes` to `cluster_attribute_kernels`. The start and end of a cluster are extended by exactly half a frame step (they differ by a few milliseconds).
- The spectrogram panels of `plot()` are images on a log-frequency grid that keeps every bin. They show the maximum of the bins and frames behind each pixel, so narrow lines and short events stay visible in long records. All panels have the same width and height, with less space between the rows. The frequency axis is labelled in powers of 10 (10⁰, 10¹, 10²) with minor ticks between them. The new argument `shared_colorbars` sets the colour range of the trimmed, clustered and weighted panels: `True` gives them the range of the spectrogram they come from, so that a colour means the same amplitude in all; `False` gives each panel its own range, as before; `'auto'` (default) is `True` when the values of every panel cover at least half of that range, in decades, and else `False`. `plot_multi()` decides once for all traces. `frequency_scale='exact'` draws the cells as before, `'linear'` the bins in Hz.
- The default of `cluster_size_f_Hz` is 3 Hz; it was 15 Hz, which removed most clusters of the sample data. With noise added, the F1 score of the default detector there goes from 0.21 to 0.73, and the median error of the default denoiser from 1.00 (nothing kept) to 0.26. Set `cluster_size_f_Hz=15` for the old results. The pretuned models have their own values.
- A cluster must reach both `cluster_size_f_Hz` and `cluster_size_f_octaves`; the octaves replaced the hertz before. For a minimum in octaves alone set `cluster_size_f_Hz=0` (a negative value is refused). The CWT denoiser uses the octaves alone, and the pretuned models are not affected.
- `TopoPhaseSeparator` is now two classes, `TopoPhaseSeparator1D` and `TopoPhaseSeparator2D`. `dt_sec` and `on_distribution_name` are required by all separators.
- `BandpassDenoiser` requires `dt_sec`.
- The `jup` extra installs JupyterLab 4.6.4 or later. It pinned version 4.2.5, which has known vulnerabilities.
- Removed: the interactive plots (`interactive=True` of `plot` and `plot_traces`, and the manual picking with `allow_picking=True`). To zoom, open `result.figure()` in a matplotlib window: the spectrograms are redrawn at full detail (`decimate=False` keeps every sample of the traces as well).
- Removed: `cats.misc.new_picker`, and functions that nothing in the package used, among them `Associate` and `PickFeatures` of `cats.core.association` and `BEDATE` of `cats.core.date`.
- The code is organised in packages by stage (`cats.stages`, `cats.tf`, `cats.io`, `cats.plotting`, `cats.common`, `cats.baselines`). The old import paths (`cats.core.*`, `cats.misc.*`, `cats.baseclass`) still work.
