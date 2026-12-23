# Bundled data and models

`SampleDataset.zip` holds `SampleDataset.npy`, a synthetic three-component record of ten receivers, 70000
samples each at about 512 Hz (`dt` 0.00195 s), and `SampleDatasetMeta.json` with `dt`, the time axis `time`
and the receiver coordinates `x`. The components are in the order E, N, Z; N is zero, the model is two-dimensional.
The data are synthetic, made by the author for the tutorials, the tests and the pretuned models; they are not a
recording of any instrument and carry no third-party terms. They are distributed under the repository's licence
(`LICENSE.md`). `cats.import_sample_data()` loads them.

`pretuned/` holds the JSON models `load_pretuned_CATS` ships (the detector and the denoiser, single- and
multi-trace, STFT and CWT), tuned on the sample.
