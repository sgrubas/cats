"""The versioned formats of models and results (`cats.io.formats`): the JSON
encoding of parameters, model and result round trips, the legacy pickles, migrations and versions."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

import cats
from cats.baseclass import CATSResult
from cats.stages import attributes
from cats.core.phaseseparation import SplinePhaseSeparator
from cats.io import formats
from tests.regression_utils import REF_DIR, load_model
from tests.test_cats_regression import params_equal

LEGACY = REF_DIR / "legacy"


@pytest.fixture(scope="module")
def sample():
    data = cats.import_sample_data()
    return data["data"][..., :30000], float(data["dt"])


def same_result(a, b):
    assert a.available() == b.available()
    for name in a.available():
        va, vb = getattr(a, name), getattr(b, name)
        if name == "cluster_catalogs":
            pd.testing.assert_frame_equal(va, vb)
        elif isinstance(va, np.ndarray) and va.dtype == object:
            assert va.shape == vb.shape and all(np.array_equal(va[i], vb[i]) for i in np.ndindex(va.shape))
        else:
            assert np.array_equal(va, vb), name
    assert a.history.history == b.history.history and a.memory_info == b.memory_info
    assert set(a.main_params) == set(b.main_params)
    for key in a.main_params:
        assert params_equal(a.main_params[key], b.main_params[key]), key
    for name in ("dt_sec", "tf_dt_sec", "tf_t0_sec", "time_npts", "tf_time_npts", "minSNR"):
        assert getattr(a, name) == getattr(b, name), name
    assert np.array_equal(a.frequencies, b.frequencies) and np.array_equal(a.time_frames, b.time_frames)


# ----------------------------------------------------------------------------- encoding
def module_function(x):
    return x


def test_parameter_encoding_round_trip():
    params = {"a": (1.0, np.float64(2.5)), "b": [np.int32(3), "s", None], "c": {"d": True, "e": 1e-300},
              "f": np.max, "g": module_function, "h": np.arange(4, dtype=np.int16),
              "kernels": attributes.default_attribute_kernels("spectrogram", "E"),
              "adapter": attributes.PerClusterFunction(module_function),
              "separator": SplinePhaseSeparator(dt_sec=0.01, on_distribution_name="spectrogram")}
    text = json.dumps(formats.encode_params(params))  # JSON-able
    back = formats.decode_params(json.loads(text))
    assert back["a"] == (1.0, 2.5) and isinstance(back["a"], tuple)
    assert back["b"] == [3, "s", None] and back["c"] == {"d": True, "e": 1e-300}
    assert back["f"] is np.max and back["g"] is module_function
    assert np.array_equal(back["h"], params["h"]) and back["h"].dtype == np.int16
    for kernel, original in zip(back["kernels"], params["kernels"]):
        assert type(kernel) is type(original) and kernel.to_spec() == original.to_spec()
        assert kernel.columns == original.columns
    assert back["adapter"].func is module_function
    assert isinstance(back["separator"], SplinePhaseSeparator)
    assert back["separator"].model_dump() == params["separator"].model_dump()


def test_unnamed_callable_is_refused(sample):
    x, dt = sample
    model = load_model("detector", dt, cluster_catalogs_filter=lambda df: df)
    with pytest.raises(ValueError, match="cluster_catalogs_filter"):
        formats.encode_params(model.main_params)
    with pytest.raises(ValueError, match="cluster_catalogs_filter"):
        model.save("never_written")


# ----------------------------------------------------------------------------- models
@pytest.mark.parametrize("kind, base", [("detector", "STFT"), ("denoiser", "STFT"), ("denoiser", "CWT")])
def test_model_json_round_trip(sample, tmp_path, kind, base):
    x, dt = sample
    model = load_model(kind, dt, base=base)
    path = model.save(tmp_path / f"{kind}_{base}")
    assert path.suffix == ".json"
    document = json.loads(path.read_text())
    assert document["format_version"] == formats.FORMAT_VERSION and document["class"].endswith(type(model).__name__)
    loaded = type(model).load(tmp_path / f"{kind}_{base}")  # from the stem
    assert set(loaded.main_params) == set(model.main_params)
    for key in model.main_params:
        assert params_equal(loaded.main_params[key], model.main_params[key]), key
    with pytest.raises(TypeError):
        (cats.CATSDenoiser if kind == "detector" else cats.CATSDetector).load(path)


def test_misc_models_json_round_trip(tmp_path):
    misc = cats.misc
    models = [misc.STALTADetector(dt_sec=0.01, short_window_sec=0.5, long_window_sec=10.0, threshold=3.0,
                                  min_duration_sec=0.2, min_separation_sec=1.0),
              misc.PSDDetector(dt_sec=0.01, threshold=0.065, min_duration_sec=0.2, min_separation_sec=1.0, stft_window_sec=0.5),
              misc.PSDDenoiser(dt_sec=0.01, threshold=0.065, min_duration_sec=0.2, min_separation_sec=1.0, stft_window_sec=0.5),
              misc.BandpassDenoiser(dt_sec=0.01, f1_Hz=2.0, f2_Hz=40.0)]
    for k, model in enumerate(models):
        path = model.save(tmp_path / f"misc_{k}")
        assert path.suffix == ".json"
        loaded = type(model).load(path)
        assert set(loaded.main_params) == set(model.main_params)
        for key in model.main_params:
            assert params_equal(loaded.main_params[key], model.main_params[key]), key


def test_model_pickle_when_asked(sample, tmp_path):
    """A pickle is written on request and loads only with `allow_pickle=True` (unpickling runs
    any code the file carries); a stem never resolves to a pickle."""
    x, dt = sample
    model = load_model("detector", dt)
    path = model.save(tmp_path / "model", format="pickle")
    assert path.suffix == ".pickle"
    with pytest.raises(ValueError, match="allow_pickle"):
        cats.CATSDetector.load(path)
    with pytest.raises(FileNotFoundError, match=r"\.json"):
        cats.CATSDetector.load(tmp_path / "model")  # the stem resolves to JSON only
    with pytest.warns(DeprecationWarning):
        loaded = cats.CATSDetector.load(path, allow_pickle=True)
    assert loaded.main_params.keys() == model.main_params.keys()
    with pytest.warns(DeprecationWarning):
        model.save(tmp_path / "other", as_dict=True)
    result = model.detect(x[..., :5000], verbose=False)
    saved = result.save(tmp_path / "result.pickle")
    with pytest.raises(ValueError, match="allow_pickle"):
        cats.CATSDetectionResult.load(saved)
    with pytest.raises(FileNotFoundError, match=r"\.npz"):
        cats.CATSDetectionResult.load(tmp_path / "result")
    with pytest.warns(DeprecationWarning):
        assert cats.CATSDetectionResult.load(saved, allow_pickle=True).time_npts == 5000


# ----------------------------------------------------------------------------- results
@pytest.mark.parametrize("full_info", [False, "plot", True])
def test_detection_result_npz_round_trip(sample, tmp_path, full_info):
    x, dt = sample
    result = load_model("detector", dt).detect(x, verbose=False, full_info=full_info)
    path = result.save(tmp_path / f"detection_{full_info}", compress=(full_info is True))
    assert path.suffix == ".npz"
    with np.load(path) as archive:  # readable with numpy alone
        meta = json.loads(str(archive["meta"]))
        assert meta["format_version"] == formats.FORMAT_VERSION and "detected_intervals_values" in archive.files
    loaded = cats.CATSDetectionResult.load(tmp_path / f"detection_{full_info}")
    assert type(loaded) is cats.CATSDetectionResult
    same_result(result, loaded)
    with pytest.raises(TypeError):
        cats.CATSDenoisingResult.load(path)


@pytest.mark.parametrize("base", ["STFT", "CWT"])
def test_denoising_result_npz_round_trip(sample, tmp_path, base):
    x, dt = sample
    x = x if base == "STFT" else x[:, 0, :]
    result = load_model("denoiser", dt, base=base).denoise(x, verbose=False, full_info="plot")
    path = result.save(tmp_path / f"denoising_{base}")
    loaded = CATSResult.load(path)
    assert type(loaded) is type(result)
    same_result(result, loaded)


def test_result_with_stats_round_trip(sample, tmp_path):
    obspy = pytest.importorskip("obspy")
    x, dt = sample
    traces = x.reshape(-1, x.shape[-1])[:3]
    stream = cats.io.convert_dict_to_stream({"data": traces,
                                             "stats": [obspy.core.trace.Stats({"delta": dt, "station": f"S{k}"}) for k in range(3)]})
    result = load_model("detector", dt).detect(stream, verbose=False)
    loaded = cats.CATSDetectionResult.load(result.save(tmp_path / "with_stats"))
    assert loaded.stats.shape == result.stats.shape
    for a, b in zip(loaded.stats.ravel(), result.stats.ravel()):
        assert a.station == b.station and a.delta == b.delta and a.starttime == b.starttime


def test_chunked_to_file_names(sample, tmp_path):
    x, dt = sample
    model = load_model("detector", dt)
    model.detect_to_file(x, tmp_path / "sub" / "result.mat", verbose=False)
    assert (tmp_path / "sub" / "result.npz").is_file()  # the folder kept, the extension replaced
    loaded = cats.CATSDetectionResult.load(tmp_path / "sub" / "result")
    assert loaded.time_npts == x.shape[-1]


# ----------------------------------------------------------------------------- legacy, migrations, versions
@pytest.mark.parametrize("name", ["detector_CATS", "detector_mCATS", "denoiser_CATS", "denoiser_mCATS",
                                  "denoiser_CATS_CWT", "denoiser_mCATS_CWT"])
def test_legacy_pretuned_pickles_match_the_json_models(name):
    """The shipped JSON models hold the parameters of the pickles they replaced (the drifted keys migrated)."""
    kind = "detector" if name.startswith("detector") else "denoiser"
    cls = cats.CATSDenoiserCWT if name.endswith("CWT") else (cats.CATSDetector if kind == "detector" else cats.CATSDenoiser)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        old = cls.load(LEGACY / f"{name}.pickle", allow_pickle=True)
    assert any(w.category is DeprecationWarning for w in caught)
    assert not any("does not declare" in str(w.message) for w in caught)  # every drifted key is migrated or dropped
    overrides = {} if name.endswith("CWT") else {"stft_backend": "ssqueezepy"}  # the loader's default is 'fft'
    new = cats.load_pretuned_CATS(kind, multitrace="mCATS" in name, time_frequency_base="CWT" if name.endswith("CWT") else "STFT",
                                  **overrides)
    for key in old.main_params:
        assert params_equal(old.main_params[key], new.main_params[key]), key


def test_migrations_and_unknown_keys():
    params = {"dt_sec": 0.01, "cluster_size_f_logHz": 0.5, "cluster_catalogs": False, "made_up": 1}
    with pytest.warns(UserWarning, match="made_up"):
        migrated = formats.migrate_params(params, cats.CATSDetector, "test")
    assert migrated == {"dt_sec": 0.01, "cluster_size_f_octaves": 0.5}  # the model forbids unknown keys: dropped


def test_newer_format_version_is_refused(tmp_path):
    document = {"format_version": formats.FORMAT_VERSION + 1, "class": "cats.detection:CATSDetector",
                "params": {"dt_sec": 0.01}}
    path = tmp_path / "future.json"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="newer"):
        cats.CATSDetector.load(path)
    document["format_version"] = "1"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="format_version"):
        cats.CATSDetector.load(path)


def test_ragged_csr_round_trip():
    ragged = np.empty((2, 2), dtype=object)
    ragged[0, 0], ragged[0, 1] = np.array([[1.0, 2.0], [3.0, 4.0]]), np.zeros((0, 2))
    ragged[1, 0], ragged[1, 1] = np.array([[5.0, 6.0]]), np.zeros((0, 2))
    values, offsets, shape, inner = formats.ragged_to_csr(ragged)
    back = formats.csr_to_ragged(values, offsets, shape, inner)
    assert back.shape == (2, 2) and all(np.array_equal(back[i], ragged[i]) for i in np.ndindex(2, 2))


def test_kernel_names_and_query_filter_round_trip(sample, tmp_path):
    """A model with registry-named kernels and a query-string filter saves as JSON by name and loads back."""
    x, dt = sample
    model = cats.CATSDetector(dt_sec=dt, cluster_attribute_kernels=["bounding_box", "energy_statistics:spectrogram"],
                              cluster_catalogs_filter="SNR_mean > 4 and Nonzero_Bins > 3")
    path = model.save(tmp_path / "named")
    document = json.loads(path.read_text())
    kernels = document["params"]["cluster_attribute_kernels"]
    assert kernels == ["bounding_box", "energy_statistics:spectrogram"]  # names are stored as given
    assert document["params"]["cluster_catalogs_filter"] == "SNR_mean > 4 and Nonzero_Bins > 3"
    loaded = cats.CATSDetector.load(path)
    assert loaded.main_params["cluster_attribute_kernels"] == model.main_params["cluster_attribute_kernels"]
    instances = cats.CATSDetector(dt_sec=dt, cluster_attribute_kernels=[attributes.BoundingBox(),
                                                                        attributes.EnergyStatistics("spectrogram")])
    document = json.loads(instances.save(tmp_path / "instances").read_text())
    assert document["params"]["cluster_attribute_kernels"][0]["__kernel__"] == "bounding_box"  # registered: by name
    assert document["params"]["cluster_attribute_kernels"][1]["kwargs"] == {"distribution": "spectrogram", "prefix": "Energy"}
    back = cats.CATSDetector.load(tmp_path / "instances")
    assert [type(k).__name__ for k in back.cluster_attribute_kernels] == ["BoundingBox", "EnergyStatistics"]
    pd.testing.assert_frame_equal(loaded.detect(x, verbose=False).cluster_catalogs,
                                  back.detect(x, verbose=False).cluster_catalogs.pipe(
                                      lambda c: c[c.eval("SNR_mean > 4 and Nonzero_Bins > 3")]))


def test_json_model_with_a_bad_filter_is_refused(sample, tmp_path):
    """The filter string a model file carries is checked when the model is built, so a crafted file
    fails at load with the construct named."""
    x, dt = sample
    path = load_model("detector", dt).save(tmp_path / "model")
    document = json.loads(path.read_text())
    document["params"]["cluster_catalogs_filter"] = "__import__('os').system('echo owned')"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="__import__"):
        cats.CATSDetector.load(path)

