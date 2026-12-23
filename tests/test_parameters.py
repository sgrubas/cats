"""Parameter metadata and the catalogue: every field classified, the
classification, the tunable set, the unknown-parameter error, derived quantities, `main_params` against
`resolved_params`, and the tuner's search space from the catalogue."""

import json
import warnings

import numpy as np
import pytest

import cats
from cats.common import parameters
from cats.core.timefrequency import CWTOperator, STFTOperator
from cats.tune.tuners import BaseScoring
from tests.regression_utils import load_model

MAJOR = {"dt_sec", "stft_window_sec", "stft_overlap", "freq_bandpass_Hz", "minSNR", "stationary_frame_sec",
         "cluster_size_t_sec", "cluster_size_f_Hz", "cluster_size_f_octaves", "cluster_distance_t_sec",
         "cluster_distance_f_Hz", "cluster_distance_f_octaves", "clustering_multitrace", "cluster_size_trace",
         "cluster_distance_trace"}
MINOR = {"stft_window_type", "date_Nmin_percentile", "date_bigSNR", "bedate_freq_grouping_Hz",
         "bedate_freq_grouping_octaves", "aggr_clustering_axis", "background_weight", "nvoices",
         "bandpass_scale_octaves"}
SECONDARY = {"date_Q", "date_original_mode", "stft_backend", "stft_kwargs", "stft_nfft", "full_aggregated_mask",
             "phase_separation", "cluster_catalogs_funcs", "cluster_attribute_kernels",
             "cluster_feature_distributions", "cluster_catalogs_opts", "cluster_catalogs_filter", "name",
             "inverse_transform", "projection", "transform", "wavelet_type", "scales_type", "cwt_kwargs",
             "define_scales_by_bandpass", "modwt_levels", "chunk_context_sec"}  # one pipeline: the switches and the CWT fields on every model
TUNABLE = (MAJOR - {"dt_sec"}) | {"date_Nmin_percentile", "date_bigSNR"}


@pytest.fixture(scope="module")
def dt():
    return float(cats.import_sample_data()["dt"])


@pytest.mark.parametrize("cls", [cats.CATSDetector, cats.CATSDenoiser, cats.CATSDenoiserCWT, STFTOperator, CWTOperator])
def test_every_field_is_classified(cls):
    infos = parameters.parameter_infos(cls)
    assert infos
    for info in infos:
        assert info.level in parameters.LEVELS, (cls.__name__, info.name)
        assert info.stage in parameters.STAGES and info.doc, (cls.__name__, info.name)
        assert info.unit is None or info.unit in parameters.UNITS


def test_classification(dt):
    model = load_model("detector", dt)
    infos = {info.name: info for info in parameters.parameter_infos(model)}
    assert set(infos) == MAJOR | MINOR | SECONDARY
    assert {n for n, i in infos.items() if i.level == "major"} == MAJOR
    assert {n for n, i in infos.items() if i.level == "minor"} == MINOR
    assert {n for n, i in infos.items() if i.level == "secondary"} == SECONDARY
    assert set(model.tunable_parameters()) == TUNABLE
    assert infos["stft_window_sec"].search == [0.064, 0.128, 0.256, 0.512, 1.024, 2.048]
    assert infos["minSNR"].search == (4.0, 15.0) and infos["stationary_frame_sec"].search is None
    assert infos["stft_overlap"].bounds == {"ge": 0.0, "lt": 1.0}


def test_catalog_table_and_describe(dt, capsys):
    model = load_model("detector", dt)
    table = model.parameter_catalog()
    assert list(table.columns) == list(parameters.ParameterInfo._fields)
    assert (table["owner"] == "CATSDetector").sum() == len(MAJOR | MINOR | SECONDARY)
    assert (table["owner"] == "STFT").sum() == len(STFTOperator.model_fields)  # the operator's fields follow
    own = table[table["owner"] == "CATSDetector"]
    rank = {"major": 0, "minor": 1, "secondary": 2}
    for _, group in own.groupby("stage", sort=False):  # inside a stage the levels come in order
        levels = [rank[lv] for lv in group["level"]]
        assert levels == sorted(levels)
    assert list(table["owner"]).index("STFT") == len(own)  # the model's rows first, then the operator's
    assert len(model.parameter_catalog(level="major", tunable=True)) == len(TUNABLE - {"dt_sec"} & MAJOR)
    model.describe(level="major")
    out = capsys.readouterr().out
    assert "minSNR" in out and "[CATSDetector: bedate]" in out and "search (4.0, 15.0)" in out
    derived = model.derived_quantities()
    assert {"stft_hop_len", "min_duration_len", "frequency_groups_indexes"} <= set(derived["name"])
    assert derived.set_index("name").loc["stft_hop_sec", "unit"] == "sec"


def test_unknown_parameter_raises_with_the_closest_name(dt):
    with pytest.raises(parameters.UnknownParameterError, match="did you mean 'cluster_size_f_Hz'"):
        cats.CATSDetector(dt_sec=dt, cluster_size_f_hz=1.0)
    with pytest.raises(parameters.UnknownParameterError, match="'no_such_thing'"):
        cats.CATSDenoiserCWT(dt_sec=dt, no_such_thing=1.0)
    with pytest.raises(Exception, match="stft_overlap"):  # other validation errors stay pydantic's
        cats.CATSDetector(dt_sec=dt, stft_overlap=1.5)


def test_json_with_an_unknown_key_loads_without_it(dt, tmp_path):
    model = load_model("detector", dt)
    path = model.save(tmp_path / "model")
    document = json.loads(path.read_text())
    document["params"]["cluster_catalogs"] = False  # a dropped legacy key
    document["params"]["typo_param"] = 3
    path.write_text(json.dumps(document))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = cats.CATSDetector.load(path)
    assert any("typo_param" in str(w.message) for w in caught)
    assert not any("cluster_catalogs" in str(w.message) and "typo_param" not in str(w.message) for w in caught)
    assert loaded.main_params.keys() == model.main_params.keys()


def test_derived_quantities_are_read_only_and_inputs_stay_inputs(dt):
    model = cats.CATSDetector(dt_sec=dt, stft_window_sec=1.0)
    assert model.stationary_frame_sec is None  # the input as given
    assert model.resolved.stationary_frame_sec > 0 and model.resolved.freq_bandpass_Hz[1] > 0
    assert model.stft_hop_len == model.resolved.stft_hop_len > 0
    with pytest.raises(Exception):
        model.stft_hop_len = 3
    with pytest.raises(Exception):
        model.some_new_attribute = 1
    assert "stationary_frame_sec" not in model.main_params and "stationary_frame_sec" in model.resolved_params
    again = cats.CATSDetector(**model.main_params)
    assert again.main_params == model.main_params  # idempotent
    resolved = cats.CATSDetector(**model.resolved_params)  # the resolved values are valid inputs
    assert resolved.resolved.stft_hop_len == model.stft_hop_len


def test_pretuned_json_values_are_the_resolved_ones(dt):
    """The shipped JSON models hold resolved values (saved from the tuned pickles), so building a model from
    them and resolving again changes nothing."""
    model = cats.load_pretuned_CATS("detector", dt_sec=dt)
    for name in ("stft_nfft", "bedate_freq_grouping_Hz"):
        assert np.allclose(model.main_params[name], model.resolved_params[name]), name
    # the band was tuned at 1 kHz sampling (0 to 500 Hz) and is clipped to the sample's Nyquist here
    given, resolved = model.main_params["freq_bandpass_Hz"], model.resolved_params["freq_bandpass_Hz"]
    assert given[0] <= resolved[0] and resolved[1] <= given[1] and resolved[1] == model.stft_frequency[-1]
    # the frame length is re-quantised to the sample's hop (the model was tuned at another dt): within one hop
    assert abs(model.resolved_params["stationary_frame_sec"] - model.main_params["stationary_frame_sec"]) <= model.stft_hop_sec


def test_results_record_the_resolved_parameters(dt):
    x = cats.import_sample_data()["data"][..., :20000]
    model = cats.CATSDetector(dt_sec=dt)
    result = model.detect(x, verbose=False)
    assert result.main_params["stationary_frame_sec"] == model.resolved.stationary_frame_sec
    assert result.main_params["freq_bandpass_Hz"] == model.resolved.freq_bandpass_Hz
    assert cats.CATSDetector.from_result(result).stft_hop_len == model.stft_hop_len


class FakeTrial:
    """Records what a search space asks for."""

    def __init__(self):
        self.calls = {}

    def suggest_float(self, name, low, high, log=False):
        self.calls[name] = ("float", low, high, log)
        return low

    def suggest_int(self, name, low, high, log=False):
        self.calls[name] = ("int", low, high, log)
        return low

    def suggest_categorical(self, name, choices):
        self.calls[name] = ("categorical", tuple(choices))
        return choices[0]


def test_search_space_from_the_catalog(dt, capsys):
    model = load_model("detector", dt)
    scoring = BaseScoring(operator=model, generator_x_and_y=lambda: [], metric_functions={})
    space = scoring.search_space()
    assert set(space) == {"stft_window_sec", "stft_overlap", "minSNR", "cluster_size_t_sec", "cluster_size_f_Hz",
                          "cluster_size_f_octaves", "cluster_distance_t_sec", "cluster_distance_f_Hz",
                          "clustering_multitrace"}
    assert space["stft_window_sec"][0] == "categorical" and space["minSNR"] == ("float", 4.0, 15.0, False)
    assert space["clustering_multitrace"] == ("categorical", [False, True])
    assert "stationary_frame_sec" in capsys.readouterr().out  # no range: named as skipped
    with_ranges = scoring.search_space(names=["minSNR", "stationary_frame_sec"], ranges={"stationary_frame_sec": (10.0, 300.0)})
    assert with_ranges == {"minSNR": ("float", 4.0, 15.0, False), "stationary_frame_sec": ("float", 10.0, 300.0, False)}
    trial = FakeTrial()
    params = scoring.suggest(trial, names=["minSNR", "cluster_size_trace"], ranges={"cluster_size_trace": (1, 3)})
    assert params == {"minSNR": 4.0, "cluster_size_trace": 1} and trial.calls["cluster_size_trace"][0] == "int"
    assert scoring.main_params == model.main_params


def test_parameter_state_is_shared_and_reset_returns_the_model():
    """One `ParameterStateMixin` behind the pipelines, the transforms and the baselines. `reset_params`
    rebuilds the instance from the recorded init arguments (`main_params` for the classes that record none)
    and returns it, so `model.reset_params(...)` can be chained."""
    from cats.baselines.bandpass import BandpassDenoiser
    from cats.baselines.psd import PSDDetector
    from cats.baselines.stalta import STALTADetector
    from cats.common.parameters import ParameterStateMixin
    from cats.tf.modwt import MODWTOperator

    instances = [cats.load_pretuned_CATS("detector", dt_sec=0.01),
                 STFTOperator(window_specs=("hann", 0.5), dt_sec=0.01),
                 CWTOperator(dt_sec=0.01, nv=8),
                 MODWTOperator(),
                 STALTADetector(dt_sec=0.01, long_window_sec=5.0, short_window_sec=0.5, min_duration_sec=0.2,
                                min_separation_sec=0.5, threshold=3.0),
                 PSDDetector(dt_sec=0.01, min_duration_sec=0.2, min_separation_sec=0.5, threshold=3.0),
                 BandpassDenoiser(dt_sec=0.01)]
    for model in instances:
        assert isinstance(model, ParameterStateMixin), type(model)
        before = model.main_params
        assert set(before) <= set(type(model).model_fields) and all(v is not None for v in before.values())
        assert set(model.all_params) == set(type(model).model_fields)
        assert model.reset_params() is model
        assert repr(model.main_params) == repr(before), type(model)
    detector = instances[0]
    assert detector.reset_params(minSNR=6.5).minSNR == 6.5 and detector.init_params["minSNR"] == 6.5
