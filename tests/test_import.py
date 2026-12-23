"""Smoke tests: the package imports and bundled data is reachable."""

import cats


def test_package_has_version():
    assert isinstance(cats.__version__, str)


def test_cats_exposes_main_classes():
    for name in ("CATSDetector", "CATSDenoiser", "CATSDenoiserCWT",
                 "import_sample_data", "load_pretuned_CATS", "read_data"):
        assert hasattr(cats, name), name


def test_pretuned_models_load():
    detector = cats.load_pretuned_CATS("detector")
    denoiser = cats.load_pretuned_CATS("denoiser", time_frequency_base="CWT")
    assert isinstance(detector, cats.CATSDetector)
    assert isinstance(denoiser, cats.CATSDenoiserCWT)


def test_sample_data_loads():
    data = cats.import_sample_data()
    assert "data" in data
