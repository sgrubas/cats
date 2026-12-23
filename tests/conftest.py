"""Session fixtures for the regression suite: sample data, pretuned models, one full detection."""

import pytest

import cats
from tests.regression_utils import load_model, load_reference


@pytest.fixture(scope="session")
def sample():
    return cats.import_sample_data()


@pytest.fixture(scope="session")
def dt_sec(sample):
    return float(sample["dt"])


@pytest.fixture(scope="session")
def detector(sample, dt_sec):
    return load_model("detector", dt_sec)


@pytest.fixture(scope="session")
def denoiser(dt_sec):
    return load_model("denoiser", dt_sec)


@pytest.fixture(scope="session")
def denoiser_cwt(dt_sec):
    return load_model("denoiser", dt_sec, base="CWT")


@pytest.fixture(scope="session")
def detection(detector, sample):
    return detector.detect(sample["data"], verbose=False, full_info=True)


@pytest.fixture(scope="session")
def reference():
    return load_reference()
