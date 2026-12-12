"""Suite-wide test isolation."""

import pytest

from customer_churn_ml.api.main import (
    EXPECTED_SHA256_ENV,
    MODEL_PATH_ENV,
    MODEL_SOURCE_ENV,
    MODEL_URI_ENV,
)

MODEL_CONFIG_ENV = (MODEL_SOURCE_ENV, MODEL_PATH_ENV, MODEL_URI_ENV, EXPECTED_SHA256_ENV)


@pytest.fixture(autouse=True)
def isolate_model_config_env(monkeypatch):
    """Start every test with no CHURN_MODEL_* / CHURN_EXPECTED_SHA256 set.

    The app reads these at startup, so values from the parent environment (e.g. a
    CI job's production model pin) must not reach tests that build ``create_app()``.
    Tests that exercise environment-based configuration set them via ``monkeypatch``.
    """
    for name in MODEL_CONFIG_ENV:
        monkeypatch.delenv(name, raising=False)
