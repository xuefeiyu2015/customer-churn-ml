"""Service and API tests with a synthetic fitted model artifact (no real data or model)."""

import json
import logging
import os
import uuid

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

from customer_churn_ml.api import service as service_module
from customer_churn_ml.api.main import MODEL_PATH_ENV, create_app
from customer_churn_ml.api.schemas import ChurnPredictionRequest
from customer_churn_ml.evaluation import positive_class_proba
from customer_churn_ml.persistence import (
    ArtifactIntegrityError,
    MissingChecksumError,
    load_metadata,
    metadata_path_for,
    save_model,
)
from synthetic_artifact import NEW_CUSTOMER, PAYLOAD, fit_synthetic_pipeline  # tests/ helper module


@pytest.fixture(scope="module")
def fitted() -> Pipeline:
    return fit_synthetic_pipeline()


@pytest.fixture()
def model_path(tmp_path, fitted):
    path, _ = save_model(fitted, tmp_path / "model.joblib", {"synthetic": True})
    return path


@pytest.fixture()
def client(model_path):
    with TestClient(create_app(model_path)) as c:  # context manager runs the lifespan
        yield c


def direct_score(pipeline: Pipeline, payload: dict) -> float:
    features = pd.DataFrame([ChurnPredictionRequest.model_validate(payload).to_model_input()])
    return float(positive_class_proba(pipeline, features)[0])


# ---------------------------------------------------------------- predictions


def test_valid_prediction_returns_response_schema(client, model_path):
    r = client.post("/predict", json=PAYLOAD)

    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"churn_risk_score", "model_version", "request_id", "warnings"}
    assert 0.0 <= body["churn_risk_score"] <= 1.0
    assert body["model_version"] == load_metadata(model_path)["model_version"]
    assert uuid.UUID(body["request_id"]).version == 4
    assert body["warnings"] == []


@pytest.mark.parametrize("payload", [PAYLOAD, NEW_CUSTOMER], ids=["existing", "new-customer"])
def test_api_score_matches_direct_pipeline_prediction(client, fitted, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    assert r.json()["churn_risk_score"] == direct_score(fitted, payload)


def test_null_total_charges_with_zero_tenure_succeeds_with_warning(client):
    r = client.post("/predict", json=NEW_CUSTOMER)
    assert r.status_code == 200
    assert r.json()["warnings"] == [service_module.NULL_TOTAL_CHARGES_WARNING]


@pytest.mark.parametrize(
    "payload",
    [
        {**PAYLOAD, "tenure": 5, "total_charges": None},
        {**PAYLOAD, "contract": "monthly"},
        {**PAYLOAD, "monthly_charges": "70.35"},
        {**PAYLOAD, "customerID": "0001-TEST"},
        {k: v for k, v in PAYLOAD.items() if k != "total_charges"},
    ],
    ids=["null-total-positive-tenure", "unknown-category", "numeric-string", "extra-field", "missing-field"],
)
def test_invalid_input_returns_422_without_inference(client, monkeypatch, payload):
    calls = []
    monkeypatch.setattr(client.app.state.service, "predict", lambda req: calls.append(req))

    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    assert calls == []


def test_nan_in_json_body_returns_422(client):
    body = json.dumps({**PAYLOAD, "monthly_charges": 0}).replace(
        '"monthly_charges": 0', '"monthly_charges": NaN')
    r = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "monthly_charges"]


def test_422_does_not_echo_input_values(client):
    r = client.post("/predict", json={**PAYLOAD, "payment_method": "secret-value"})
    assert r.status_code == 422
    assert "secret-value" not in r.text
    assert all(set(e) == {"loc", "msg", "type"} for e in r.json()["detail"])


def test_repeated_predictions_reuse_loaded_model(model_path, monkeypatch):
    loads = []
    real_load = service_module.load_verified_model
    monkeypatch.setattr(service_module, "load_verified_model",
                        lambda p, **kw: loads.append(p) or real_load(p, **kw))

    with TestClient(create_app(model_path)) as client:
        model = client.app.state.service.model
        responses = [client.post("/predict", json=PAYLOAD) for _ in range(5)]
        assert client.app.state.service.model is model

    assert loads == [model_path]  # loaded once, at startup
    assert {r.status_code for r in responses} == {200}
    assert len({r.json()["churn_risk_score"] for r in responses}) == 1


def test_request_ids_are_unique(client):
    ids = [client.post("/predict", json=PAYLOAD).json()["request_id"] for _ in range(20)]
    assert len(set(ids)) == 20


# ---------------------------------------------------------------- health / readiness / version


def test_health_ready_and_model_version(client, model_path):
    version = load_metadata(model_path)["model_version"]

    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready")
    assert r.status_code == 200 and r.json() == {"status": "ready", "model_version": version}
    r = client.get("/model_version")
    assert r.status_code == 200 and r.json() == {"model_version": version}


def test_running_app_without_service_returns_503(client):
    client.app.state.service = None  # running app, inference service unavailable

    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 503
    assert client.get("/model_version").status_code == 503
    r = client.post("/predict", json=PAYLOAD)
    assert r.status_code == 503 and r.json() == {"detail": "Model not available"}


def test_swagger_ui_and_openapi_available(client):
    assert client.get("/docs").status_code == 200
    assert "/predict" in client.get("/openapi.json").json()["paths"]


# ---------------------------------------------------------------- startup failures


def _corrupt_bytes(path):
    with open(path, "ab") as f:
        f.write(b"\x00")


def _strip_checksum(path):
    meta = metadata_path_for(path)
    sidecar = json.loads(meta.read_text())
    del sidecar["artifact_sha256"]
    meta.write_text(json.dumps(sidecar))


@pytest.mark.parametrize(
    ("break_artifact", "error"),
    [
        (lambda p: p.unlink(), FileNotFoundError),
        (lambda p: metadata_path_for(p).unlink(), FileNotFoundError),
        (_corrupt_bytes, ArtifactIntegrityError),
        (_strip_checksum, MissingChecksumError),
    ],
    ids=["missing-model", "missing-metadata", "corrupted-model", "legacy-no-checksum"],
)
def test_bad_artifact_prevents_startup(model_path, break_artifact, error):
    break_artifact(model_path)
    with pytest.raises(error):
        with TestClient(create_app(model_path)):
            pass


def test_model_path_from_environment(model_path, monkeypatch):
    monkeypatch.setenv(MODEL_PATH_ENV, str(model_path))
    with TestClient(create_app()) as client:
        assert client.get("/model_version").json()["model_version"] == \
            load_metadata(model_path)["model_version"]


# ---------------------------------------------------------------- failures and logging


@pytest.mark.parametrize("name", ["CHURN_MODEL_SOURCE", "CHURN_MODEL_URI", "CHURN_EXPECTED_SHA256"])
def test_model_config_env_is_isolated_per_test(name):
    """Regression (CD run #1): parent-environment model config must not leak into tests."""
    assert name not in os.environ


def test_local_model_rejected_under_wrong_trusted_checksum(model_path, monkeypatch):
    """A deliberately wrong CHURN_EXPECTED_SHA256 must still block startup."""
    monkeypatch.setenv(MODEL_PATH_ENV, str(model_path))
    monkeypatch.setenv("CHURN_EXPECTED_SHA256", "0" * 64)
    with pytest.raises(ArtifactIntegrityError, match="trusted expected checksum"):
        with TestClient(create_app()):
            pass


def test_unexpected_inference_error_returns_500_without_details(client, monkeypatch, caplog):
    def boom(X):
        raise RuntimeError("secret internal detail /private/path")

    monkeypatch.setattr(client.app.state.service.model, "predict_proba", boom)
    with caplog.at_level(logging.INFO, logger="customer_churn_ml"):
        r = client.post("/predict", json=PAYLOAD)

    assert r.status_code == 500
    body = r.json()
    assert body["detail"] == "Prediction failed"
    assert "secret" not in r.text and "Traceback" not in r.text and "RuntimeError" not in r.text
    failed = [rec.getMessage() for rec in caplog.records if "prediction failed" in rec.getMessage()]
    assert len(failed) == 1 and body["request_id"] in failed[0]
    assert "secret" not in caplog.text


def test_prediction_logs_metadata_but_not_features(client, caplog):
    with caplog.at_level(logging.INFO, logger="customer_churn_ml"):
        body = client.post("/predict", json=PAYLOAD).json()

    [message] = [rec.getMessage() for rec in caplog.records
                 if rec.name == "customer_churn_ml.api.service"]
    assert message.startswith("prediction succeeded")
    assert body["request_id"] in message and body["model_version"] in message
    assert "duration_ms=" in message
    for raw_value in ("Electronic check", "Fiber optic", "70.35", "844.2"):
        assert raw_value not in caplog.text
