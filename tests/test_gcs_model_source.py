"""GCS model source: URI parsing, download, retry policy, config and FastAPI startup.

No cloud access: app-level tests use an in-memory fake client; the SDK tests
run the real google-cloud-storage client against a throwaway HTTP server on
127.0.0.1, with api_core's clock faked so backoff sleeps take no time.
"""

import http.server
import threading
import types
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from google.api_core import exceptions as gexc
from google.api_core.retry import retry_base, retry_unary
from google.auth.credentials import AnonymousCredentials
from google.cloud import storage

from customer_churn_ml import artifact_store, persistence
from customer_churn_ml.api.main import (
    DEFAULT_MODEL_PATH,
    EXPECTED_SHA256_ENV,
    MODEL_PATH_ENV,
    MODEL_SOURCE_ENV,
    MODEL_URI_ENV,
    ModelConfigError,
    create_app,
    resolve_model_config,
)
from customer_churn_ml.api.schemas import ChurnPredictionRequest
from customer_churn_ml.artifact_store import (
    DOWNLOAD_RETRY,
    DOWNLOAD_RETRY_BUDGET_S,
    DOWNLOAD_TIMEOUT,
    GcsUri,
    download_model_artifacts,
    parse_gcs_uri,
)
from customer_churn_ml.evaluation import positive_class_proba
from customer_churn_ml.persistence import ArtifactIntegrityError, load_metadata, save_model
from synthetic_artifact import PAYLOAD, fit_synthetic_pipeline  # tests/ helper module

BUCKET = "churn-models"
MODEL_OBJECT = "prod/v1/churn.joblib"
URI = f"gs://{BUCKET}/{MODEL_OBJECT}"
DOCKERFILE_MODEL_PATH = "/app/models/churn_random_forest.joblib"


# ---------------------------------------------------------------- fakes and fixtures


class FakeGcs:
    """In-memory stand-in for ``storage.Client`` (bucket -> blob -> download_to_filename)."""

    def __init__(self, objects: dict[str, bytes]):
        self.objects = dict(objects)  # object name -> bytes (single bucket)
        self.errors: dict[str, Exception] = {}  # object name -> exception to raise
        self.downloads: list[dict] = []

    def bucket(self, bucket_name):
        assert bucket_name == BUCKET
        return types.SimpleNamespace(blob=lambda name: _FakeBlob(self, name))


class _FakeBlob:
    def __init__(self, gcs: FakeGcs, name: str):
        self.gcs, self.name = gcs, name

    def download_to_filename(self, filename, *, timeout, retry):
        self.gcs.downloads.append(
            {"object": self.name, "dest": Path(filename), "timeout": timeout, "retry": retry})
        if self.name in self.gcs.errors:
            Path(filename).write_bytes(b"partial")  # leave a partial file behind, like a failed stream
            raise self.gcs.errors[self.name]
        if self.name not in self.gcs.objects:
            raise gexc.NotFound(f"No such object: {BUCKET}/{self.name}")
        Path(filename).write_bytes(self.gcs.objects[self.name])


def artifact_objects(model_path: Path, model_object: str = MODEL_OBJECT) -> dict[str, bytes]:
    """The two GCS objects for a locally saved artifact."""
    sidecar = GcsUri(BUCKET, model_object).metadata_object
    return {model_object: model_path.read_bytes(),
            sidecar: persistence.metadata_path_for(model_path).read_bytes()}


@pytest.fixture(scope="module")
def fitted():
    return fit_synthetic_pipeline()


@pytest.fixture(scope="module")
def saved(tmp_path_factory, fitted):
    """A synthetic artifact saved with the production ``save_model``."""
    path, _ = save_model(fitted, tmp_path_factory.mktemp("artifact") / "model.joblib", {"synthetic": True})
    return path


@pytest.fixture(scope="module")
def other_saved(tmp_path_factory):
    """A different, self-consistent artifact (replacement model + matching sidecar)."""
    path, _ = save_model(fit_synthetic_pipeline(seed=1), tmp_path_factory.mktemp("other") / "model.joblib")
    return path


@pytest.fixture()
def gcs(monkeypatch, saved):
    """Fake GCS holding ``saved``; installed as ``storage.Client`` (counts client creations)."""
    fake = FakeGcs(artifact_objects(saved))
    fake.clients_created = 0

    def client_factory():
        fake.clients_created += 1
        return fake

    monkeypatch.setattr(artifact_store.storage, "Client", client_factory)
    return fake


@pytest.fixture()
def no_gcs(monkeypatch):
    """Fail if any GCS client is created (i.e. before any network access)."""
    def forbidden(*args, **kwargs):
        raise AssertionError("GCS client created")

    monkeypatch.setattr(artifact_store.storage, "Client", forbidden)


@pytest.fixture()
def gcs_env(monkeypatch, saved):
    """Valid GCS configuration, plus the Dockerfile's local default path (must be ignored)."""
    monkeypatch.setenv(MODEL_SOURCE_ENV, "gcs")
    monkeypatch.setenv(MODEL_URI_ENV, URI)
    monkeypatch.setenv(EXPECTED_SHA256_ENV, load_metadata(saved)["artifact_sha256"])
    monkeypatch.setenv(MODEL_PATH_ENV, DOCKERFILE_MODEL_PATH)


@pytest.fixture()
def no_unpickle(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("joblib.load called despite failed verification")

    monkeypatch.setattr(persistence.joblib, "load", forbidden)


def start_app():
    """Run the app lifespan (startup); the caller must exit the returned client."""
    return TestClient(create_app())


def assert_temp_files_removed(gcs: FakeGcs):
    assert gcs.downloads, "expected at least one download"
    for d in gcs.downloads:
        assert not d["dest"].exists()
        assert not d["dest"].parent.exists()


# ---------------------------------------------------------------- URI parsing


def test_parse_gcs_uri_and_sidecar_name():
    uri = parse_gcs_uri("gs://churn-models/prod/v1.2/churn.model.joblib")
    assert uri == GcsUri("churn-models", "prod/v1.2/churn.model.joblib")
    assert uri.metadata_object == "prod/v1.2/churn.model.json"
    assert str(uri) == "gs://churn-models/prod/v1.2/churn.model.joblib"
    assert parse_gcs_uri("gs://b_1.x/a//b.joblib").metadata_object == "a//b.json"  # kept verbatim


@pytest.mark.parametrize("uri", [
    "", "churn-models/m.joblib", "https://storage.googleapis.com/b/m.joblib", "gs://", "gs://bucket",
    "gs://bucket/", "gs://Bucket/m.joblib", "gs://b/m.joblib", "gs://bucket/m.pkl", "gs://bucket/dir/",
    "gs://bucket/.joblib", "gs://bucket/m.joblib ", " gs://bucket/m.joblib", "gs://bucket/m.json",
])
def test_parse_gcs_uri_rejects_invalid(uri):
    with pytest.raises(ValueError):
        parse_gcs_uri(uri)


# ---------------------------------------------------------------- download context manager


def test_download_fetches_both_objects_and_cleans_up(saved):
    fake = FakeGcs(artifact_objects(saved))
    with download_model_artifacts(parse_gcs_uri(URI), client=fake) as path:
        assert path.read_bytes() == saved.read_bytes()
        assert persistence.metadata_path_for(path).read_bytes() == \
            persistence.metadata_path_for(saved).read_bytes()
        persistence.verify_artifact(path)  # filename relationship works for the strict checks
    assert [d["object"] for d in fake.downloads] == [MODEL_OBJECT, "prod/v1/churn.json"]
    assert all(d["retry"] is DOWNLOAD_RETRY and d["timeout"] == DOWNLOAD_TIMEOUT for d in fake.downloads)
    assert_temp_files_removed(fake)


def test_download_cleans_up_when_caller_raises(saved):
    fake = FakeGcs(artifact_objects(saved))
    with pytest.raises(RuntimeError, match="boom"):
        with download_model_artifacts(parse_gcs_uri(URI), client=fake):
            raise RuntimeError("boom")
    assert_temp_files_removed(fake)


# ---------------------------------------------------------------- retry policy (configuration)


def test_retry_policy_configuration():
    assert DOWNLOAD_RETRY._timeout == DOWNLOAD_RETRY_BUDGET_S == 30.0
    assert (DOWNLOAD_RETRY._initial, DOWNLOAD_RETRY._maximum, DOWNLOAD_RETRY._multiplier) == (1.0, 8.0, 2.0)
    connect, read = DOWNLOAD_TIMEOUT
    assert 0 < connect <= read <= DOWNLOAD_RETRY_BUDGET_S


@pytest.mark.parametrize("exc, retried", [
    (gexc.ServiceUnavailable("503"), True),
    (gexc.TooManyRequests("429"), True),
    (gexc.InternalServerError("500"), True),
    (gexc.GatewayTimeout("504"), True),
    (ConnectionError("reset"), True),
    (gexc.Forbidden("403"), False),
    (gexc.Unauthorized("401"), False),
    (gexc.NotFound("404"), False),
    (gexc.BadRequest("400"), False),
    (ArtifactIntegrityError("checksum"), False),
    (ValueError("config"), False),
])
def test_retry_predicate(exc, retried):
    assert DOWNLOAD_RETRY._predicate(exc) is retried


# ---------------------------------------------------------------- SDK retry behavior (real client, local server)


class FakeClock:
    """Replaces ``time`` inside api_core's retry modules: sleeps advance a virtual clock."""

    def __init__(self):
        self.now, self.sleeps = 0.0, []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture()
def fake_clock(monkeypatch):
    clock = FakeClock()
    for module in (retry_unary, retry_base):
        monkeypatch.setattr(module, "time", clock)
    return clock


@pytest.fixture()
def gcs_server(monkeypatch):
    """Local HTTP server answering GCS media downloads from ``responses`` (status, body) in order.

    The last response repeats once the list is exhausted. ``requests`` records download requests;
    any other request is recorded in ``other_requests`` and fails the test at teardown.

    SDK >= 3.18 otherwise starts a background thread per client that GETs bucket metadata for
    trace attributes, using api_core's default retry. ``fake_clock`` patches ``time`` in those
    retry modules process-wide, so that thread's backoff sleeps (possibly from a previous test's
    client, after its server closed) were recorded as download sleeps: the CI flake in
    ``test_sdk_does_not_retry_permanent_errors[404-NotFound]``. Disable it, as production does
    (``cd.yml`` sets the same variable on Cloud Run).
    """
    monkeypatch.setenv("DISABLE_GCS_PYTHON_CLIENT_OTEL_BUCKET_METADATA", "true")
    state = types.SimpleNamespace(responses=[(200, b"")], requests=[], other_requests=[])

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if not self.path.startswith("/download/"):
                state.other_requests.append(self.path)
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            state.requests.append(self.path)
            status, body = state.responses[min(len(state.requests), len(state.responses)) - 1]
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state.client = storage.Client(
        project="test", credentials=AnonymousCredentials(),
        client_options={"api_endpoint": f"http://127.0.0.1:{server.server_port}"})
    yield state
    server.shutdown()
    server.server_close()
    assert state.other_requests == [], "unexpected non-download SDK requests (background activity?)"


def _sdk_download(state, tmp_path):
    dest = tmp_path / "model.joblib"
    state.client.bucket(BUCKET).blob(MODEL_OBJECT).download_to_filename(
        str(dest), timeout=DOWNLOAD_TIMEOUT, retry=DOWNLOAD_RETRY)
    return dest


def test_sdk_retries_transient_503_then_succeeds(gcs_server, fake_clock, tmp_path):
    gcs_server.responses = [(503, b"busy"), (503, b"busy"), (200, b"model-bytes")]
    assert _sdk_download(gcs_server, tmp_path).read_bytes() == b"model-bytes"
    assert len(gcs_server.requests) == 3
    assert len(fake_clock.sleeps) == 2
    assert all(0 <= s <= cap for s, cap in zip(fake_clock.sleeps, (1.0, 2.0)))  # full jitter


@pytest.mark.parametrize("status, error", [(403, gexc.Forbidden), (404, gexc.NotFound)])
def test_sdk_does_not_retry_permanent_errors(gcs_server, fake_clock, tmp_path, status, error):
    gcs_server.responses = [(status, b"no")]
    with pytest.raises(error):
        _sdk_download(gcs_server, tmp_path)
    assert len(gcs_server.requests) == 1 and fake_clock.sleeps == []


def test_sdk_stops_retrying_within_budget(gcs_server, fake_clock, tmp_path):
    gcs_server.responses = [(503, b"busy")]
    with pytest.raises(gexc.RetryError):
        _sdk_download(gcs_server, tmp_path)
    assert 1 < len(gcs_server.requests) < 50
    assert sum(fake_clock.sleeps) <= DOWNLOAD_RETRY_BUDGET_S  # never sleeps past the budget


# ---------------------------------------------------------------- configuration


def test_explicit_model_path_overrides_environment(monkeypatch):
    monkeypatch.setenv(MODEL_SOURCE_ENV, "gcs")
    monkeypatch.setenv(MODEL_URI_ENV, "not-a-uri")
    config = resolve_model_config("some/model.joblib")
    assert (config.source, config.local_path, config.gcs_uri, config.expected_sha256) == \
        ("local", Path("some/model.joblib"), None, None)


def test_local_config_defaults():
    assert resolve_model_config(environ={}).local_path == DEFAULT_MODEL_PATH
    config = resolve_model_config(environ={MODEL_SOURCE_ENV: "local", MODEL_PATH_ENV: "x.joblib",
                                           MODEL_URI_ENV: URI})
    assert (config.source, config.local_path, config.gcs_uri) == ("local", Path("x.joblib"), None)


def test_gcs_config_ignores_local_path(saved):
    sha = load_metadata(saved)["artifact_sha256"]
    config = resolve_model_config(environ={
        MODEL_SOURCE_ENV: "gcs", MODEL_URI_ENV: URI, EXPECTED_SHA256_ENV: sha,
        MODEL_PATH_ENV: DOCKERFILE_MODEL_PATH})
    assert (config.source, config.local_path, config.gcs_uri, config.expected_sha256) == \
        ("gcs", None, GcsUri(BUCKET, MODEL_OBJECT), sha)


GOOD_SHA = "a" * 64


@pytest.mark.parametrize("env", [
    {MODEL_SOURCE_ENV: "s3"},
    {MODEL_SOURCE_ENV: "GCS", MODEL_URI_ENV: URI, EXPECTED_SHA256_ENV: GOOD_SHA},
    {MODEL_SOURCE_ENV: ""},
    {MODEL_SOURCE_ENV: "gcs", EXPECTED_SHA256_ENV: GOOD_SHA},
    {MODEL_SOURCE_ENV: "gcs", MODEL_URI_ENV: "", EXPECTED_SHA256_ENV: GOOD_SHA},
    {MODEL_SOURCE_ENV: "gcs", MODEL_URI_ENV: "gs://bucket/model.pkl", EXPECTED_SHA256_ENV: GOOD_SHA},
    {MODEL_SOURCE_ENV: "gcs", MODEL_URI_ENV: URI},
    {MODEL_SOURCE_ENV: "gcs", MODEL_URI_ENV: URI, EXPECTED_SHA256_ENV: "A" * 64},
    {MODEL_SOURCE_ENV: "gcs", MODEL_URI_ENV: URI, EXPECTED_SHA256_ENV: "sha256-aaaaaaaaaaaa"},
    {MODEL_SOURCE_ENV: "local", EXPECTED_SHA256_ENV: "not-a-digest"},
], ids=["unsupported", "uppercase-source", "empty-source", "gcs-no-uri", "gcs-empty-uri",
        "gcs-bad-uri", "gcs-no-sha", "gcs-uppercase-sha", "gcs-model-version-as-sha", "local-bad-sha"])
def test_invalid_config_fails_startup_before_network(monkeypatch, no_gcs, env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    app = create_app()
    with pytest.raises(ModelConfigError):
        with TestClient(app):
            pass
    assert app.state.service is None


# ---------------------------------------------------------------- startup: local mode unchanged


def test_local_mode_startup_unchanged(monkeypatch, no_gcs, saved):
    monkeypatch.setenv(MODEL_PATH_ENV, str(saved))
    for source in (None, "local"):
        if source:
            monkeypatch.setenv(MODEL_SOURCE_ENV, source)
        with start_app() as client:
            assert client.get("/ready").json()["model_version"] == load_metadata(saved)["model_version"]
            assert client.post("/predict", json=PAYLOAD).status_code == 200


def test_local_mode_enforces_expected_sha256_when_set(monkeypatch, no_gcs, saved, other_saved):
    monkeypatch.setenv(MODEL_PATH_ENV, str(saved))
    monkeypatch.setenv(EXPECTED_SHA256_ENV, load_metadata(other_saved)["artifact_sha256"])
    with pytest.raises(ArtifactIntegrityError, match="trusted"):
        with start_app():
            pass


# ---------------------------------------------------------------- startup: gcs mode


def test_gcs_startup_downloads_verifies_and_cleans_up(gcs, gcs_env, saved, fitted, caplog):
    with caplog.at_level("INFO", logger="customer_churn_ml"), start_app() as client:
        assert [d["object"] for d in gcs.downloads] == [MODEL_OBJECT, "prod/v1/churn.json"]
        assert_temp_files_removed(gcs)  # deleted once the model is in memory

        version = load_metadata(saved)["model_version"]
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").json() == {"status": "ready", "model_version": version}
        assert client.get("/model_version").json() == {"model_version": version}

        # Several predictions: no further downloads; scores match the pipeline directly.
        responses = [client.post("/predict", json=PAYLOAD) for _ in range(5)]
        assert {r.status_code for r in responses} == {200}
        expected = float(positive_class_proba(
            fitted, pd.DataFrame([ChurnPredictionRequest.model_validate(PAYLOAD).to_model_input()]))[0])
        assert {r.json()["churn_risk_score"] for r in responses} == {expected}
        assert {r.json()["model_version"] for r in responses} == {version}
        assert client.post("/predict", json={**PAYLOAD, "tenure": -1}).status_code == 422
        assert len(gcs.downloads) == 2 and gcs.clients_created == 1

    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("model source=gcs") for m in messages)
    assert any(m.startswith("model artifacts downloaded uri=" + URI) for m in messages)
    assert any("model verified and loaded source=gcs model_version=" + version in m for m in messages)


def test_gcs_mode_ignores_valid_local_model(gcs, gcs_env, monkeypatch, saved, other_saved):
    """Even a loadable file at CHURN_MODEL_PATH is not used in gcs mode."""
    monkeypatch.setenv(MODEL_PATH_ENV, str(other_saved))
    with start_app() as client:
        assert client.get("/model_version").json()["model_version"] == \
            load_metadata(saved)["model_version"]


@pytest.mark.parametrize("error", [
    gexc.NotFound("sidecar missing"),
    gexc.RetryError("retry budget exhausted", cause=gexc.ServiceUnavailable("503")),
], ids=["metadata-missing", "metadata-retries-exhausted"])
def test_metadata_download_failure_aborts_startup_and_cleans_up(gcs, gcs_env, error, caplog):
    gcs.errors["prod/v1/churn.json"] = error
    app = create_app()
    with caplog.at_level("ERROR", logger="customer_churn_ml"), pytest.raises(type(error)):
        with TestClient(app):
            pass
    assert app.state.service is None
    assert [d["object"] for d in gcs.downloads] == [MODEL_OBJECT, "prod/v1/churn.json"]
    assert_temp_files_removed(gcs)  # including the already downloaded model
    assert f"model initialization failed source=gcs error_type={type(error).__name__}" in caplog.text


def test_permission_failure_aborts_without_local_fallback(gcs, gcs_env, monkeypatch, saved, no_unpickle):
    monkeypatch.setenv(MODEL_PATH_ENV, str(saved))  # a valid local model exists but must not be used
    gcs.errors[MODEL_OBJECT] = gexc.Forbidden("storage.objects.get denied")
    app = create_app()
    with pytest.raises(gexc.Forbidden):
        with TestClient(app):
            pass
    assert app.state.service is None
    assert len(gcs.downloads) == 1  # the application does not retry either
    assert_temp_files_removed(gcs)


def test_trusted_checksum_mismatch_prevents_deserialization(gcs, gcs_env, monkeypatch, other_saved, no_unpickle):
    monkeypatch.setenv(EXPECTED_SHA256_ENV, load_metadata(other_saved)["artifact_sha256"])
    app = create_app()
    with pytest.raises(ArtifactIntegrityError, match="trusted expected checksum"):
        with TestClient(app):
            pass
    assert app.state.service is None
    assert len(gcs.downloads) == 2  # integrity failures are not retried
    assert_temp_files_removed(gcs)


def test_replacement_model_with_matching_metadata_rejected(gcs, gcs_env, other_saved, no_unpickle):
    """Bucket holds a different, self-consistent model + sidecar; the trusted checksum rejects it."""
    gcs.objects = artifact_objects(other_saved)
    app = create_app()
    with pytest.raises(ArtifactIntegrityError, match="trusted expected checksum"):
        with TestClient(app):
            pass
    assert app.state.service is None
    assert_temp_files_removed(gcs)


def test_corrupted_download_rejected(gcs, gcs_env, no_unpickle):
    gcs.objects[MODEL_OBJECT] += b"\x00"
    with pytest.raises(ArtifactIntegrityError, match="Checksum mismatch"):
        with start_app():
            pass
    assert_temp_files_removed(gcs)
