"""Remote smoke-test mode of ``scripts/docker_smoke_test.py`` against a local stub API.

The stub (127.0.0.1 only) imitates the service's endpoints and can be told to
misbehave: require a bearer token, return bad scores, non-JSON errors, wrong
versions, redirects. No cloud access.
"""

import http.server
import importlib.util
import json
import sys
import threading
import types
import uuid
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "docker_smoke_test.py"
_spec = importlib.util.spec_from_file_location("docker_smoke_test", SCRIPT)
smoke = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = smoke  # dataclasses need the module registered
_spec.loader.exec_module(smoke)

VERSION = "sha256-c80eefe58b25"
TOKEN = "eyJhbGciOiJSUzI1NiJ9.test-token-value.signature"
TOKEN_ENV = "TEST_SMOKE_BEARER_TOKEN"


@pytest.fixture()
def api():
    """Stub churn API. Mutate ``api.cfg`` to change behavior; ``api.seen`` records requests."""
    state = types.SimpleNamespace(
        cfg={"token": None, "version": VERSION, "score": 0.42, "negative_tenure_status": 422,
             "ready_sequence": [], "predict_raw": None, "echo_auth_on_500": False, "redirect": False,
             "request_id_echoes_auth": False},
        seen=[])

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, status, body, content_type="application/json", headers=()):
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            for k, v in headers:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _authorized(self):
            auth = self.headers.get("Authorization")
            state.seen.append((self.command, self.path, auth))
            cfg = state.cfg
            if cfg["redirect"]:
                self._send(302, b"", "text/plain", [("Location", "http://198.51.100.1/steal")])
                return False
            if cfg["token"] and auth != f"Bearer {cfg['token']}":
                if cfg["echo_auth_on_500"]:
                    self._send(500, f"<html>bad header {auth}</html>".encode(), "text/html")
                else:
                    self._send(403, b"<html>Forbidden</html>", "text/html")
                return False
            return True

        def do_GET(self):  # noqa: N802
            if not self._authorized():
                return
            cfg = state.cfg
            if self.path == "/health":
                self._send(200, {"status": "ok"})
            elif self.path == "/ready":
                if cfg["ready_sequence"]:
                    status, body = cfg["ready_sequence"].pop(0)
                    self._send(status, body, "text/html" if isinstance(body, bytes) else "application/json")
                else:
                    self._send(200, {"status": "ready", "model_version": cfg["version"]})
            elif self.path == "/model_version":
                self._send(200, {"model_version": cfg["version"]})
            else:
                self._send(404, {"detail": "Not Found"})

        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if not self._authorized():
                return
            cfg = state.cfg
            if body.get("tenure", 0) < 0:
                self._send(cfg["negative_tenure_status"], {"detail": [{"loc": ["body", "tenure"]}]})
            elif cfg["predict_raw"] is not None:
                self._send(200, cfg["predict_raw"], "application/json")
            else:
                self._send(200, {"churn_risk_score": cfg["score"], "model_version": cfg["version"],
                                 "request_id": (self.headers["Authorization"] if cfg["request_id_echoes_auth"]
                                                else str(uuid.uuid4())), "warnings": []})

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_port}"
    yield state
    server.shutdown()
    server.server_close()


@pytest.fixture(autouse=True)
def fast_polling(monkeypatch):
    monkeypatch.setattr(smoke, "POLL_INTERVAL_S", 0.01)
    monkeypatch.delenv(TOKEN_ENV, raising=False)


def run_remote(url, *extra, timeout="2"):
    return smoke.main(["remote", url, "--expected-model-version", VERSION, "--timeout", timeout, *extra])


# ---------------------------------------------------------------- success paths


def test_remote_passes_and_sends_bearer_token_from_env(api, monkeypatch, capsys):
    api.cfg["token"] = TOKEN
    monkeypatch.setenv(TOKEN_ENV, TOKEN)

    assert run_remote(api.url, "--token-env", TOKEN_ENV) == 0
    paths = {(m, p) for m, p, _ in api.seen}
    assert {("GET", "/health"), ("GET", "/ready"), ("GET", "/model_version"), ("POST", "/predict")} <= paths
    assert {auth for _, _, auth in api.seen} == {f"Bearer {TOKEN}"}
    out = capsys.readouterr()
    assert "all smoke checks passed" in out.out
    assert TOKEN not in out.out + out.err


def test_remote_without_token_env_sends_no_authorization(api):
    assert run_remote(api.url) == 0
    assert {auth for _, _, auth in api.seen} == {None}


def test_integer_score_is_accepted(api):
    api.cfg["score"] = 1
    assert run_remote(api.url) == 0


def test_non_json_ready_errors_are_tolerated_while_polling(api, capsys):
    api.cfg["ready_sequence"] = [(503, b"<html>Service Unavailable</html>"), (502, b"Bad gateway")]
    assert run_remote(api.url) == 0


# ---------------------------------------------------------------- token handling


@pytest.mark.parametrize("value", [None, "", "   "], ids=["unset", "empty", "blank"])
def test_missing_token_fails_before_any_request(api, monkeypatch, capsys, value):
    if value is not None:
        monkeypatch.setenv(TOKEN_ENV, value)
    assert run_remote(api.url, "--token-env", TOKEN_ENV) == 1
    assert api.seen == []
    assert TOKEN_ENV in capsys.readouterr().err


def test_rejected_token_fails_fast_without_leaking_it(api, monkeypatch, capsys):
    api.cfg["token"] = "the-right-token"
    monkeypatch.setenv(TOKEN_ENV, TOKEN)

    assert run_remote(api.url, "--token-env", TOKEN_ENV, timeout="30") == 1
    assert len(api.seen) == 1  # 403 on /ready is fatal, no polling until the timeout
    err = capsys.readouterr().err
    assert "HTTP 403" in err and TOKEN not in err


def test_token_echoed_by_server_is_redacted(api, monkeypatch, capsys):
    api.cfg.update(token="the-right-token", echo_auth_on_500=True)
    monkeypatch.setenv(TOKEN_ENV, TOKEN)

    assert run_remote(api.url, "--token-env", TOKEN_ENV, timeout="0.1") == 1
    out = capsys.readouterr()
    assert TOKEN not in out.out + out.err
    assert "[REDACTED]" in out.err


def test_token_in_passing_response_field_is_redacted(api, monkeypatch, capsys):
    """A server-controlled field echoed into a PASS line must not leak the token."""
    api.cfg.update(token=TOKEN, request_id_echoes_auth=True)
    monkeypatch.setenv(TOKEN_ENV, TOKEN)

    assert run_remote(api.url, "--token-env", TOKEN_ENV) == 0
    out = capsys.readouterr()
    assert TOKEN not in out.out + out.err
    assert "request_id is nonempty (got 'Bearer [REDACTED]')" in out.out


def test_token_never_sent_over_plain_http_to_remote_host(monkeypatch, capsys):
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    assert run_remote("http://churn-api.example.com", "--token-env", TOKEN_ENV) == 1
    assert "plain HTTP" in capsys.readouterr().err


def test_redirects_are_not_followed(api, monkeypatch):
    """A 302 must not forward the Authorization header to another host."""
    api.cfg["redirect"] = True
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    assert run_remote(api.url, "--token-env", TOKEN_ENV, timeout="0.1") == 1
    assert all(p != "/steal" for _, p, _ in api.seen)


# ---------------------------------------------------------------- validation failures


@pytest.mark.parametrize("score", [True, False, 1.5, -0.1, "0.5", None],
                         ids=["true", "false", "above-1", "negative", "string", "null"])
def test_invalid_scores_fail(api, score):
    api.cfg["score"] = score
    assert run_remote(api.url) == 1


@pytest.mark.parametrize("raw", [b'{"churn_risk_score": NaN, "model_version": "%s", "request_id": "x"}',
                                 b'{"churn_risk_score": Infinity, "model_version": "%s", "request_id": "x"}'],
                         ids=["nan", "infinity"])
def test_non_finite_scores_fail(api, raw):
    api.cfg["predict_raw"] = raw.replace(b"%s", VERSION.encode())
    assert run_remote(api.url) == 1


def test_non_json_prediction_fails_cleanly(api, capsys):
    api.cfg["predict_raw"] = b"<html>upstream error</html>"
    assert run_remote(api.url) == 1
    assert "POST /predict" in capsys.readouterr().err


def test_empty_request_id_fails(api):
    api.cfg["predict_raw"] = json.dumps(
        {"churn_risk_score": 0.5, "model_version": VERSION, "request_id": "  "}).encode()
    assert run_remote(api.url) == 1


def test_wrong_model_version_fails(api, capsys):
    api.cfg["version"] = "sha256-000000000000"
    assert run_remote(api.url) == 1
    assert "GET /ready model_version" in capsys.readouterr().err


def test_negative_tenure_must_be_422(api):
    api.cfg["negative_tenure_status"] = 200
    assert run_remote(api.url) == 1


def test_readiness_timeout_is_bounded(api, capsys):
    api.cfg["ready_sequence"] = [(503, {"status": "unavailable"})] * 1000
    assert run_remote(api.url, timeout="0.2") == 1
    assert "not ready after" in capsys.readouterr().err


def test_unreachable_service_fails_within_timeout(capsys):
    assert run_remote("http://127.0.0.1:9", timeout="0.2") == 1  # port 9 (discard): connection refused
    assert "not ready after" in capsys.readouterr().err


@pytest.mark.parametrize("version", ["c80eefe58b25", "sha256-C80EEFE58B25", "sha256-c80e", ""])
def test_malformed_expected_version_rejected_before_requests(api, version):
    assert smoke.main(["remote", api.url, "--expected-model-version", version]) == 1
    assert api.seen == []


@pytest.mark.parametrize("url", ["ftp://x", "https://", "https://u:p@host", "https://host/?q=1"])
def test_malformed_base_url_rejected(url):
    assert run_remote(url) == 1


# ---------------------------------------------------------------- backward-compatible local mode


def test_local_check_mode_still_works(api, tmp_path):
    model_path = smoke.prepare(tmp_path)
    from customer_churn_ml.persistence import load_metadata
    api.cfg["version"] = load_metadata(model_path)["model_version"]
    assert smoke.main(["check", api.url, str(tmp_path), "--timeout", "2"]) == 0
    assert {auth for _, _, auth in api.seen} == {None}
