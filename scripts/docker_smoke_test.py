"""Smoke test for the churn inference service (local container in CI, Cloud Run in CD).

Run from the repository root with the dev environment (``uv run``)::

    python scripts/docker_smoke_test.py prepare <model_dir>
    python scripts/docker_smoke_test.py check <base_url> <model_dir> [--timeout SECONDS]
    python scripts/docker_smoke_test.py remote <base_url> --expected-model-version sha256-<12 hex>
        [--token-env ENV_VAR] [--timeout SECONDS]

``prepare`` fits the small synthetic Pipeline from ``tests/synthetic_artifact.py``
and saves it with the production ``save_model`` (checksum + model_version
sidecar), so the container's strict ``load_verified_model`` accepts it. No
real data, no production model.

``check`` (local container) and ``remote`` (deployed service) run the same
checks after a bounded wait for ``GET /ready``. ``check`` takes the expected
model version from the synthetic sidecar; ``remote`` takes it explicitly.
With ``--token-env`` the bearer token is read from that environment variable
(never from the command line); it is sent only over HTTPS (or plain HTTP to
localhost) and is redacted from every message. Redirects are not followed,
so the token is never forwarded to another host.

Exits 0 when every check passes, 1 on the first failed check. Uses only the
standard library for HTTP so the checks see exactly what a client sees.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tests"))  # shared synthetic fixtures live in tests/

from synthetic_artifact import PAYLOAD, fit_synthetic_pipeline  # noqa: E402

from customer_churn_ml.persistence import load_metadata, save_model  # noqa: E402

MODEL_FILENAME = "smoke_model.joblib"
REQUEST_TIMEOUT_S = 10.0
POLL_INTERVAL_S = 1.0
BODY_SNIPPET_CHARS = 200
MODEL_VERSION_RE = re.compile(r"sha256-[0-9a-f]{12}")
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
FATAL_READY_STATUSES = {401, 403}  # authentication/authorization problems will not fix themselves


class SmokeTestFailure(AssertionError):
    """A smoke check failed."""


@dataclass(frozen=True)
class Response:
    status: int
    json: Any  # parsed JSON body, or None if the body is not JSON
    text: str  # raw body (for diagnostics; may be HTML from a proxy)

    def snippet(self) -> str:
        return " ".join(self.text.split())[:BODY_SNIPPET_CHARS]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Return 3xx responses as-is instead of following them (and re-sending the token)."""

    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def prepare(model_dir: Path) -> Path:
    """Fit and save the synthetic model; return the model path."""
    model_path, _ = save_model(
        fit_synthetic_pipeline(),
        model_dir / MODEL_FILENAME,
        {"synthetic": True, "purpose": "docker smoke test"},
    )
    return model_path


def http(method: str, url: str, body: dict | None = None, *, token: str | None = None) -> Response:
    """Send one request; HTTP errors are returned as a ``Response``, not raised.

    Network errors (refused connection, timeout) raise ``urllib.error.URLError``
    or ``OSError``.
    """
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with _OPENER.open(req, timeout=REQUEST_TIMEOUT_S) as resp:
            status, raw = resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        status, raw = exc.code, exc.read()
    text = raw.decode("utf-8", errors="replace")
    try:
        parsed = json.loads(text) if text else None
    except ValueError:
        parsed = None
    return Response(status, parsed, text)


def validate_base_url(base_url: str, *, with_token: bool) -> str:
    """Return the URL without a trailing slash; refuse to send a token over plain HTTP to a remote host."""
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise SmokeTestFailure(f"base URL must be http(s)://host[:port]: {base_url!r}")
    if parsed.query or parsed.fragment or parsed.username or parsed.password:
        raise SmokeTestFailure("base URL must not contain credentials, a query or a fragment")
    if with_token and parsed.scheme != "https" and parsed.hostname not in LOOPBACK_HOSTS:
        raise SmokeTestFailure("refusing to send a bearer token over plain HTTP to a non-local host")
    return base_url.rstrip("/")


def read_token(env_name: str) -> str:
    """Bearer token from ``env_name``; fail (without echoing anything) if it is unset or blank."""
    token = os.environ.get(env_name, "").strip()
    if not token:
        raise SmokeTestFailure(f"environment variable {env_name} is unset or empty")
    return token


def redact(text: str, token: str | None) -> str:
    return text.replace(token, "[REDACTED]") if token else text


def wait_until_ready(base_url: str, timeout_s: float, *, token: str | None = None) -> None:
    """Poll ``/ready`` until 200 or ``timeout_s`` elapses. 401/403 fail at once."""
    deadline = time.monotonic() + timeout_s
    last = "no response"
    while True:
        try:
            resp = http("GET", f"{base_url}/ready", token=token)
            if resp.status == 200:
                return
            if resp.status in FATAL_READY_STATUSES:
                raise SmokeTestFailure(f"GET /ready rejected with HTTP {resp.status} (check the token "
                                       "audience and the caller's run.invoker permission)")
            last = f"HTTP {resp.status}: {resp.snippet()}"
        except (urllib.error.URLError, OSError) as exc:
            last = f"{type(exc).__name__}: {getattr(exc, 'reason', exc)}"
        if time.monotonic() + POLL_INTERVAL_S > deadline:
            raise SmokeTestFailure(f"service not ready after {timeout_s:.0f}s (last: {last})")
        time.sleep(POLL_INTERVAL_S)


def _expect(condition: bool, message: str, *, token: str | None = None) -> None:
    """Print a redacted PASS line, or raise with the redacted message.

    Messages embed server-controlled values, so both outcomes are redacted.
    """
    message = redact(message, token)
    if not condition:
        raise SmokeTestFailure(message)
    print(f"PASS {message}")


def is_valid_score(score: Any) -> bool:
    """A JSON number (not a boolean), finite, in [0, 1]."""
    return (isinstance(score, (int, float)) and not isinstance(score, bool)
            and math.isfinite(score) and 0.0 <= score <= 1.0)


def _field(resp: Response, name: str) -> Any:
    return resp.json.get(name) if isinstance(resp.json, dict) else None


def run_checks(base_url: str, expected_version: str, *, timeout_s: float, token: str | None = None) -> None:
    """All smoke checks against a running service; raise ``SmokeTestFailure`` on the first failure."""
    def expect(condition: bool, message: str) -> None:  # every check redacts the token
        _expect(condition, message, token=token)

    wait_until_ready(base_url, timeout_s, token=token)

    resp = http("GET", f"{base_url}/health", token=token)
    expect(resp.status == 200, f"GET /health -> 200 (got {resp.status})")

    resp = http("GET", f"{base_url}/ready", token=token)
    expect(resp.status == 200, f"GET /ready -> 200 (got {resp.status})")
    expect(_field(resp, "model_version") == expected_version,
           f"GET /ready model_version == {expected_version} (got {_field(resp, 'model_version')!r})")

    resp = http("GET", f"{base_url}/model_version", token=token)
    expect(resp.status == 200 and _field(resp, "model_version") == expected_version,
           f"GET /model_version -> 200 with {expected_version} "
           f"(got {resp.status}, {_field(resp, 'model_version')!r})")

    resp = http("POST", f"{base_url}/predict", PAYLOAD, token=token)
    expect(resp.status == 200 and isinstance(resp.json, dict),
           f"POST /predict valid payload -> 200 JSON (got {resp.status}: {resp.snippet()})")
    score = _field(resp, "churn_risk_score")
    expect(is_valid_score(score), f"churn_risk_score is a finite number in [0, 1] (got {score!r})")
    expect(_field(resp, "model_version") == expected_version,
           f"prediction model_version == {expected_version} (got {_field(resp, 'model_version')!r})")
    request_id = _field(resp, "request_id")
    expect(isinstance(request_id, str) and request_id.strip() != "",
           f"request_id is nonempty (got {request_id!r})")

    resp = http("POST", f"{base_url}/predict", {**PAYLOAD, "tenure": -1}, token=token)
    expect(resp.status == 422, f"POST /predict negative tenure -> 422 (got {resp.status})")


def check(base_url: str, model_dir: Path, timeout_s: float) -> None:
    """Local container checks; the expected version comes from the synthetic sidecar."""
    expected_version = load_metadata(model_dir / MODEL_FILENAME)["model_version"]
    run_checks(validate_base_url(base_url, with_token=False), expected_version, timeout_s=timeout_s)


def remote(base_url: str, expected_version: str, timeout_s: float, token_env: str | None) -> None:
    """Deployed-service checks with an explicit expected version and optional bearer token."""
    if not MODEL_VERSION_RE.fullmatch(expected_version):
        raise SmokeTestFailure(f"expected model version must look like sha256-<12 hex>: {expected_version!r}")
    token = read_token(token_env) if token_env else None
    run_checks(validate_base_url(base_url, with_token=token is not None), expected_version,
               timeout_s=timeout_s, token=token)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="write the synthetic model + sidecar")
    p.add_argument("model_dir", type=Path)
    c = sub.add_parser("check", help="run HTTP checks against a local container")
    c.add_argument("base_url")
    c.add_argument("model_dir", type=Path)
    c.add_argument("--timeout", type=float, default=60.0, help="readiness timeout (s)")
    r = sub.add_parser("remote", help="run HTTP checks against a deployed service")
    r.add_argument("base_url")
    r.add_argument("--expected-model-version", required=True)
    r.add_argument("--token-env", help="name of the environment variable holding a bearer token")
    r.add_argument("--timeout", type=float, default=120.0, help="readiness timeout (s)")
    args = parser.parse_args(argv)

    if args.command == "prepare":
        print(f"wrote {prepare(args.model_dir)}")
        return 0
    token = os.environ.get(args.token_env, "").strip() if getattr(args, "token_env", None) else None
    try:
        if args.command == "check":
            check(args.base_url, args.model_dir, args.timeout)
        else:
            remote(args.base_url, args.expected_model_version, args.timeout, args.token_env)
    except SmokeTestFailure as exc:
        print(f"FAIL {redact(str(exc), token)}", file=sys.stderr)
        return 1
    except Exception as exc:  # unexpected: report the type and a redacted message, no traceback
        print(f"FAIL unexpected {type(exc).__name__}: {redact(str(exc), token)}", file=sys.stderr)
        return 1
    print("all smoke checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
