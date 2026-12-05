"""Docker smoke test for the churn inference service (used by CI).

Two steps, run from the repository root with the dev environment (``uv run``)::

    python scripts/docker_smoke_test.py prepare <model_dir>
    python scripts/docker_smoke_test.py check <base_url> <model_dir> [--timeout SECONDS]

``prepare`` fits the small synthetic Pipeline from ``tests/synthetic_artifact.py``
and saves it with the production ``save_model`` (checksum + model_version
sidecar), so the container's strict ``load_verified_model`` accepts it. No
real data, no production model.

``check`` waits (bounded) for ``GET /ready``, then runs HTTP checks against
the running container. Exits non-zero on the first failed check. Uses only
the standard library for HTTP so the checks see exactly what a client sees.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tests"))  # shared synthetic fixtures live in tests/

from synthetic_artifact import PAYLOAD, fit_synthetic_pipeline  # noqa: E402

from customer_churn_ml.persistence import load_metadata, save_model  # noqa: E402

MODEL_FILENAME = "smoke_model.joblib"
REQUEST_TIMEOUT_S = 5.0


class SmokeTestFailure(AssertionError):
    """A smoke check failed."""


def prepare(model_dir: Path) -> Path:
    """Fit and save the synthetic model; return the model path."""
    model_path, _ = save_model(
        fit_synthetic_pipeline(),
        model_dir / MODEL_FILENAME,
        {"synthetic": True, "purpose": "docker smoke test"},
    )
    return model_path


def http(method: str, url: str, body: dict | None = None) -> tuple[int, dict]:
    """Send a JSON request; return (status, parsed JSON body). HTTP errors are returned, not raised."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as resp:
            return resp.status, json.loads(resp.read() or b"null")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"null")


def wait_until_ready(base_url: str, timeout_s: float) -> None:
    """Poll ``/ready`` until it returns 200 or ``timeout_s`` elapses."""
    deadline = time.monotonic() + timeout_s
    last = "no response"
    while time.monotonic() < deadline:
        try:
            status, _ = http("GET", f"{base_url}/ready")
            if status == 200:
                return
            last = f"HTTP {status}"
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            last = repr(exc)
        time.sleep(1)
    raise SmokeTestFailure(f"service not ready after {timeout_s:.0f}s (last: {last})")


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeTestFailure(message)
    print(f"PASS {message}")


def check(base_url: str, model_dir: Path, timeout_s: float) -> None:
    """Run all smoke checks; raise ``SmokeTestFailure`` on the first failure."""
    expected_version = load_metadata(model_dir / MODEL_FILENAME)["model_version"]
    wait_until_ready(base_url, timeout_s)

    status, body = http("GET", f"{base_url}/health")
    expect(status == 200, f"GET /health -> 200 (got {status})")

    status, body = http("GET", f"{base_url}/ready")
    expect(status == 200, f"GET /ready -> 200 (got {status})")

    status, body = http("POST", f"{base_url}/predict", PAYLOAD)
    expect(status == 200, f"POST /predict valid payload -> 200 (got {status}: {body})")
    score = body.get("churn_risk_score")
    expect(isinstance(score, float) and math.isfinite(score) and 0.0 <= score <= 1.0,
           f"churn_risk_score is finite and in [0, 1] (got {score!r})")
    expect(body.get("model_version") == expected_version,
           f"model_version == {expected_version} (got {body.get('model_version')!r})")
    request_id = body.get("request_id")
    expect(isinstance(request_id, str) and request_id.strip() != "",
           f"request_id is nonempty (got {request_id!r})")

    status, body = http("POST", f"{base_url}/predict", {**PAYLOAD, "tenure": -1})
    expect(status == 422, f"POST /predict negative tenure -> 422 (got {status})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="write the synthetic model + sidecar")
    p.add_argument("model_dir", type=Path)
    c = sub.add_parser("check", help="run HTTP checks against a running service")
    c.add_argument("base_url")
    c.add_argument("model_dir", type=Path)
    c.add_argument("--timeout", type=float, default=60.0, help="readiness timeout (s)")
    args = parser.parse_args(argv)

    if args.command == "prepare":
        print(f"wrote {prepare(args.model_dir)}")
        return 0
    try:
        check(args.base_url.rstrip("/"), args.model_dir, args.timeout)
    except SmokeTestFailure as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return 1
    print("all smoke checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
