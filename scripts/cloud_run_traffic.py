"""Validate Cloud Run traffic state for the CD workflow (stdlib only, no cloud access).

Reads the JSON of ``gcloud run services describe SERVICE --format=json``
(Knative ``serving.knative.dev/v1`` Service) and either prints ``key=value``
lines for ``$GITHUB_OUTPUT`` or exits 1 with an error::

    python scripts/cloud_run_traffic.py stable    service.json
    python scripts/cloud_run_traffic.py candidate service.json --revision R --tag T [--image IMAGE@sha256:...]
    python scripts/cloud_run_traffic.py promoted  service.json --revision R
    python scripts/cloud_run_traffic.py tag-absent service.json --tag T

Only ``status.traffic`` (what Cloud Run actually serves) is trusted, and only
when the service is Ready and has observed its latest spec generation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


class TrafficError(RuntimeError):
    """The service's traffic state is not what the workflow expects."""


def _require_ready(service: dict[str, Any]) -> dict[str, Any]:
    status = service.get("status") or {}
    generation = (service.get("metadata") or {}).get("generation")
    if status.get("observedGeneration") != generation:
        raise TrafficError(f"service status is stale (observedGeneration "
                           f"{status.get('observedGeneration')} != generation {generation})")
    ready = {c.get("type"): c.get("status") for c in status.get("conditions") or []}
    if ready.get("Ready") != "True":
        raise TrafficError(f"service is not Ready (conditions: {ready})")
    if not status.get("url", "").startswith("https://"):
        raise TrafficError(f"service has no https URL: {status.get('url')!r}")
    return status


def _serving(status: dict[str, Any]) -> list[dict[str, Any]]:
    """Traffic entries that receive a share of production traffic."""
    return [t for t in status.get("traffic") or [] if (t.get("percent") or 0) > 0]


def stable_revision(service: dict[str, Any]) -> dict[str, str]:
    """The single revision serving 100% (pinned by name, not 'latest'); else raise."""
    status = _require_ready(service)
    serving = _serving(status)
    if len(serving) != 1 or serving[0].get("percent") != 100:
        raise TrafficError(f"expected one revision with 100% traffic, got {serving}")
    entry = serving[0]
    if entry.get("latestRevision") or not entry.get("revisionName"):
        raise TrafficError(f"production traffic must be pinned to a named revision, got {entry}")
    return {"stable_revision": entry["revisionName"], "service_url": status["url"]}


def candidate(service: dict[str, Any], revision: str, tag: str, image: str | None = None) -> dict[str, str]:
    """Check the tag points to exactly ``revision``, which is ready and serves 0%; return its URL.

    With ``image``, also check the template that produced ``revision`` uses exactly that image
    and that minimum instances stay 0 (revision and service level).
    """
    status = _require_ready(service)
    if image is not None:
        template = (service.get("spec") or {}).get("template") or {}
        name = (template.get("metadata") or {}).get("name")
        images = [c.get("image") for c in (template.get("spec") or {}).get("containers") or []]
        if name != revision or images != [image]:
            raise TrafficError(f"service template is {name!r} with {images}, expected {revision!r} with [{image!r}]")
        min_scale = {
            "revision": ((template.get("metadata") or {}).get("annotations") or {}).get("autoscaling.knative.dev/minScale"),
            "service": ((service.get("metadata") or {}).get("annotations") or {}).get("run.googleapis.com/minScale"),
        }
        if any(v not in (None, "0") for v in min_scale.values()):
            raise TrafficError(f"minimum instances must stay 0 (scale to zero), got {min_scale}")
    if status.get("latestCreatedRevisionName") != revision:
        raise TrafficError(f"latest created revision is {status.get('latestCreatedRevisionName')!r}, "
                           f"expected {revision!r}")
    if status.get("latestReadyRevisionName") != revision:
        raise TrafficError(f"candidate {revision!r} is not ready "
                           f"(latest ready: {status.get('latestReadyRevisionName')!r})")
    tagged = [t for t in status.get("traffic") or [] if t.get("tag") == tag]
    if len(tagged) != 1:
        raise TrafficError(f"expected one traffic entry tagged {tag!r}, got {tagged}")
    entry = tagged[0]
    if entry.get("revisionName") != revision or entry.get("latestRevision"):
        raise TrafficError(f"tag {tag!r} points to {entry.get('revisionName')!r}, expected {revision!r}")
    if (entry.get("percent") or 0) != 0 or any(t.get("revisionName") == revision for t in _serving(status)):
        raise TrafficError(f"candidate {revision!r} must receive 0% production traffic")
    if not str(entry.get("url", "")).startswith("https://"):
        raise TrafficError(f"tag {tag!r} has no https URL: {entry.get('url')!r}")
    return {"candidate_url": entry["url"], "service_url": status["url"]}


def promoted(service: dict[str, Any], revision: str) -> dict[str, str]:
    """Check ``revision`` alone serves 100% of production traffic."""
    result = stable_revision(service)
    if result["stable_revision"] != revision:
        raise TrafficError(f"100% traffic is on {result['stable_revision']!r}, expected {revision!r}")
    return {"serving_revision": revision, "service_url": result["service_url"]}


def tag_absent(service: dict[str, Any], tag: str) -> dict[str, str]:
    """Check no spec or status traffic entry still carries ``tag``."""
    entries = ((service.get("spec") or {}).get("traffic") or []) + \
              ((service.get("status") or {}).get("traffic") or [])
    if any(t.get("tag") == tag for t in entries):
        raise TrafficError(f"tag {tag!r} is still present")
    return {"tag_removed": tag}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["stable", "candidate", "promoted", "tag-absent"])
    parser.add_argument("service_json", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--tag")
    parser.add_argument("--image")
    args = parser.parse_args(argv)
    needs = {"candidate": ("revision", "tag"), "promoted": ("revision",), "tag-absent": ("tag",)}
    missing = [f"--{n}" for n in needs.get(args.command, ()) if not getattr(args, n)]
    if missing:
        parser.error(f"{args.command} requires {', '.join(missing)}")

    try:
        service = json.loads(args.service_json.read_text(encoding="utf-8"))
        if args.command == "stable":
            result = stable_revision(service)
        elif args.command == "candidate":
            result = candidate(service, args.revision, args.tag, args.image)
        elif args.command == "promoted":
            result = promoted(service, args.revision)
        else:
            result = tag_absent(service, args.tag)
    except (TrafficError, OSError, ValueError) as exc:
        print(f"::error::{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    for key, value in result.items():
        print(f"{key}={value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
