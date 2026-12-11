"""Traffic-state checks used by the CD workflow (``scripts/cloud_run_traffic.py``)."""

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "cloud_run_traffic.py"
_spec = importlib.util.spec_from_file_location("cloud_run_traffic", SCRIPT)
traffic = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = traffic  # dataclasses need the module registered
_spec.loader.exec_module(traffic)

URL = "https://churn-api-qyj6qw3gnq-ue.a.run.app"
STABLE = "churn-api-restored"
CAND = "churn-api-ci-123-1"
TAG = "cand-123-1"
TAG_URL = f"https://{TAG}---churn-api-qyj6qw3gnq-ue.a.run.app"
IMAGE = "us-east1-docker.pkg.dev/churn-ml-demo-516822/churn-service/churn-api@sha256:" + "ab" * 32

# Shape of `gcloud run services describe --format=json` (trimmed), as observed on the live service.
BASE = {
    "metadata": {"generation": 6},
    "spec": {"traffic": [{"percent": 100, "revisionName": STABLE}]},
    "status": {
        "observedGeneration": 6,
        "url": URL,
        "conditions": [{"type": "Ready", "status": "True"}],
        "latestCreatedRevisionName": STABLE,
        "latestReadyRevisionName": STABLE,
        "traffic": [{"percent": 100, "revisionName": STABLE}],
    },
}


def with_candidate(**overrides):
    svc = copy.deepcopy(BASE)
    svc["metadata"]["generation"] = svc["status"]["observedGeneration"] = 7
    svc["status"].update(latestCreatedRevisionName=CAND, latestReadyRevisionName=CAND)
    svc["spec"]["template"] = {"metadata": {"name": CAND}, "spec": {"containers": [{"image": IMAGE}]}}
    entry = {"revisionName": CAND, "tag": TAG, "url": TAG_URL, "latestRevision": False}
    svc["spec"]["traffic"].append(dict(entry))
    svc["status"]["traffic"].append(entry)
    for key, value in overrides.items():
        svc["status"][key] = value
    return svc


# ---------------------------------------------------------------- stable


def test_stable_revision_and_service_url():
    assert traffic.stable_revision(BASE) == {"stable_revision": STABLE, "service_url": URL}


def test_stable_allows_zero_percent_tag_entries():
    assert traffic.stable_revision(with_candidate())["stable_revision"] == STABLE


@pytest.mark.parametrize("mutate", [
    lambda s: s["status"].update(traffic=[{"percent": 90, "revisionName": STABLE},
                                          {"percent": 10, "revisionName": "other"}]),
    lambda s: s["status"].update(traffic=[{"percent": 100, "latestRevision": True, "revisionName": STABLE}]),
    lambda s: s["status"].update(traffic=[{"percent": 100}]),
    lambda s: s["status"].update(traffic=[]),
    lambda s: s["status"].update(conditions=[{"type": "Ready", "status": "False"}]),
    lambda s: s["status"].update(observedGeneration=5),
    lambda s: s["status"].update(url="http://insecure"),
], ids=["split", "latest", "unnamed", "no-traffic", "not-ready", "stale-status", "no-https"])
def test_unexpected_production_state_rejected(mutate):
    svc = copy.deepcopy(BASE)
    mutate(svc)
    with pytest.raises(traffic.TrafficError):
        traffic.stable_revision(svc)


# ---------------------------------------------------------------- candidate


def test_candidate_returns_tag_url():
    assert traffic.candidate(with_candidate(), CAND, TAG) == {"candidate_url": TAG_URL, "service_url": URL}


@pytest.mark.parametrize("svc", [
    with_candidate(latestReadyRevisionName=STABLE),  # candidate failed to start
    with_candidate(latestCreatedRevisionName="churn-api-other"),  # someone else deployed
    with_candidate(traffic=[{"percent": 100, "revisionName": STABLE},
                            {"revisionName": STABLE, "tag": TAG, "url": TAG_URL}]),  # tag on wrong revision
    with_candidate(traffic=[{"percent": 100, "revisionName": STABLE},
                            {"revisionName": CAND, "tag": TAG, "url": TAG_URL, "latestRevision": True}]),
    with_candidate(traffic=[{"percent": 90, "revisionName": STABLE},
                            {"percent": 10, "revisionName": CAND, "tag": TAG, "url": TAG_URL}]),  # gets traffic
    with_candidate(traffic=[{"percent": 100, "revisionName": STABLE}]),  # tag missing
    with_candidate(traffic=[{"percent": 100, "revisionName": STABLE},
                            {"revisionName": CAND, "tag": TAG}]),  # no URL
], ids=["not-ready", "other-revision", "tag-wrong-revision", "tag-latest", "has-traffic", "no-tag", "no-url"])
def test_candidate_rejected(svc):
    with pytest.raises(traffic.TrafficError):
        traffic.candidate(svc, CAND, TAG)


@pytest.mark.parametrize("annotate", [
    lambda s: s["spec"]["template"]["metadata"].setdefault("annotations", {}).update(
        {"autoscaling.knative.dev/minScale": "1"}),
    lambda s: s["metadata"].setdefault("annotations", {}).update({"run.googleapis.com/minScale": "2"}),
])
def test_candidate_rejects_nonzero_min_instances(annotate):
    svc = with_candidate()
    annotate(svc)
    with pytest.raises(traffic.TrafficError, match="minimum instances"):
        traffic.candidate(svc, CAND, TAG, IMAGE)


def test_candidate_accepts_explicit_zero_min_instances():
    svc = with_candidate()
    svc["spec"]["template"]["metadata"]["annotations"] = {"autoscaling.knative.dev/minScale": "0"}
    assert traffic.candidate(svc, CAND, TAG, IMAGE)["candidate_url"] == TAG_URL


def test_candidate_image_must_match_template():
    assert traffic.candidate(with_candidate(), CAND, TAG, IMAGE)["candidate_url"] == TAG_URL
    other = with_candidate()
    other["spec"]["template"]["spec"]["containers"][0]["image"] = IMAGE[:-2] + "cd"
    with pytest.raises(traffic.TrafficError, match="template"):
        traffic.candidate(other, CAND, TAG, IMAGE)
    renamed = with_candidate()
    renamed["spec"]["template"]["metadata"]["name"] = "churn-api-other"
    with pytest.raises(traffic.TrafficError, match="template"):
        traffic.candidate(renamed, CAND, TAG, IMAGE)


# ---------------------------------------------------------------- promoted / tag removal


def test_promoted():
    svc = with_candidate(traffic=[{"percent": 100, "revisionName": CAND},
                                  {"revisionName": CAND, "tag": TAG, "url": TAG_URL}])
    assert traffic.promoted(svc, CAND)["serving_revision"] == CAND
    with pytest.raises(traffic.TrafficError):
        traffic.promoted(BASE, CAND)  # still on the old revision


def test_tag_absent_checks_spec_and_status():
    assert traffic.tag_absent(BASE, TAG) == {"tag_removed": TAG}
    with pytest.raises(traffic.TrafficError):
        traffic.tag_absent(with_candidate(), TAG)
    spec_only = copy.deepcopy(BASE)
    spec_only["spec"]["traffic"].append({"revisionName": CAND, "tag": TAG})
    with pytest.raises(traffic.TrafficError):
        traffic.tag_absent(spec_only, TAG)


# ---------------------------------------------------------------- CLI


def test_cli_prints_github_outputs(tmp_path, capsys):
    path = tmp_path / "svc.json"
    path.write_text(json.dumps(with_candidate()))
    assert traffic.main(["candidate", str(path), "--revision", CAND, "--tag", TAG, "--image", IMAGE]) == 0
    assert capsys.readouterr().out.splitlines() == [f"candidate_url={TAG_URL}", f"service_url={URL}"]


def test_cli_fails_with_error_annotation(tmp_path, capsys):
    path = tmp_path / "svc.json"
    path.write_text(json.dumps(with_candidate(latestReadyRevisionName=STABLE)))
    assert traffic.main(["candidate", str(path), "--revision", CAND, "--tag", TAG]) == 1
    assert capsys.readouterr().err.startswith("::error::TrafficError")


def test_cli_requires_arguments(tmp_path):
    with pytest.raises(SystemExit):
        traffic.main(["candidate", str(tmp_path / "svc.json"), "--tag", TAG])


def test_cli_rejects_invalid_json(tmp_path):
    path = tmp_path / "svc.json"
    path.write_text("not json")
    assert traffic.main(["stable", str(path)]) == 1
