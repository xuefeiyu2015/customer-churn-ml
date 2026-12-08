import hashlib
import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from customer_churn_ml import persistence
from customer_churn_ml.persistence import (
    ArtifactIntegrityError,
    MissingChecksumError,
    compute_sha256,
    load_metadata,
    load_model,
    load_verified_model,
    metadata_path_for,
    model_version_from_sha256,
    save_model,
    verify_artifact,
)
from customer_churn_ml.preprocessing import build_preprocessor, clean_features

SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"]


def make_raw(n: int = 60, seed: int = 0) -> pd.DataFrame:
    """Synthetic raw CSV-style rows (original column names and casing)."""
    rng = np.random.default_rng(seed)
    pick = lambda values: rng.choice(values, size=n)  # noqa: E731
    tenure = rng.integers(1, 72, size=n)
    monthly = rng.uniform(20, 110, size=n).round(2)
    return pd.DataFrame({
        "customerID": [f"{i:04d}-TEST" for i in range(n)],
        "gender": pick(["Female", "Male"]),
        "SeniorCitizen": pick([0, 1]),
        "Partner": pick(["Yes", "No"]),
        "Dependents": pick(["Yes", "No"]),
        "tenure": tenure,
        "PhoneService": pick(["Yes", "No"]),
        "MultipleLines": pick(["Yes", "No", "No phone service"]),
        "InternetService": pick(["DSL", "Fiber optic", "No"]),
        **{s: pick(["Yes", "No", "No internet service"]) for s in SERVICES},
        "Contract": pick(["Month-to-month", "One year", "Two year"]),
        "PaperlessBilling": pick(["Yes", "No"]),
        "PaymentMethod": pick(["Electronic check", "Mailed check",
                               "Bank transfer (automatic)", "Credit card (automatic)"]),
        "MonthlyCharges": monthly,
        "TotalCharges": (tenure * monthly).round(2).astype(str),
    })


def make_pipeline() -> Pipeline:
    return Pipeline([
        ("clean", FunctionTransformer(clean_features)),
        ("prep", build_preprocessor()),
        ("model", LogisticRegression(max_iter=1000)),
    ])


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return make_raw()


@pytest.fixture(scope="module")
def fitted(raw) -> Pipeline:
    y = np.random.default_rng(1).integers(0, 2, size=len(raw))
    return make_pipeline().fit(raw, y)


def test_save_load_roundtrip_identical_predictions(tmp_path, raw, fitted):
    path, _ = save_model(fitted, tmp_path / "model.joblib", {"seed": 42})
    loaded = load_model(path)

    assert [name for name, _ in loaded.steps] == ["clean", "prep", "model"]
    # loaded pipeline accepts raw CSV-style rows directly
    np.testing.assert_array_equal(loaded.predict_proba(raw), fitted.predict_proba(raw))


def test_metadata_saved(tmp_path, fitted):
    metadata = {"model": "RandomForestClassifier", "random_state": 42,
                "metrics": {"average_precision": 0.6588, "k": 100}}
    model_path, meta_path = save_model(fitted, tmp_path / "model.joblib", metadata)

    assert meta_path == tmp_path / "model.json"
    saved = load_metadata(model_path)
    assert saved["metadata"] == metadata
    assert saved["environment"]["scikit-learn"] == sklearn.__version__


def test_missing_model_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model file not found"):
        load_model(tmp_path / "does_not_exist.joblib")


def test_parent_directories_created(tmp_path, fitted):
    path, meta = save_model(fitted, tmp_path / "models" / "v1" / "model.joblib")
    assert path.is_file() and meta.is_file()


def test_overwrite_prevented_unless_allowed(tmp_path, raw, fitted):
    path, _ = save_model(fitted, tmp_path / "model.joblib", {"version": 1})
    original_bytes = path.read_bytes()

    with pytest.raises(FileExistsError, match="overwrite=True"):
        save_model(fitted, path, {"version": 2})
    assert path.read_bytes() == original_bytes
    assert load_metadata(path)["metadata"] == {"version": 1}

    save_model(fitted, path, {"version": 2}, overwrite=True)
    assert load_metadata(path)["metadata"] == {"version": 2}


def test_rejects_unfitted_pipeline_and_bad_metadata_without_writing(tmp_path, fitted):
    with pytest.raises(NotFittedError):
        save_model(make_pipeline(), tmp_path / "unfitted.joblib")
    with pytest.raises(TypeError):
        save_model(fitted, tmp_path / "bad.joblib", {"array": np.array([1, 2])})
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------- artifact identity / integrity


def _rewrite_sidecar(model_path, mutate) -> None:
    meta_path = metadata_path_for(model_path)
    sidecar = json.loads(meta_path.read_text(encoding="utf-8"))
    mutate(sidecar)
    meta_path.write_text(json.dumps(sidecar), encoding="utf-8")


@pytest.mark.parametrize("chunk_size", [1, 7, 1 << 20])
def test_compute_sha256_matches_hashlib(tmp_path, chunk_size):
    data = np.random.default_rng(0).bytes(10_000) + b"tail"
    path = tmp_path / "blob.bin"
    path.write_bytes(data)
    assert compute_sha256(path, chunk_size=chunk_size) == hashlib.sha256(data).hexdigest()


def test_compute_sha256_empty_file_and_bad_chunk(tmp_path):
    path = tmp_path / "empty.bin"
    path.write_bytes(b"")
    assert compute_sha256(path) == hashlib.sha256(b"").hexdigest()
    with pytest.raises(ValueError, match="chunk_size"):
        compute_sha256(path, chunk_size=0)


def test_sidecar_identity_matches_saved_artifact(tmp_path, fitted):
    before = datetime.now(timezone.utc).replace(microsecond=0)
    path, _ = save_model(fitted, tmp_path / "model.joblib", {"seed": 42})
    sidecar = load_metadata(path)

    assert sidecar["artifact_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert sidecar["model_version"] == model_version_from_sha256(sidecar["artifact_sha256"])
    assert sidecar["model_version"] == "sha256-" + sidecar["artifact_sha256"][:12]

    created = datetime.fromisoformat(sidecar["created_at"])
    assert created.utcoffset() == timedelta(0)
    assert before <= created <= datetime.now(timezone.utc)

    commit = sidecar["git_commit"]
    assert commit is None or (len(commit) in (40, 64) and set(commit) <= set("0123456789abcdef"))
    assert str(tmp_path) not in json.dumps(sidecar)  # no local paths recorded


def test_git_unavailable_does_not_fail(tmp_path, fitted, monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(persistence.subprocess, "run", no_git)
    path, _ = save_model(fitted, tmp_path / "model.joblib")
    assert load_metadata(path)["git_commit"] is None
    verify_artifact(path)


def test_verify_unchanged_artifact(tmp_path, raw, fitted):
    path, _ = save_model(fitted, tmp_path / "model.joblib", {"seed": 42})

    sidecar = verify_artifact(path)
    assert sidecar["metadata"] == {"seed": 42}
    loaded = load_model(path, verify=True)
    np.testing.assert_array_equal(loaded.predict_proba(raw), fitted.predict_proba(raw))


def test_modified_artifact_detected_and_metadata_not_rewritten(tmp_path, fitted):
    path, meta_path = save_model(fitted, tmp_path / "model.joblib")
    sidecar_before = meta_path.read_bytes()
    with open(path, "ab") as f:
        f.write(b"\x00")

    with pytest.raises(ArtifactIntegrityError, match="Checksum mismatch"):
        verify_artifact(path)
    with pytest.raises(ArtifactIntegrityError, match="Checksum mismatch"):
        load_model(path, verify=True)
    assert meta_path.read_bytes() == sidecar_before  # expected checksum never rewritten


def test_artifact_swapped_for_other_model_detected(tmp_path, raw, fitted):
    other = make_pipeline().fit(raw, np.random.default_rng(2).integers(0, 2, size=len(raw)))
    a, _ = save_model(fitted, tmp_path / "a.joblib")
    b, _ = save_model(other, tmp_path / "b.joblib")
    shutil.copyfile(b, a)  # valid model, wrong sidecar

    with pytest.raises(ArtifactIntegrityError, match="Checksum mismatch"):
        verify_artifact(a)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.pop("artifact_sha256"),
        lambda s: s.update(artifact_sha256=None),
        lambda s: s.update(artifact_sha256=""),
        lambda s: s.update(artifact_sha256="ABC123"),
    ],
    ids=["absent", "null", "empty", "malformed"],
)
def test_missing_checksum_rejected(tmp_path, fitted, mutate):
    path, _ = save_model(fitted, tmp_path / "model.joblib")
    _rewrite_sidecar(path, mutate)

    with pytest.raises(MissingChecksumError):
        verify_artifact(path)
    with pytest.raises(MissingChecksumError):
        load_model(path, verify=True)


def test_legacy_artifact_loads_without_verify_but_fails_strict(tmp_path, raw, fitted):
    path, _ = save_model(fitted, tmp_path / "model.joblib")
    legacy_keys = ("artifact_sha256", "model_version", "created_at", "git_commit")
    _rewrite_sidecar(path, lambda s: [s.pop(k) for k in legacy_keys])

    np.testing.assert_array_equal(load_model(path).predict_proba(raw), fitted.predict_proba(raw))
    with pytest.raises(MissingChecksumError, match="legacy"):
        verify_artifact(path)


def test_missing_sidecar_rejected(tmp_path, fitted):
    path, meta_path = save_model(fitted, tmp_path / "model.joblib")
    meta_path.unlink()
    with pytest.raises(FileNotFoundError, match="Metadata file not found"):
        verify_artifact(path)


def test_tampered_model_version_detected(tmp_path, fitted):
    path, _ = save_model(fitted, tmp_path / "model.joblib")
    _rewrite_sidecar(path, lambda s: s.update(model_version="sha256-000000000000"))
    with pytest.raises(ArtifactIntegrityError, match="model_version"):
        verify_artifact(path)


def test_model_version_consistent_for_identical_content(tmp_path, raw, fitted):
    a, _ = save_model(fitted, tmp_path / "a.joblib")
    b, _ = save_model(fitted, tmp_path / "b.joblib")
    copy = tmp_path / "copy.joblib"
    shutil.copyfile(a, copy)

    assert a.read_bytes() == b.read_bytes()
    assert load_metadata(a)["artifact_sha256"] == load_metadata(b)["artifact_sha256"]
    assert load_metadata(a)["model_version"] == load_metadata(b)["model_version"]
    assert compute_sha256(copy) == load_metadata(a)["artifact_sha256"]

    other = make_pipeline().fit(raw, np.random.default_rng(2).integers(0, 2, size=len(raw)))
    c, _ = save_model(other, tmp_path / "c.joblib")
    assert load_metadata(c)["model_version"] != load_metadata(a)["model_version"]


def test_model_version_rejects_invalid_digest():
    with pytest.raises(ValueError):
        model_version_from_sha256("not-a-digest")


def test_overwrite_refreshes_identity(tmp_path, raw, fitted):
    path, _ = save_model(fitted, tmp_path / "model.joblib")
    first = load_metadata(path)["artifact_sha256"]
    other = make_pipeline().fit(raw, np.random.default_rng(2).integers(0, 2, size=len(raw)))

    with pytest.raises(FileExistsError):
        save_model(other, path)
    assert verify_artifact(path)["artifact_sha256"] == first

    save_model(other, path, overwrite=True)
    assert verify_artifact(path)["artifact_sha256"] != first
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


# ---------------------------------------------------------------- strict loading regressions


@pytest.fixture()
def no_unpickle(monkeypatch):
    """Fail the test if joblib.load is reached (verification must fail first)."""
    def forbidden(*args, **kwargs):
        raise AssertionError("joblib.load called despite failed verification")

    monkeypatch.setattr(persistence.joblib, "load", forbidden)


@pytest.mark.parametrize(
    "mutate",
    [lambda s: s.pop("model_version"), lambda s: s.update(model_version=None),
     lambda s: s.update(model_version="")],
    ids=["absent", "null", "empty"],
)
def test_missing_model_version_rejected(tmp_path, fitted, mutate, no_unpickle):
    path, _ = save_model(fitted, tmp_path / "model.joblib")
    _rewrite_sidecar(path, mutate)

    for strict in (verify_artifact, load_verified_model, lambda p: load_model(p, verify=True)):
        with pytest.raises(ArtifactIntegrityError, match="Missing model_version"):
            strict(path)


@pytest.mark.parametrize(
    "content", ["[1, 2, 3]", '"text"', "null", "42", "{not json", b"\xff\xfe"],
    ids=["list", "string", "null", "number", "bad-json", "bad-utf8"],
)
def test_invalid_metadata_structure_rejected(tmp_path, fitted, content, no_unpickle):
    path, meta_path = save_model(fitted, tmp_path / "model.joblib")
    if isinstance(content, bytes):
        meta_path.write_bytes(content)
    else:
        meta_path.write_text(content, encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError, match="Metadata for"):
        verify_artifact(path)
    with pytest.raises(ArtifactIntegrityError, match="Metadata for"):
        load_verified_model(path)


def test_load_verified_model_returns_verification_snapshot(tmp_path, raw, fitted, monkeypatch):
    path, meta_path = save_model(fitted, tmp_path / "model.joblib", {"seed": 42})
    parsed = []
    real_loads = persistence.json.loads

    def recording_loads(*args, **kwargs):
        parsed.append(real_loads(*args, **kwargs))
        return parsed[-1]

    monkeypatch.setattr(persistence.json, "loads", recording_loads)
    pipeline, sidecar = load_verified_model(path)

    assert len(parsed) == 1 and sidecar is parsed[0]  # read once, same object returned
    assert sidecar == json.loads(meta_path.read_text(encoding="utf-8"))
    assert sidecar["metadata"] == {"seed": 42}
    np.testing.assert_array_equal(pipeline.predict_proba(raw), fitted.predict_proba(raw))


def test_load_verified_model_reads_model_bytes_once(tmp_path, fitted, monkeypatch):
    path, _ = save_model(fitted, tmp_path / "model.joblib")
    calls = []
    real_read_bytes = Path.read_bytes

    def counting_read_bytes(self):
        calls.append(self)
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", counting_read_bytes)
    load_verified_model(path)
    assert calls == [path]


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda path: path.open("ab").write(b"\x00"),
        lambda path: _rewrite_sidecar(path, lambda s: s.pop("artifact_sha256")),
        lambda path: _rewrite_sidecar(path, lambda s: s.update(model_version="sha256-000000000000")),
        lambda path: metadata_path_for(path).write_text("[]", encoding="utf-8"),
    ],
    ids=["checksum-mismatch", "missing-checksum", "bad-version", "non-object"],
)
def test_joblib_load_never_called_when_verification_fails(tmp_path, fitted, corrupt, no_unpickle):
    path, _ = save_model(fitted, tmp_path / "model.joblib")
    corrupt(path)
    for strict in (load_verified_model, lambda p: load_model(p, verify=True)):
        with pytest.raises(ArtifactIntegrityError):
            strict(path)


def test_load_verified_model_rejects_non_pipeline(tmp_path):
    path = tmp_path / "not_pipeline.joblib"
    persistence.joblib.dump({"not": "a pipeline"}, path)
    digest = compute_sha256(path)
    metadata_path_for(path).write_text(json.dumps(
        {"artifact_sha256": digest, "model_version": model_version_from_sha256(digest)}
    ), encoding="utf-8")

    with pytest.raises(TypeError, match="does not contain a sklearn Pipeline"):
        load_verified_model(path)


def test_load_model_verify_flag_delegates(tmp_path, raw, fitted, monkeypatch):
    path, _ = save_model(fitted, tmp_path / "model.joblib")
    calls = []
    real = persistence.load_verified_model
    monkeypatch.setattr(persistence, "load_verified_model", lambda p: calls.append(p) or real(p))

    loaded = load_model(path, verify=True)
    assert calls == [path]
    np.testing.assert_array_equal(loaded.predict_proba(raw), fitted.predict_proba(raw))

    load_model(path)  # verify=False does not go through the strict path
    assert calls == [path]


def test_legacy_artifact_rejected_by_load_verified_model(tmp_path, fitted, no_unpickle):
    path, _ = save_model(fitted, tmp_path / "model.joblib")
    _rewrite_sidecar(path, lambda s: [s.pop(k) for k in
                                      ("artifact_sha256", "model_version", "created_at", "git_commit")])
    with pytest.raises(MissingChecksumError, match="legacy"):
        load_verified_model(path)


# ---------------------------------------------------------------- trusted expected checksum


def test_trusted_checksum_match_loads_same_snapshot(tmp_path, raw, fitted):
    path, _ = save_model(fitted, tmp_path / "model.joblib")
    trusted = load_metadata(path)["artifact_sha256"]

    pipeline, sidecar = load_verified_model(path, expected_sha256=trusted)

    assert sidecar == load_metadata(path)
    np.testing.assert_array_equal(pipeline.predict_proba(raw), fitted.predict_proba(raw))


@pytest.mark.parametrize("bad", ["", "ABC", "A" * 64, "g" * 64, "a" * 63, " " + "a" * 64, 123],
                         ids=["empty", "short", "uppercase", "non-hex", "63-chars", "whitespace", "int"])
def test_malformed_trusted_checksum_rejected_before_reading_files(tmp_path, bad):
    with pytest.raises(ValueError, match="SHA-256"):
        load_verified_model(tmp_path / "does-not-exist.joblib", expected_sha256=bad)


def test_replacement_model_with_matching_sidecar_rejected_by_trusted_checksum(
    tmp_path, raw, fitted, no_unpickle
):
    """A different, validly saved model passes the sidecar check but not the trusted one."""
    original, _ = save_model(fitted, tmp_path / "original.joblib")
    trusted = load_metadata(original)["artifact_sha256"]
    other = make_pipeline().fit(raw, np.random.default_rng(2).integers(0, 2, size=len(raw)))
    replacement, _ = save_model(other, tmp_path / "replacement.joblib")
    verify_artifact(replacement)  # self-consistent: model bytes match its own sidecar
    sidecar_before = metadata_path_for(replacement).read_bytes()

    with pytest.raises(ArtifactIntegrityError, match="trusted expected checksum"):
        load_verified_model(replacement, expected_sha256=trusted)
    assert metadata_path_for(replacement).read_bytes() == sidecar_before  # never rewritten


def test_sidecar_edited_to_trusted_checksum_but_bytes_differ_rejected(tmp_path, fitted, no_unpickle):
    """Sidecar claims the trusted checksum, model bytes do not have it."""
    path, _ = save_model(fitted, tmp_path / "model.joblib")
    trusted = load_metadata(path)["artifact_sha256"]
    with open(path, "ab") as f:
        f.write(b"\x00")

    with pytest.raises(ArtifactIntegrityError, match="Checksum mismatch"):
        load_verified_model(path, expected_sha256=trusted)


def test_trusted_checksum_keeps_model_version_check(tmp_path, fitted, no_unpickle):
    path, _ = save_model(fitted, tmp_path / "model.joblib")
    trusted = load_metadata(path)["artifact_sha256"]
    _rewrite_sidecar(path, lambda s: s.update(model_version="sha256-000000000000"))

    with pytest.raises(ArtifactIntegrityError, match="model_version"):
        load_verified_model(path, expected_sha256=trusted)
