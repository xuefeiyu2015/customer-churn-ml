"""Save and load the fitted churn Pipeline (cleaning + preprocessing + model).

Artifacts
---------
``<name>.joblib``  the complete fitted ``sklearn.pipeline.Pipeline``
``<name>.json``    sidecar::

    {
      "metadata": <caller metadata>,
      "environment": {...library versions...},
      "artifact_sha256": "<64 hex chars, SHA-256 of the .joblib bytes>",
      "model_version": "sha256-<first 12 hex chars of artifact_sha256>",
      "created_at": "<UTC ISO-8601 timestamp>",
      "git_commit": "<commit of the training code, or null>"
    }

Integrity
---------
``verify_artifact`` (check only) and ``load_verified_model`` (check, then
load the same bytes; ``load_model(..., verify=True)`` delegates to it)
recompute the SHA-256 of the ``.joblib`` file and reject it if the sidecar
is not a JSON object, has no checksum or ``model_version``, or either does
not match. The expected checksum is never rewritten
to match an unexpected artifact: the only way to get a new checksum is to
save the model again with ``save_model``.

``load_verified_model(path, expected_sha256=...)`` additionally pins the
artifact to a checksum configured outside the artifact: the sidecar's
``artifact_sha256`` and the model bytes must both match it.

Legacy artifacts (saved before checksums existed) have no
``artifact_sha256``. ``load_model(path)`` and ``load_metadata(path)`` still
read them unchanged, but the strict path rejects them with
``MissingChecksumError``; retrain/re-save to give them an identity.

A checksum detects accidental corruption, partial copies and a model/sidecar
mismatch. It is **not** a signature: anyone who can replace the model can
also edit the sidecar, so it does not make untrusted pickles safe.

Security
--------
joblib files are pickles: loading one can execute arbitrary code. Only load
model files that you created yourself or that come from a trusted source.
Never call ``load_model`` on a file received from an untrusted user.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

MODEL_SUFFIX = ".joblib"
CHUNK_SIZE = 1 << 20  # 1 MiB
MODEL_VERSION_PREFIX = "sha256-"
MODEL_VERSION_HEX_CHARS = 12

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_GIT_COMMIT_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")  # SHA-1 or SHA-256 repos


class ArtifactIntegrityError(ValueError):
    """The model artifact does not match the checksum recorded in its sidecar."""


class MissingChecksumError(ArtifactIntegrityError):
    """The sidecar has no usable ``artifact_sha256`` (e.g. a legacy artifact)."""


def metadata_path_for(model_path: str | Path) -> Path:
    """Path of the JSON sidecar that belongs to ``model_path``."""
    return Path(model_path).with_suffix(".json")


def _environment() -> dict[str, str]:
    """Library versions needed to load the pickle safely and reproduce results."""
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }


def compute_sha256(path: str | Path, chunk_size: int = CHUNK_SIZE) -> str:
    """Hex SHA-256 of a file, read in ``chunk_size`` chunks (constant memory)."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_sha256(sha256: object) -> str:
    """Return ``sha256`` if it is a full lowercase hex SHA-256 digest, else raise ``ValueError``."""
    if not isinstance(sha256, str) or not _SHA256_RE.fullmatch(sha256):
        raise ValueError(f"Not a lowercase hex SHA-256 digest: {sha256!r}")
    return sha256


def model_version_from_sha256(sha256: str) -> str:
    """Readable, content-derived identifier, e.g. ``sha256-3f2a9c1b7d4e``.

    Identical artifact bytes always give the same version. The full checksum
    stays in ``artifact_sha256``; the short form is for logs and API responses.
    """
    return MODEL_VERSION_PREFIX + validate_sha256(sha256)[:MODEL_VERSION_HEX_CHARS]


def _utc_now_iso() -> str:
    """Timezone-aware UTC timestamp, e.g. ``2026-12-02T10:15:30+00:00``."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git_commit() -> str | None:
    """Commit hash of the repository containing this package, or None.

    Runs git in the package's own directory (not the caller's cwd), so it
    records the commit of the training code. Only the hash is kept: no
    paths, branch names, remotes or author details. Returns None when git
    is missing, the package is not in a git checkout (e.g. installed as a
    wheel), or anything else goes wrong.
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out if _GIT_COMMIT_RE.fullmatch(out) else None


def _atomic_write(path: Path, write) -> None:
    """Write via a temp file in the same directory, then rename into place.

    Atomic for this single file only; it gives no guarantee across files.
    """
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        write(tmp)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def save_model(
    pipeline: Pipeline,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
    *,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Save a fitted Pipeline with joblib plus a JSON metadata sidecar.

    Parameters
    ----------
    pipeline : fitted ``Pipeline`` (feature cleaning, preprocessing and model).
    path : destination ending in ``.joblib``; parent directories are created.
    metadata : JSON-serializable dict (e.g. hyperparameters, metrics, seed).
    overwrite : if False (default), raise ``FileExistsError`` when the model
        or its sidecar already exists.

    Returns
    -------
    (model_path, metadata_path)

    Notes
    -----
    Each file is written to a temp file and renamed into place, so neither
    file is ever left half-written. The two-file save as a whole is **not**
    atomic: the model is renamed first, then the sidecar. A crash between
    the two renames leaves a model without its sidecar (or, with
    ``overwrite=True``, a new model next to the previous sidecar). A
    retry with ``overwrite=False`` then raises ``FileExistsError``;
    inspect or delete the leftover file, or rerun with ``overwrite=True``.
    ``verify_artifact`` detects both cases (missing sidecar / checksum
    mismatch).

    The sidecar also records ``artifact_sha256``, ``model_version``,
    ``created_at`` (UTC) and ``git_commit`` (None if unavailable).
    """
    model_path = Path(path)
    if model_path.suffix != MODEL_SUFFIX:
        raise ValueError(f"Model path must end with {MODEL_SUFFIX!r}: {model_path}")
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"Expected a sklearn Pipeline, got {type(pipeline).__name__}")
    check_is_fitted(pipeline)

    meta_path = metadata_path_for(model_path)
    if not overwrite:
        existing = [str(p) for p in (model_path, meta_path) if p.exists()]
        if existing:
            raise FileExistsError(
                f"Refusing to overwrite existing artifact(s): {existing}. "
                "Pass overwrite=True to replace them."
            )

    # Serialize metadata first so invalid metadata fails before anything is written.
    json.dumps(metadata or {})
    sidecar: dict[str, Any] = {"metadata": metadata or {}, "environment": _environment()}

    model_path.parent.mkdir(parents=True, exist_ok=True)

    # Hash the temp file just before it is renamed into place, so the recorded
    # checksum describes exactly the bytes that become ``model_path``.
    digest: dict[str, str] = {}

    def _dump_and_hash(tmp: str) -> None:
        joblib.dump(pipeline, tmp)
        digest["sha256"] = compute_sha256(tmp)

    # Per-file atomic only; see Notes above for the gap between these two renames.
    _atomic_write(model_path, _dump_and_hash)
    sidecar.update(
        artifact_sha256=digest["sha256"],
        model_version=model_version_from_sha256(digest["sha256"]),
        created_at=_utc_now_iso(),
        git_commit=_git_commit(),
    )
    text = json.dumps(sidecar, indent=2, sort_keys=True)
    _atomic_write(meta_path, lambda tmp: Path(tmp).write_text(text + "\n", encoding="utf-8"))
    return model_path, meta_path


def load_model(path: str | Path, *, verify: bool = False) -> Pipeline:
    """Load a Pipeline saved by ``save_model``.

    Only load files from trusted sources: joblib/pickle can execute arbitrary
    code during loading.

    verify : if True, delegate to ``load_verified_model`` (strict checksum and
        model_version check before unpickling) and return only the Pipeline.
        Default False keeps legacy artifacts without checksums loadable.
    """
    if verify:
        return load_verified_model(path)[0]
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    return _require_pipeline(joblib.load(model_path), model_path)


def load_verified_model(
    path: str | Path, *, expected_sha256: str | None = None
) -> tuple[Pipeline, dict[str, Any]]:
    """Strictly verify, then load, a model; return ``(pipeline, metadata)``.

    The sidecar is read once and the model file is read once. The checksum
    and ``model_version`` are validated against those bytes **before**
    unpickling, and exactly those bytes are deserialized, so neither file can
    be swapped between the check and the load. The returned metadata is the
    same snapshot that was used for verification.

    expected_sha256 : optional trusted checksum, configured independently of
        the artifact (e.g. in deployment config). When given, the sidecar's
        ``artifact_sha256`` must equal it *and* the model bytes must hash to
        it. This rejects a replaced model that comes with a matching,
        regenerated sidecar, which the sidecar check alone cannot detect.

    Raises
    ------
    ValueError : ``expected_sha256`` is not a lowercase hex SHA-256 digest
        (raised before any file is read).
    FileNotFoundError : the model file or its sidecar is missing.
    MissingChecksumError : no valid ``artifact_sha256`` (e.g. legacy artifact).
    ArtifactIntegrityError : invalid metadata structure, missing/inconsistent
        ``model_version``, checksum mismatch, or sidecar checksum differs from
        ``expected_sha256``.
    TypeError : the verified file does not contain a sklearn Pipeline.
    """
    if expected_sha256 is not None:
        validate_sha256(expected_sha256)
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    sidecar = _read_sidecar_strict(model_path)
    expected = _expected_identity(sidecar, model_path)
    if expected_sha256 is not None and expected != expected_sha256:
        raise ArtifactIntegrityError(
            f"artifact_sha256 in metadata for {model_path} ({expected}) does not match "
            f"the trusted expected checksum ({expected_sha256})."
        )
    # From here ``expected`` equals the trusted checksum (if one was given), so the
    # byte comparison below verifies the model against both.
    data = model_path.read_bytes()
    _compare_checksum(hashlib.sha256(data).hexdigest(), expected, model_path)
    pipeline = _require_pipeline(joblib.load(io.BytesIO(data)), model_path)
    return pipeline, sidecar


def _require_pipeline(obj: Any, model_path: Path) -> Pipeline:
    """Return ``obj`` if it is a sklearn Pipeline, else raise ``TypeError``."""
    if not isinstance(obj, Pipeline):
        raise TypeError(f"{model_path} does not contain a sklearn Pipeline (got {type(obj).__name__})")
    return obj


def load_metadata(path: str | Path) -> dict[str, Any]:
    """Read the JSON sidecar for a model path (``.joblib``) or sidecar path (``.json``)."""
    meta_path = metadata_path_for(path)
    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _read_sidecar_strict(model_path: Path) -> dict[str, Any]:
    """Read the sidecar once; raise ``ArtifactIntegrityError`` unless it is a JSON object."""
    meta_path = metadata_path_for(model_path)
    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")
    try:
        sidecar = json.loads(meta_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactIntegrityError(f"Metadata for {model_path} is not valid JSON: {exc}") from exc
    if not isinstance(sidecar, dict):
        raise ArtifactIntegrityError(
            f"Metadata for {model_path} must be a JSON object, got {type(sidecar).__name__}"
        )
    return sidecar


def _expected_identity(sidecar: dict[str, Any], model_path: Path) -> str:
    """Validate ``artifact_sha256`` and ``model_version``; return the expected checksum.

    Needs no artifact bytes, so it runs before any hashing or unpickling.
    Never modifies the sidecar.
    """
    expected = sidecar.get("artifact_sha256")
    if expected is None:
        raise MissingChecksumError(
            f"No artifact_sha256 in metadata for {model_path} (legacy or incomplete "
            "artifact). Re-save the model with save_model to record a checksum."
        )
    if not isinstance(expected, str) or not _SHA256_RE.fullmatch(expected):
        raise MissingChecksumError(f"Malformed artifact_sha256 in metadata for {model_path}: {expected!r}")
    version = sidecar.get("model_version")
    if not version:
        raise ArtifactIntegrityError(f"Missing model_version in metadata for {model_path}: {version!r}")
    if version != model_version_from_sha256(expected):
        raise ArtifactIntegrityError(
            f"model_version {version!r} in metadata for {model_path} does not match its checksum."
        )
    return expected


def _compare_checksum(actual: str, expected: str, model_path: Path) -> None:
    """Raise ``ArtifactIntegrityError`` if the artifact's checksum differs from the recorded one."""
    if actual != expected:
        raise ArtifactIntegrityError(
            f"Checksum mismatch for {model_path}: expected {expected}, got {actual}. "
            "The model file was modified, corrupted or does not belong to this metadata."
        )


def verify_artifact(path: str | Path) -> dict[str, Any]:
    """Strictly verify a saved model against its sidecar; return the sidecar.

    Raises
    ------
    FileNotFoundError : the model file or its sidecar is missing.
    MissingChecksumError : the sidecar has no valid ``artifact_sha256``.
    ArtifactIntegrityError : invalid metadata structure, missing or
        inconsistent ``model_version``, or checksum mismatch.

    Read-only: it never rewrites the expected checksum. It does not unpickle;
    use ``load_verified_model`` to verify and load the same bytes.
    """
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    sidecar = _read_sidecar_strict(model_path)
    expected = _expected_identity(sidecar, model_path)  # fail fast before hashing
    _compare_checksum(compute_sha256(model_path), expected, model_path)
    return sidecar
