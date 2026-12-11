"""Download a model artifact and its sidecar from Google Cloud Storage.

Only retrieval lives here. Verification and loading stay in
``persistence.load_verified_model``; nothing downloaded is trusted or
unpickled by this module.

    with download_model_artifacts(parse_gcs_uri("gs://bucket/models/m.joblib")) as path:
        model, metadata = load_verified_model(path, expected_sha256=...)

Both objects are downloaded into a fresh ``TemporaryDirectory`` as
``model.joblib`` and ``model.json`` (the pair ``metadata_path_for`` expects).
The directory is removed when the ``with`` block exits, on success or error.
There is no persistent cache.

Authentication uses Application Default Credentials (``storage.Client()``):
the attached service account on Cloud Run, or ``gcloud auth
application-default login`` locally. No credentials are read or logged here.

Retry policy (per object, applied by the SDK; there is no retry loop here)
-------------------------------------------------------------------------
``DOWNLOAD_RETRY`` is the SDK's ``DEFAULT_RETRY`` predicate (429, 408, 5xx,
connection resets, request timeouts) with a 30 s retry budget and
full-jitter exponential backoff (random sleep in [0, d], d = 1, 2, 4, 8, 8 ...
seconds). 403, 404 and other permanent errors are raised at once.
``DOWNLOAD_TIMEOUT`` = (connect, read) seconds for each HTTP attempt; the read
timeout is the longest wait for the next bytes, not a limit on the whole
download.

What is guaranteed: no new attempt starts if its backoff sleep would end after
the 30 s budget (api_core then raises ``RetryError``). What is not: an attempt
already in flight is not interrupted at 30 s, so the worst case per object is
about 30 s plus one attempt. Credential lookup in ``storage.Client()`` happens
before downloading and is outside this budget.
"""

from __future__ import annotations

import logging
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from google.cloud import storage
from google.cloud.storage.retry import DEFAULT_RETRY

from customer_churn_ml.persistence import MODEL_SUFFIX, metadata_path_for

logger = logging.getLogger(__name__)

GCS_SCHEME = "gs://"
METADATA_SUFFIX = ".json"
LOCAL_MODEL_NAME = "model" + MODEL_SUFFIX

DOWNLOAD_RETRY_BUDGET_S = 30.0
DOWNLOAD_RETRY = DEFAULT_RETRY.with_timeout(DOWNLOAD_RETRY_BUDGET_S).with_delay(
    initial=1.0, maximum=8.0, multiplier=2.0
)
DOWNLOAD_TIMEOUT = (5.0, 15.0)  # (connect, read) seconds per HTTP attempt

# Bucket naming rules (lowercase letters, digits, '-', '_', '.'; 3-222 chars).
_BUCKET_RE = re.compile(r"[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]")


@dataclass(frozen=True)
class GcsUri:
    """A validated ``gs://bucket/object.joblib`` location."""

    bucket: str
    model_object: str

    @property
    def metadata_object(self) -> str:
        """Sidecar object name: same name with ``.json`` instead of ``.joblib``.

        String slicing, not ``PurePosixPath``, so object names with ``//`` are kept exactly.
        """
        return self.model_object[: -len(MODEL_SUFFIX)] + METADATA_SUFFIX

    def __str__(self) -> str:
        return f"{GCS_SCHEME}{self.bucket}/{self.model_object}"


def parse_gcs_uri(uri: str) -> GcsUri:
    """Validate ``gs://bucket/path/model.joblib``; raise ``ValueError`` otherwise. No network access."""
    if not isinstance(uri, str) or not uri.startswith(GCS_SCHEME):
        raise ValueError(f"Model URI must start with {GCS_SCHEME!r}: {uri!r}")
    if uri != uri.strip():
        raise ValueError(f"Model URI must not have surrounding whitespace: {uri!r}")
    bucket, sep, obj = uri[len(GCS_SCHEME):].partition("/")
    if not sep or not _BUCKET_RE.fullmatch(bucket):
        raise ValueError(f"Invalid bucket in model URI: {uri!r}")
    name = obj.rsplit("/", 1)[-1]
    if not name.endswith(MODEL_SUFFIX) or name == MODEL_SUFFIX:
        raise ValueError(f"Model URI must name a {MODEL_SUFFIX} object: {uri!r}")
    return GcsUri(bucket=bucket, model_object=obj)


@contextmanager
def download_model_artifacts(
    uri: GcsUri, client: storage.Client | None = None
) -> Iterator[Path]:
    """Download model and sidecar to a temporary directory; yield the local model path.

    ``client`` defaults to ``storage.Client()`` (Application Default
    Credentials); tests pass a fake. Any download error propagates and the
    temporary directory is removed. The yielded files are unverified: load
    them only through ``load_verified_model``.
    """
    with tempfile.TemporaryDirectory(prefix="churn-model-") as tmp:
        model_path = Path(tmp) / LOCAL_MODEL_NAME
        client = client if client is not None else storage.Client()
        bucket = client.bucket(uri.bucket)
        for obj, dest in ((uri.model_object, model_path),
                          (uri.metadata_object, metadata_path_for(model_path))):
            bucket.blob(obj).download_to_filename(
                str(dest), timeout=DOWNLOAD_TIMEOUT, retry=DOWNLOAD_RETRY
            )
        logger.info("model artifacts downloaded uri=%s bytes=%d", uri, model_path.stat().st_size)
        yield model_path
