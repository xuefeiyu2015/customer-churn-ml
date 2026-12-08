"""FastAPI app for churn risk scoring.

Run locally (from the repository root)::

    uv run uvicorn customer_churn_ml.api.main:app

The model is loaded once at startup via ``load_verified_model``. If the
artifact is missing, corrupted or fails strict verification, startup fails;
there is no fallback to unverified loading, and none between sources.

Configuration (read at startup; see ``resolve_model_config``):

- ``CHURN_MODEL_SOURCE``: ``local`` (default) or ``gcs``.
- local: ``CHURN_MODEL_PATH`` (default ``models/churn_random_forest.joblib``,
  relative to the working directory). ``CHURN_EXPECTED_SHA256`` is optional
  and enforced if set.
- gcs: ``CHURN_MODEL_URI`` (``gs://bucket/path/model.joblib``) and
  ``CHURN_EXPECTED_SHA256`` are both required; ``CHURN_MODEL_PATH`` is ignored.

``create_app(model_path=...)`` always uses that local file and reads none of
these variables.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from customer_churn_ml.api.schemas import ChurnPredictionRequest, ChurnPredictionResponse
from customer_churn_ml.api.service import ChurnInferenceService, PredictionError
from customer_churn_ml.artifact_store import GcsUri, download_model_artifacts, parse_gcs_uri
from customer_churn_ml.persistence import validate_sha256

MODEL_SOURCE_ENV = "CHURN_MODEL_SOURCE"
MODEL_PATH_ENV = "CHURN_MODEL_PATH"
MODEL_URI_ENV = "CHURN_MODEL_URI"
EXPECTED_SHA256_ENV = "CHURN_EXPECTED_SHA256"
DEFAULT_MODEL_PATH = Path("models/churn_random_forest.joblib")
MODEL_SOURCES = ("local", "gcs")

logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    """Send this package's INFO logs to stderr unless logging is already configured."""
    package_logger = logging.getLogger("customer_churn_ml")
    package_logger.setLevel(logging.INFO)
    if not package_logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        package_logger.addHandler(handler)


def resolve_model_path(model_path: str | Path | None = None) -> Path:
    """Explicit argument, else ``$CHURN_MODEL_PATH``, else the local default."""
    if model_path is not None:
        return Path(model_path)
    return Path(os.environ.get(MODEL_PATH_ENV, DEFAULT_MODEL_PATH))


class ModelConfigError(ValueError):
    """The model source configuration is missing or invalid."""


@dataclass(frozen=True)
class ModelConfig:
    """Where to load the model from. Exactly one of ``local_path`` / ``gcs_uri`` is set."""

    source: str
    local_path: Path | None = None
    gcs_uri: GcsUri | None = None
    expected_sha256: str | None = None


def _expected_sha256_from(environ: Mapping[str, str], *, required: bool) -> str | None:
    value = environ.get(EXPECTED_SHA256_ENV)
    if value is None:
        if required:
            raise ModelConfigError(f"{EXPECTED_SHA256_ENV} is required when {MODEL_SOURCE_ENV}=gcs")
        return None
    try:
        return validate_sha256(value)
    except ValueError as exc:
        raise ModelConfigError(f"{EXPECTED_SHA256_ENV}: {exc}") from exc


def resolve_model_config(
    model_path: str | Path | None = None, environ: Mapping[str, str] | None = None
) -> ModelConfig:
    """Validate the model source configuration. Pure: no file or network access.

    Precedence: an explicit ``model_path`` argument means local mode with that
    file (environment ignored). Otherwise ``CHURN_MODEL_SOURCE`` selects the
    source (default ``local``). local reads ``CHURN_MODEL_PATH`` like
    ``resolve_model_path``; gcs needs ``CHURN_MODEL_URI`` and
    ``CHURN_EXPECTED_SHA256`` and ignores ``CHURN_MODEL_PATH``.
    Raises ``ModelConfigError`` on invalid configuration.
    """
    if model_path is not None:
        return ModelConfig("local", local_path=Path(model_path))
    env = os.environ if environ is None else environ
    source = env.get(MODEL_SOURCE_ENV, "local")
    if source not in MODEL_SOURCES:
        raise ModelConfigError(f"{MODEL_SOURCE_ENV} must be one of {MODEL_SOURCES}, got {source!r}")
    if source == "local":
        return ModelConfig(
            "local",
            local_path=Path(env.get(MODEL_PATH_ENV, DEFAULT_MODEL_PATH)),
            expected_sha256=_expected_sha256_from(env, required=False),
        )
    uri = env.get(MODEL_URI_ENV)
    if not uri:
        raise ModelConfigError(f"{MODEL_URI_ENV} is required when {MODEL_SOURCE_ENV}=gcs")
    try:
        gcs_uri = parse_gcs_uri(uri)
    except ValueError as exc:
        raise ModelConfigError(f"{MODEL_URI_ENV}: {exc}") from exc
    return ModelConfig(
        "gcs", gcs_uri=gcs_uri, expected_sha256=_expected_sha256_from(env, required=True)
    )


def load_inference_service(config: ModelConfig) -> ChurnInferenceService:
    """Fetch (gcs) and strictly verify the model; return the in-memory service.

    In gcs mode the downloaded files are deleted once the model is in memory,
    or on any error. No fallback to the other source.
    """
    if config.source == "gcs":
        with download_model_artifacts(config.gcs_uri) as path:
            return ChurnInferenceService.from_artifact(path, expected_sha256=config.expected_sha256)
    return ChurnInferenceService.from_artifact(
        config.local_path, expected_sha256=config.expected_sha256
    )


def create_app(model_path: str | Path | None = None) -> FastAPI:
    """Build the app. The model source is resolved and loaded at startup, not here."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _configure_logging()
        source = "unknown"
        try:
            # Config is validated before any network access; any error aborts startup.
            config = resolve_model_config(model_path)
            source = config.source
            logger.info("model source=%s location=%s", source, config.gcs_uri or config.local_path)
            service = load_inference_service(config)
        except Exception as exc:
            logger.error("model initialization failed source=%s error_type=%s", source, type(exc).__name__)
            raise
        app.state.service = service  # published only after successful verification and load
        logger.info("model verified and loaded source=%s model_version=%s", source, service.model_version)
        try:
            yield
        finally:
            app.state.service = None

    app = FastAPI(
        title="Customer Churn Risk API",
        summary="Uncalibrated churn risk scores for ranking customers.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.service = None

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        """422 with field location, message and type only.

        The default handler echoes each rejected ``input`` value, which would
        return customer data and cannot serialize NaN/Infinity.
        """
        errors = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse({"detail": errors}, status_code=422)

    def get_service(request: Request) -> ChurnInferenceService:
        service = request.app.state.service
        if service is None:
            raise HTTPException(status_code=503, detail="Model not available")
        return service

    @app.get("/health")
    def health() -> dict[str, str]:
        """Liveness: the process is up."""
        return {"status": "ok"}

    @app.get("/ready")
    def ready(request: Request) -> JSONResponse:
        """Readiness: 200 only when a verified model is loaded."""
        service = request.app.state.service
        if service is None:
            return JSONResponse({"status": "unavailable"}, status_code=503)
        return JSONResponse({"status": "ready", "model_version": service.model_version})

    @app.get("/model_version")
    def model_version(service: ChurnInferenceService = Depends(get_service)) -> dict[str, str]:
        """Version of the model actually loaded in memory."""
        return {"model_version": service.model_version}

    @app.post("/predict", response_model=ChurnPredictionResponse)
    def predict(  # sync def: FastAPI runs CPU-bound sklearn inference in a threadpool
        payload: ChurnPredictionRequest,
        service: ChurnInferenceService = Depends(get_service),
    ) -> ChurnPredictionResponse | JSONResponse:
        """Score one customer. 422 invalid input, 503 no model, 500 inference failure."""
        try:
            return service.predict(payload)
        except PredictionError as exc:
            return JSONResponse(
                {"detail": "Prediction failed", "request_id": exc.request_id}, status_code=500
            )

    return app


app = create_app()
