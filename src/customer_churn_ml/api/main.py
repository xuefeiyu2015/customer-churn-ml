"""FastAPI app for churn risk scoring.

Run locally (from the repository root)::

    uv run uvicorn customer_churn_ml.api.main:app

The model is loaded once at startup via ``load_verified_model``. If the
artifact is missing, corrupted or fails strict verification, startup fails;
there is no fallback to unverified loading. Set ``CHURN_MODEL_PATH`` to use
another artifact (default: ``models/churn_random_forest.joblib``, relative to
the working directory).
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from customer_churn_ml.api.schemas import ChurnPredictionRequest, ChurnPredictionResponse
from customer_churn_ml.api.service import ChurnInferenceService, PredictionError

MODEL_PATH_ENV = "CHURN_MODEL_PATH"
DEFAULT_MODEL_PATH = Path("models/churn_random_forest.joblib")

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


def create_app(model_path: str | Path | None = None) -> FastAPI:
    """Build the app. The model path is resolved and loaded at startup, not here."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _configure_logging()
        path = resolve_model_path(model_path)
        # Any error (missing file, integrity failure, not a Pipeline) aborts startup.
        app.state.service = ChurnInferenceService.from_artifact(path)
        logger.info("model loaded model_version=%s", app.state.service.model_version)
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
