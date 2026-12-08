"""In-memory churn inference service around a strictly verified model artifact.

The service only orchestrates: it maps a validated request to the 19 raw
model columns and calls the fitted Pipeline, which does all cleaning,
imputation, encoding and scaling. Nothing here repeats that logic.
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from customer_churn_ml.api.schemas import ChurnPredictionRequest, ChurnPredictionResponse
from customer_churn_ml.evaluation import positive_class_proba
from customer_churn_ml.persistence import load_verified_model

logger = logging.getLogger(__name__)

NULL_TOTAL_CHARGES_WARNING = (
    "total_charges was null (new customer); the model pipeline treats it as 0."
)


class PredictionError(RuntimeError):
    """Inference failed unexpectedly. Carries the request ID for log correlation."""

    def __init__(self, request_id: str) -> None:
        super().__init__(f"Prediction failed (request_id={request_id})")
        self.request_id = request_id


class ChurnInferenceService:
    """Holds one verified Pipeline in memory and scores single customers."""

    def __init__(self, model: Pipeline, metadata: dict[str, Any]) -> None:
        """Wrap an already verified model and the metadata snapshot used to verify it."""
        self.model = model
        self.metadata = metadata
        self.model_version: str = metadata["model_version"]

    @classmethod
    def from_artifact(
        cls, path: str | Path, *, expected_sha256: str | None = None
    ) -> ChurnInferenceService:
        """Strictly verify and load the artifact; any integrity problem raises.

        ``expected_sha256`` (optional) pins the artifact to a trusted checksum;
        see ``load_verified_model``.
        """
        model, metadata = load_verified_model(path, expected_sha256=expected_sha256)
        return cls(model, metadata)

    def predict(self, request: ChurnPredictionRequest) -> ChurnPredictionResponse:
        """Score one validated request.

        Logs request ID, model version, duration and outcome only, never
        customer features. Unexpected failures are logged and re-raised as
        ``PredictionError``; they are not repaired.
        """
        request_id = str(uuid.uuid4())
        start = time.perf_counter()
        try:
            features = pd.DataFrame([request.to_model_input()])
            scores = positive_class_proba(self.model, features)
            if scores.shape != (1,):
                raise ValueError(f"Expected one score, got shape {scores.shape}")
            warnings = [NULL_TOTAL_CHARGES_WARNING] if request.total_charges is None else []
            response = ChurnPredictionResponse(
                churn_risk_score=float(scores[0]),
                model_version=self.model_version,
                request_id=request_id,
                warnings=warnings,
            )
        except Exception as exc:
            # Exception type only: messages from the Pipeline can quote input values.
            logger.error(
                "prediction failed request_id=%s model_version=%s duration_ms=%.2f error_type=%s",
                request_id, self.model_version, _elapsed_ms(start), type(exc).__name__,
            )
            raise PredictionError(request_id) from exc

        logger.info(
            "prediction succeeded request_id=%s model_version=%s duration_ms=%.2f",
            request_id, self.model_version, _elapsed_ms(start),
        )
        return response


def _elapsed_ms(start: float) -> float:
    """Milliseconds since ``start`` (a ``time.perf_counter()`` value)."""
    return (time.perf_counter() - start) * 1000
