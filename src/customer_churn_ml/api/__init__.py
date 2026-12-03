"""API-facing contracts for the churn model (schemas only; no web server yet)."""

from customer_churn_ml.api.schemas import (
    API_TO_MODEL_FIELDS,
    ChurnPredictionRequest,
    ChurnPredictionResponse,
)

__all__ = ["API_TO_MODEL_FIELDS", "ChurnPredictionRequest", "ChurnPredictionResponse"]
