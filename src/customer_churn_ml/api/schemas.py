"""Pydantic v2 request/response schemas for churn risk scoring.

The request schema is a strict, explicit contract for *external* callers:
snake_case field names, exact categorical spellings, JSON numbers only. It
only validates; it does no cleaning, encoding, scaling or imputation. All
feature processing stays in the fitted sklearn Pipeline
(``preprocessing.clean_features`` -> ``ColumnTransformer`` -> model), which
receives ``ChurnPredictionRequest.to_model_input()`` unchanged.

The request is deliberately stricter than ``clean_features`` (which
lower-cases and trims values from the CSV): API callers must send the exact
values below, so typos fail loudly instead of being silently normalized or
one-hot encoded as an unseen (all-zero) category.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

YesNo = Literal["Yes", "No"]
YesNoPhone = Literal["Yes", "No", "No phone service"]
YesNoInternet = Literal["Yes", "No", "No internet service"]

# Strict mode rejects bool, numeric strings and fractional ints; allow_inf_nan rejects NaN/±inf.
NonNegativeInt = Annotated[int, Field(ge=0)]
SeniorFlag = Annotated[int, Field(ge=0, le=1)]
Money = Annotated[float, Field(ge=0, allow_inf_nan=False)]  # accepts JSON ints and floats

# External API field -> original model input column (raw CSV name), in model column order.
API_TO_MODEL_FIELDS: dict[str, str] = {
    "gender": "gender",
    "senior_citizen": "SeniorCitizen",
    "partner": "Partner",
    "dependents": "Dependents",
    "tenure": "tenure",
    "phone_service": "PhoneService",
    "multiple_lines": "MultipleLines",
    "internet_service": "InternetService",
    "online_security": "OnlineSecurity",
    "online_backup": "OnlineBackup",
    "device_protection": "DeviceProtection",
    "tech_support": "TechSupport",
    "streaming_tv": "StreamingTV",
    "streaming_movies": "StreamingMovies",
    "contract": "Contract",
    "paperless_billing": "PaperlessBilling",
    "payment_method": "PaymentMethod",
    "monthly_charges": "MonthlyCharges",
    "total_charges": "TotalCharges",
}


class ChurnPredictionRequest(BaseModel):
    """Raw features of one customer. All 19 fields are required; only
    ``total_charges`` may be ``null`` (and only when ``tenure`` is 0)."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    gender: Literal["Female", "Male"]
    senior_citizen: SeniorFlag
    partner: YesNo
    dependents: YesNo
    tenure: NonNegativeInt = Field(description="Months with the company.")
    phone_service: YesNo
    multiple_lines: YesNoPhone
    internet_service: Literal["DSL", "Fiber optic", "No"]
    online_security: YesNoInternet
    online_backup: YesNoInternet
    device_protection: YesNoInternet
    tech_support: YesNoInternet
    streaming_tv: YesNoInternet
    streaming_movies: YesNoInternet
    contract: Literal["Month-to-month", "One year", "Two year"]
    paperless_billing: YesNo
    payment_method: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    monthly_charges: Money
    total_charges: Money | None = Field(
        description="Required key; may be null only for new customers (tenure == 0)."
    )

    @model_validator(mode="after")
    def _total_charges_null_only_for_new_customers(self) -> ChurnPredictionRequest:
        """``total_charges`` may be null only when ``tenure`` is 0 (same rule as the Pipeline)."""
        if self.total_charges is None and self.tenure != 0:
            raise ValueError("total_charges may be null only when tenure is 0")
        return self

    def to_model_input(self) -> dict[str, Any]:
        """The 19 original model input columns with raw values (None preserved).

        Pure mapping: no encoding, scaling or imputation. The Pipeline's
        ``clean_features`` step turns a null ``TotalCharges`` into 0.
        """
        return {model: getattr(self, api) for api, model in API_TO_MODEL_FIELDS.items()}


class ChurnPredictionResponse(BaseModel):
    """Scoring result for one customer."""

    model_config = ConfigDict(strict=True, extra="forbid")

    churn_risk_score: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] = Field(
        description=(
            "Uncalibrated churn risk score in [0, 1] for ranking customers. "
            "Not a calibrated probability and not a validated 30-day churn probability."
        )
    )
    model_version: str = Field(min_length=1, pattern=r"\S", description="Content-based model identifier.")
    request_id: str = Field(min_length=1, pattern=r"\S")
    warnings: list[str] = Field(default_factory=list)
