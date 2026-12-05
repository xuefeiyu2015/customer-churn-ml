"""Synthetic, deterministic model inputs and Pipeline shared by tests and the Docker smoke test.

No real data or production model: rows are random draws over the API
vocabulary, and the Pipeline reuses the production cleaning and
preprocessing steps with a small LogisticRegression on top.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from customer_churn_ml.api.schemas import API_TO_MODEL_FIELDS
from customer_churn_ml.preprocessing import build_preprocessor, clean_features

VOCAB = {
    "gender": ["Female", "Male"],
    "partner": ["Yes", "No"],
    "dependents": ["Yes", "No"],
    "phone_service": ["Yes", "No"],
    "multiple_lines": ["Yes", "No", "No phone service"],
    "internet_service": ["DSL", "Fiber optic", "No"],
    **{f: ["Yes", "No", "No internet service"] for f in
       ["online_security", "online_backup", "device_protection",
        "tech_support", "streaming_tv", "streaming_movies"]},
    "contract": ["Month-to-month", "One year", "Two year"],
    "paperless_billing": ["Yes", "No"],
    "payment_method": ["Electronic check", "Mailed check",
                       "Bank transfer (automatic)", "Credit card (automatic)"],
}

PAYLOAD = {
    "gender": "Female", "senior_citizen": 0, "partner": "Yes", "dependents": "No",
    "tenure": 12, "phone_service": "Yes", "multiple_lines": "No",
    "internet_service": "Fiber optic", "online_security": "No", "online_backup": "Yes",
    "device_protection": "No", "tech_support": "No", "streaming_tv": "Yes",
    "streaming_movies": "No", "contract": "Month-to-month", "paperless_billing": "Yes",
    "payment_method": "Electronic check", "monthly_charges": 70.35, "total_charges": 844.2,
}
NEW_CUSTOMER = {**PAYLOAD, "tenure": 0, "total_charges": None}


def synthetic_training_rows(n: int = 120, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Raw model-input rows (original column names) and a random 0/1 target."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, size=n)
    monthly = rng.uniform(20, 110, size=n).round(2)
    api_rows = {f: rng.choice(v, size=n) for f, v in VOCAB.items()}
    api_rows |= {"senior_citizen": rng.integers(0, 2, size=n), "tenure": tenure,
                 "monthly_charges": monthly, "total_charges": (tenure * monthly).round(2)}
    X = pd.DataFrame({API_TO_MODEL_FIELDS[f]: api_rows[f] for f in API_TO_MODEL_FIELDS})
    return X, rng.integers(0, 2, size=n)


def fit_synthetic_pipeline(n: int = 120, seed: int = 0) -> Pipeline:
    """Production cleaning + preprocessing, small LogisticRegression, fitted on synthetic rows."""
    X, y = synthetic_training_rows(n, seed)
    return Pipeline([
        ("clean", FunctionTransformer(clean_features)),
        ("prep", build_preprocessor()),
        ("model", LogisticRegression(max_iter=1000)),
    ]).fit(X, y)
