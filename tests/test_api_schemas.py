"""Unit tests for the Pydantic API schemas (synthetic data only)."""

import json
import math

import pandas as pd
import pytest
from pydantic import ValidationError

from customer_churn_ml.api.schemas import (
    API_TO_MODEL_FIELDS,
    ChurnPredictionRequest,
    ChurnPredictionResponse,
)
from customer_churn_ml.preprocessing import FEATURE_COLUMNS, clean_features

CATEGORICAL_FIELDS = {
    "gender": ["Female", "Male"],
    "partner": ["Yes", "No"],
    "dependents": ["Yes", "No"],
    "phone_service": ["Yes", "No"],
    "multiple_lines": ["Yes", "No", "No phone service"],
    "internet_service": ["DSL", "Fiber optic", "No"],
    "online_security": ["Yes", "No", "No internet service"],
    "online_backup": ["Yes", "No", "No internet service"],
    "device_protection": ["Yes", "No", "No internet service"],
    "tech_support": ["Yes", "No", "No internet service"],
    "streaming_tv": ["Yes", "No", "No internet service"],
    "streaming_movies": ["Yes", "No", "No internet service"],
    "contract": ["Month-to-month", "One year", "Two year"],
    "paperless_billing": ["Yes", "No"],
    "payment_method": ["Electronic check", "Mailed check",
                       "Bank transfer (automatic)", "Credit card (automatic)"],
}
NUMERIC_FIELDS = ["senior_citizen", "tenure", "monthly_charges", "total_charges"]


def valid_payload(**overrides):
    payload = {
        "gender": "Female",
        "senior_citizen": 0,
        "partner": "Yes",
        "dependents": "No",
        "tenure": 12,
        "phone_service": "Yes",
        "multiple_lines": "No",
        "internet_service": "Fiber optic",
        "online_security": "No",
        "online_backup": "Yes",
        "device_protection": "No",
        "tech_support": "No",
        "streaming_tv": "Yes",
        "streaming_movies": "No internet service",
        "contract": "Month-to-month",
        "paperless_billing": "Yes",
        "payment_method": "Electronic check",
        "monthly_charges": 70.35,
        "total_charges": 844.2,
    }
    payload.update(overrides)
    return payload


def error_locs(exc_info) -> set:
    return {err["loc"][0] if err["loc"] else "__root__" for err in exc_info.value.errors()}


def assert_rejected(payload, field=None):
    with pytest.raises(ValidationError) as exc_info:
        ChurnPredictionRequest.model_validate(payload)
    if field is not None:
        assert field in error_locs(exc_info)
    return exc_info


# ---------------------------------------------------------------- valid requests


def test_valid_complete_request():
    req = ChurnPredictionRequest.model_validate(valid_payload())
    assert req.model_dump() == valid_payload()


def test_valid_request_from_json():
    req = ChurnPredictionRequest.model_validate_json(json.dumps(valid_payload()))
    assert req.model_dump() == valid_payload()


@pytest.mark.parametrize(("field", "values"), CATEGORICAL_FIELDS.items())
def test_every_allowed_categorical_value_accepted(field, values):
    for value in values:
        assert getattr(ChurnPredictionRequest.model_validate(valid_payload(**{field: value})), field) == value


@pytest.mark.parametrize("field", ["monthly_charges", "total_charges"])
@pytest.mark.parametrize("value", [0, 0.0, 50, 99.95])
def test_money_accepts_json_ints_and_floats(field, value):
    assert getattr(ChurnPredictionRequest.model_validate(valid_payload(**{field: value})), field) == value


def test_schema_has_exactly_19_required_fields():
    fields = ChurnPredictionRequest.model_fields
    assert len(fields) == 19
    assert all(f.is_required() for f in fields.values())
    assert set(ChurnPredictionRequest.model_json_schema()["required"]) == set(fields)


# ---------------------------------------------------------------- missing / null


@pytest.mark.parametrize("field", list(API_TO_MODEL_FIELDS))
def test_missing_required_field_rejected(field):
    payload = valid_payload()
    del payload[field]
    exc_info = assert_rejected(payload, field)
    assert any(e["type"] == "missing" for e in exc_info.value.errors())


def test_null_total_charges_with_zero_tenure_preserved_as_none():
    req = ChurnPredictionRequest.model_validate(valid_payload(tenure=0, total_charges=None))
    assert req.total_charges is None


@pytest.mark.parametrize("tenure", [1, 72])
def test_null_total_charges_with_positive_tenure_rejected(tenure):
    exc_info = assert_rejected(valid_payload(tenure=tenure, total_charges=None))
    assert "total_charges may be null only when tenure is 0" in str(exc_info.value)


def test_zero_tenure_with_numeric_total_charges_accepted():
    assert ChurnPredictionRequest.model_validate(valid_payload(tenure=0, total_charges=0)).total_charges == 0


@pytest.mark.parametrize("field", [f for f in API_TO_MODEL_FIELDS if f != "total_charges"])
def test_null_in_non_nullable_field_rejected(field):
    assert_rejected(valid_payload(**{field: None}), field)


# ---------------------------------------------------------------- numeric validation


@pytest.mark.parametrize("field", NUMERIC_FIELDS)
@pytest.mark.parametrize("value", [-1, -0.01])
def test_negative_numbers_rejected(field, value):
    assert_rejected(valid_payload(**{field: value}), field)


@pytest.mark.parametrize("field", NUMERIC_FIELDS)
@pytest.mark.parametrize("value", ["1", "0", "12.5", " 3 ", ""])
def test_numeric_strings_rejected(field, value):
    assert_rejected(valid_payload(**{field: value}), field)


@pytest.mark.parametrize("field", NUMERIC_FIELDS)
@pytest.mark.parametrize("value", [True, False])
def test_booleans_in_numeric_fields_rejected(field, value):
    assert_rejected(valid_payload(**{field: value}), field)


@pytest.mark.parametrize("value", [1.5, 12.0, 0.0])
def test_fractional_or_float_tenure_rejected(value):
    assert_rejected(valid_payload(tenure=value), "tenure")


@pytest.mark.parametrize("value", [2, -1, 1.0, 0.0, "1", "Yes", True, None])
def test_invalid_senior_citizen_rejected(value):
    assert_rejected(valid_payload(senior_citizen=value), "senior_citizen")


@pytest.mark.parametrize("field", ["monthly_charges", "total_charges"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nan_and_infinity_rejected(field, value):
    assert_rejected(valid_payload(**{field: value}), field)


@pytest.mark.parametrize("field", ["monthly_charges", "total_charges"])
@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_nan_and_infinity_rejected_from_json(field, token):
    raw = json.dumps(valid_payload(**{field: 0})).replace(f'"{field}": 0', f'"{field}": {token}')
    with pytest.raises(ValidationError):
        ChurnPredictionRequest.model_validate_json(raw)


# ---------------------------------------------------------------- categorical validation


@pytest.mark.parametrize("field", list(CATEGORICAL_FIELDS))
def test_unknown_categorical_value_rejected(field):
    assert_rejected(valid_payload(**{field: "Unknown"}), field)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("gender", "female"),
        ("gender", "MALE"),
        ("partner", "yes"),
        ("internet_service", "fiber optic"),
        ("internet_service", "dsl"),
        ("contract", "month-to-month"),
        ("streaming_tv", "No Internet Service"),
        ("payment_method", "electronic check"),
        ("multiple_lines", "no_phone_service"),
    ],
)
def test_incorrect_capitalization_rejected(field, value):
    assert_rejected(valid_payload(**{field: value}), field)


@pytest.mark.parametrize(
    ("field", "value"),
    [("gender", " Female"), ("partner", "Yes "), ("contract", "One  year"),
     ("payment_method", "Mailed check\n"), ("internet_service", "\tDSL")],
)
def test_unexpected_whitespace_rejected(field, value):
    assert_rejected(valid_payload(**{field: value}), field)


@pytest.mark.parametrize("field", list(CATEGORICAL_FIELDS))
@pytest.mark.parametrize("value", [1, True])
def test_non_string_categorical_rejected(field, value):
    assert_rejected(valid_payload(**{field: value}), field)


# ---------------------------------------------------------------- extra / alias fields


@pytest.mark.parametrize(
    "extra",
    [{"customerID": "0001-TEST"}, {"Churn": "Yes"}, {"churn": "No"}, {"unexpected": 1}],
)
def test_extra_fields_rejected(extra):
    exc_info = assert_rejected(valid_payload(**extra), next(iter(extra)))
    assert all(e["type"] == "extra_forbidden" for e in exc_info.value.errors())


@pytest.mark.parametrize(("api_name", "csv_name"),
                         [(a, m) for a, m in API_TO_MODEL_FIELDS.items() if a != m])
def test_original_csv_field_names_rejected(api_name, csv_name):
    payload = valid_payload()
    payload[csv_name] = payload.pop(api_name)
    exc_info = assert_rejected(payload)
    assert {api_name, csv_name} <= error_locs(exc_info)


def test_request_with_only_csv_field_names_rejected():
    payload = {API_TO_MODEL_FIELDS[k]: v for k, v in valid_payload().items()}
    assert_rejected(payload)


# ---------------------------------------------------------------- feature mapping


def test_mapping_exact_all_19_fields():
    payload = valid_payload()
    mapped = ChurnPredictionRequest.model_validate(payload).to_model_input()

    assert list(mapped) == list(API_TO_MODEL_FIELDS.values())
    assert len(mapped) == 19
    assert mapped == {API_TO_MODEL_FIELDS[k]: v for k, v in payload.items()}
    assert mapped["InternetService"] == "Fiber optic"  # raw value, not normalized


def test_mapping_preserves_none():
    mapped = ChurnPredictionRequest.model_validate(
        valid_payload(tenure=0, total_charges=None)
    ).to_model_input()
    assert "TotalCharges" in mapped and mapped["TotalCharges"] is None


def test_mapping_matches_model_feature_contract():
    normalized = [name.lower().replace(" ", "_") for name in API_TO_MODEL_FIELDS.values()]
    assert normalized == FEATURE_COLUMNS
    assert list(API_TO_MODEL_FIELDS) == list(ChurnPredictionRequest.model_fields)


@pytest.mark.parametrize("overrides", [{}, {"tenure": 0, "total_charges": None}])
def test_mapped_input_accepted_by_pipeline_cleaning(overrides):
    mapped = ChurnPredictionRequest.model_validate(valid_payload(**overrides)).to_model_input()
    cleaned = clean_features(pd.DataFrame([mapped]))
    assert list(cleaned.columns) == FEATURE_COLUMNS
    if overrides:
        assert cleaned.loc[0, "totalcharges"] == 0.0  # Pipeline, not the schema, imputes


# ---------------------------------------------------------------- response


def valid_response(**overrides):
    data = {"churn_risk_score": 0.42, "model_version": "sha256-3f2a9c1b7d4e", "request_id": "req-1"}
    data.update(overrides)
    return data


@pytest.mark.parametrize("score", [0, 0.0, 1, 1.0, 0.5, 1e-12])
def test_response_score_boundaries_accepted(score):
    assert ChurnPredictionResponse.model_validate(valid_response(churn_risk_score=score)).churn_risk_score == score


@pytest.mark.parametrize(
    "score", [-1e-9, 1.0000001, 2, math.nan, math.inf, -math.inf, "0.5", True, None]
)
def test_response_invalid_score_rejected(score):
    with pytest.raises(ValidationError):
        ChurnPredictionResponse.model_validate(valid_response(churn_risk_score=score))


@pytest.mark.parametrize("field", ["model_version", "request_id"])
@pytest.mark.parametrize("value", ["", "   ", None, 123])
def test_response_identifiers_must_be_non_empty_strings(field, value):
    with pytest.raises(ValidationError):
        ChurnPredictionResponse.model_validate(valid_response(**{field: value}))


@pytest.mark.parametrize("field", ["churn_risk_score", "model_version", "request_id"])
def test_response_required_fields(field):
    data = valid_response()
    del data[field]
    with pytest.raises(ValidationError):
        ChurnPredictionResponse.model_validate(data)


def test_response_warnings_default_lists_are_independent():
    a = ChurnPredictionResponse.model_validate(valid_response())
    b = ChurnPredictionResponse.model_validate(valid_response())
    assert a.warnings == [] and b.warnings == []
    a.warnings.append("note")
    assert b.warnings == []
    assert ChurnPredictionResponse.model_validate(valid_response()).warnings == []


def test_response_rejects_extra_fields_and_non_string_warnings():
    with pytest.raises(ValidationError):
        ChurnPredictionResponse.model_validate(valid_response(probability=0.4))
    with pytest.raises(ValidationError):
        ChurnPredictionResponse.model_validate(valid_response(warnings=[1]))


def test_response_score_not_described_as_calibrated_probability():
    description = ChurnPredictionResponse.model_fields["churn_risk_score"].description
    assert "Not a calibrated probability" in description
    assert "not a validated 30-day" in description
