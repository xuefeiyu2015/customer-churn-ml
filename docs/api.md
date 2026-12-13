# Inference API

[← README](../README.md) · [Architecture](architecture.md) · [Model development](model-development.md) · [Deployment](deployment.md) · [Reliability](reliability.md)

The FastAPI app (`customer_churn_ml.api.main:app`) loads one verified model at startup and scores one customer per request.

**Authentication:** the application has **no authentication of its own**. On Cloud Run, the service is private: Cloud Run IAM requires a Google-signed ID token from an identity with `roles/run.invoker` before a request reaches the container. A locally run server or container accepts any request.

## Run locally

```bash
uv run uvicorn customer_churn_ml.api.main:app            # http://127.0.0.1:8000, Swagger UI at /docs
# or, with an explicit model path:
CHURN_MODEL_PATH=/path/to/model.joblib uv run uvicorn customer_churn_ml.api.main:app
```

Uvicorn runs in the foreground and blocks the terminal (stop with Ctrl+C); run tests in a separate terminal.

Run from the repository root: the default model path is `models/churn_random_forest.joblib`, relative to the working directory. At startup the model is loaded **once** with `load_verified_model`. If the artifact is missing, corrupted or fails strict verification (including legacy artifacts without a checksum), the server refuses to start. There is no fallback to unverified loading.

## Endpoints

| Endpoint | Behaviour |
|---|---|
| `POST /predict` | 200 with a `ChurnPredictionResponse`; 422 for invalid input (no inference is run); 503 if no model is loaded; 500 `{"detail": "Prediction failed", "request_id": ...}` for unexpected inference errors (no internal details) |
| `GET /health` | 200 `{"status": "ok"}` while the process is running |
| `GET /ready` | 200 with the loaded `model_version` when a model is loaded, otherwise 503 |
| `GET /model_version` | 200 `{"model_version": ...}` for the model in memory, otherwise 503 |

Example request:

```bash
curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "gender": "Female", "senior_citizen": 0, "partner": "Yes", "dependents": "No",
  "tenure": 2, "phone_service": "Yes", "multiple_lines": "No",
  "internet_service": "Fiber optic", "online_security": "No", "online_backup": "No",
  "device_protection": "No", "tech_support": "No", "streaming_tv": "Yes",
  "streaming_movies": "Yes", "contract": "Month-to-month", "paperless_billing": "Yes",
  "payment_method": "Electronic check", "monthly_charges": 95.5, "total_charges": 191.0
}'
```

```json
{"churn_risk_score": 0.744, "model_version": "sha256-c80eefe58b25",
 "request_id": "e84b60d8-0521-4d18-a65b-ab6d76519a98", "warnings": []}
```

The score is an uncalibrated ranking score, not a churn probability. A request with `"tenure": 0, "total_charges": null` succeeds with a warning that the Pipeline treats the missing total as 0. Validation errors (422) list each field's location, message and type, without echoing the submitted values.

Each prediction logs its request ID, model version, duration and success or failure (standard `logging`). Customer features are never logged.

## Schema contract

`ChurnPredictionRequest` (`customer_churn_ml.api.schemas`) is the strict external contract for one customer:

- **19 required snake_case fields** (`gender`, `senior_citizen`, …, `monthly_charges`, `total_charges`). Extra fields, including `customerID`, `Churn` and the original CSV names such as `SeniorCitizen`, are rejected.
- **Categoricals:** exact values only, e.g. `"Fiber optic"`, `"No internet service"`, `"Bank transfer (automatic)"`. Wrong capitalization, extra whitespace and unknown values are rejected, not normalized.
- **Numbers:** `senior_citizen` is the integer 0 or 1; `tenure` is a non-negative integer; `monthly_charges` and `total_charges` are finite, non-negative JSON numbers. Numeric strings, booleans, fractional `tenure`, NaN and ±Infinity are rejected.
- **`total_charges`** must be present but may be `null`, only when `tenure` is 0.

`request.to_model_input()` returns exactly the 19 original model columns (`gender`, `SeniorCitizen`, …, `TotalCharges`) with raw values and `None` preserved. Cleaning, imputation (null `TotalCharges` → 0), encoding and scaling remain in the fitted Pipeline.

`ChurnPredictionResponse` has `churn_risk_score` (finite, in [0, 1]), non-empty `model_version` and `request_id`, and `warnings` (defaults to an empty list).

## Model source configuration

| Variable | Used in | Meaning |
|---|---|---|
| `CHURN_MODEL_SOURCE` | both | `local` (default) or `gcs`. Any other value (including `GCS` or an empty string) stops startup. |
| `CHURN_MODEL_PATH` | local | Path to the `.joblib` file; the `.json` sidecar must sit next to it. Default `models/churn_random_forest.joblib`. **Ignored in gcs mode**, so the Docker image's default (`/app/models/churn_random_forest.joblib`) does not interfere. |
| `CHURN_MODEL_URI` | gcs (required) | `gs://bucket/path/model.joblib`. The sidecar is the object with the same name ending in `.json` (`gs://bucket/path/model.json`). |
| `CHURN_EXPECTED_SHA256` | gcs (required), local (optional) | Full lowercase 64-character SHA-256 of the `.joblib`: the `artifact_sha256` in the sidecar written by `save_model`. Not the 12-character `model_version`. |

Precedence: `create_app(model_path=...)` always loads that local file and reads none of these variables (used by tests). Otherwise `CHURN_MODEL_SOURCE` decides, and the configuration is validated before any file or network access. The service never falls back from one source to the other: a GCS failure does not load a local file, and vice versa.

## Loading the model from Google Cloud Storage

```bash
CHURN_MODEL_SOURCE=gcs \
CHURN_MODEL_URI=gs://my-bucket/churn/2026-12-01/churn_random_forest.joblib \
CHURN_EXPECTED_SHA256=<artifact_sha256 from the model's .json sidecar> \
uv run uvicorn customer_churn_ml.api.main:app
```

Upload both files written by `save_model` (`.joblib` and `.json`) side by side. Take the expected checksum from the sidecar you produced (`jq -r .artifact_sha256 model.json`) and keep it in deployment configuration (e.g. a Cloud Run environment variable), not next to the artifact.

Startup in gcs mode:

1. Validate the configuration (source, URI, checksum format). Errors stop startup before any network request.
2. Download the model and the sidecar into a fresh temporary directory.
3. `load_verified_model(path, expected_sha256=...)`: the sidecar's `artifact_sha256` must equal `CHURN_EXPECTED_SHA256`, `model_version` must match it, and the downloaded bytes must hash to it. All of this happens before `joblib.load`, which then deserializes exactly the verified bytes.
4. Delete the temporary directory, then publish the service (`/ready` → 200). On any error the directory is also deleted, and startup fails.

The model is downloaded once per process; predictions never touch GCS. A new model needs a new `CHURN_MODEL_URI`/`CHURN_EXPECTED_SHA256` and a restart (a new Cloud Run revision).

**Credentials** come from [Application Default Credentials](https://cloud.google.com/docs/authentication/application-default-credentials). The code reads no key files, and none should be baked into the image.

- **Cloud Run:** the service runs as a dedicated runtime service account, granted bucket-scoped read access (`roles/storage.objectViewer` on the model bucket).
- **Locally:** `gcloud auth application-default login`, as a user with read access to the bucket.

### Retries and timeouts

The SDK retries each object; the application adds no retry loop of its own.

- Transient errors are retried: 408, 429, 500, 502, 503, 504, connection errors and request timeouts.
- Backoff is exponential with full jitter: a random sleep in [0, 1], [0, 2], [0, 4] seconds, then [0, 8] seconds for each later retry.
- Retries stop when the next sleep would pass a **30 s retry budget per object**. The last error is raised, wrapped in `google.api_core.exceptions.RetryError`. The budget is not a strict end-to-end download deadline (see the next points).
- Each HTTP attempt has a 5 s connect and a 15 s read timeout. The read timeout is the longest wait for the next bytes, not a limit on the whole download.
- An attempt already in progress is not cut off at 30 s. The worst case per object is therefore about 30 s plus one attempt, and twice that for the model plus its sidecar.
- Credential lookup is not covered by this budget.

These fail immediately, without retries: missing objects (404, a deployment error), permission errors (401/403), invalid configuration and integrity failures. The SDK's CRC32C/MD5 check rejects corrupted or truncated downloads; the SHA-256 check rejects anything else.

**SDK note:** `google-cloud-storage` 3.x may send a background bucket-metadata request (`storage.buckets.get`) to label its tracing spans. Without bucket-metadata permission, that request gets a 403, which the SDK ignores (debug log only). It does not affect startup. Set `DISABLE_GCS_PYTHON_CLIENT_OTEL_BUCKET_METADATA=true` to turn it off; the CD workflow sets it on Cloud Run.
