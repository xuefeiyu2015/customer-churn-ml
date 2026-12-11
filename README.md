# Customer Churn Risk Ranking

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9?logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![Tests](https://img.shields.io/badge/Tests-342%20passed-2EA44F?logo=pytest&logoColor=white)](tests/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Inference%20API-009688?logo=fastapi&logoColor=white)](#run-the-inference-api)

A reproducible machine learning system for customer churn risk ranking under limited outreach capacity.

**Quickstart (package pipeline):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuefeiyu2015/customer-churn-ml/blob/main/notebooks/quickstart.ipynb) &nbsp; **Analysis notebook (EDA + model selection):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuefeiyu2015/customer-churn-ml/blob/main/notebooks/churn_analysis.ipynb) &nbsp;📖 [View on GitHub](notebooks/churn_analysis.ipynb)

## Project Overview

A reproducible ML training package that **ranks telecom customers by churn risk**, so a retention team that can only contact **500 of 7,043 customers** knows whom to call first. The workflow started as an exploratory notebook and was refactored into a tested Python package with a persisted end-to-end sklearn Pipeline.

## Key Results

| Holdout metric (1,409 customers) | Result |
|---|---|
| **Precision@100**: churners among the 100 highest-risk customers | **0.81** (vs. 0.265 at random) |
| **Lift@100** over random selection | **3.05×** |
| Average Precision (PR AUC) | 0.6588 |
| ROC AUC | 0.8441 |

<sub>Measured on a stratified 20% holdout of the IBM Telco dataset. This is a static benchmark: no deployment, and no claim about the causal effect of retention outreach (see [Limitations](#known-limitations)).</sub>

![Training and inference architecture](docs/figures/architecture.svg)
<sub>*Illustrative diagram.*</sub>

## Business problem

The retention team's capacity is ~7.1% of customers (500 / 7,043). What matters is **putting the most likely churners at the top of the list**, not classifying every customer correctly. Evaluation therefore focuses on ranking:

- **Precision@K**: the share of actual churners among the K highest-ranked customers ("of the people we call, how many were really at risk?").
- **Lift@K**: Precision@K divided by the base churn rate ("how much better than calling K people at random?").
- **Average Precision**: the primary model-selection metric, because churn is the minority class (26.5%). **ROC AUC** is reported as a secondary metric.

K keeps the 500 / 7,043 ratio for each evaluation set: **K = 100** on the 1,409-customer holdout and **K = 400** on the 5,634 out-of-fold training predictions. Using K = 500 on the holdout would overstate the budget.

## Results

<table>
<tr>
<td width="50%"><img src="docs/figures/precision_at_100_vs_random.png" alt="Churners reached among 100 contacts: 81 with the model vs 26.5 expected at random"></td>
<td width="50%"><img src="docs/figures/pr_curve_holdout.png" alt="Holdout precision-recall curve, AP 0.6588"></td>
</tr>
<tr>
<td><sub><b>Measured, holdout.</b> 81 of the 100 top-ranked customers churned, against 26.5 expected from random selection.</sub></td>
<td><sub><b>Measured, holdout.</b> Precision-recall curve of the final model. The dot marks the top-100 operating point.</sub></td>
</tr>
</table>

**Selected model:** `RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=20, class_weight=None, random_state=42, n_jobs=1)`, chosen in the [analysis notebook](notebooks/churn_analysis.ipynb) by 5-fold stratified grid search on the training split. The candidates were a dummy baseline, logistic regression and random forest.

| Training split only | Logistic regression | **Random forest** |
|---|---|---|
| CV AP, mean of 5 folds (± std) | 0.6615 ± 0.0195 | **0.6638 ± 0.0202** |
| OOF AP, pooled | 0.6585 | **0.6601** |
| OOF Precision@400 | 0.7825 | **0.8025** |
| OOF Lift@400 | 2.95× | **3.02×** |

- **CV AP vs. OOF AP:** *mean fold-level CV AP* averages five per-fold scores. *Pooled OOF AP* is one AP over all 5,634 out-of-fold predictions together. They measure slightly different things.
- **Why random forest:** the AP gap (~0.002) is far smaller than the fold-to-fold std (~0.02), so the random forest was preferred mainly for its higher Precision@400. Logistic regression remains a simpler, interpretable alternative.

<details>
<summary>Hyperparameter effects (from the analysis notebook, CV on the training split)</summary>

![Train vs validation average precision across hyperparameters](docs/figures/hyperparameter_effects_ap.png)

Increasing `min_samples_leaf` closes the random forest's train/validation gap. Logistic regression barely changes across `C` and `class_weight`.
</details>

No feature-importance chart is included: the analysis did not study feature attributions, and impurity-based importances over one-hot features would be easy to misread.

## Dataset

- **IBM Telco Customer Churn**, via [mlbookcamp-code](https://raw.githubusercontent.com/alexeygrigorev/mlbookcamp-code/master/chapter-03-churn-prediction/WA_Fn-UseC_-Telco-Customer-Churn.csv). The file is 7,043 rows × 21 columns: `customerID`, **19 input features** and the `Churn` target.
- **Split:** stratified 80/20 train/holdout split with `random_state=42` (5,634 / 1,409 customers).
- **Not redistributed:** the CSV is git-ignored, not committed. Download it from the public URL above and verify its SHA-256 (see [Getting started](#getting-started)). The mirror does not state license terms, so check the original IBM sample-data terms before reusing the data.
- **TotalCharges rule:** 11 customers have a blank `TotalCharges`. All have `tenure == 0`, so the value becomes 0. A blank value with `tenure > 0` raises an error rather than being imputed silently.

> **Static benchmark.** The dataset has no feature observation cutoff and no prediction horizon, so this is **not** a validated "who will churn in the next 30 days" system.

## Package architecture

| Module | Responsibility | Used in |
|---|---|---|
| `preprocessing.py` | `clean_features`: raw CSV-style rows → validated features (normalization, TotalCharges rule, Yes/No → 1/0; drops `customerID`/`Churn`). `prepare_target`: target → 0/1. `build_preprocessor`: one-hot + scaling `ColumnTransformer` (40 features). | Training and inference |
| `evaluation.py` | Pure metrics: `compute_k`, `precision_at_k`, `lift_at_k`, `positive_class_proba`, `compute_metrics`. Non-1D scores are rejected. | Training |
| `persistence.py` | `save_model`, `load_model`, `load_verified_model`, `verify_artifact` and `load_metadata`: a joblib artifact plus a JSON metadata sidecar with a SHA-256 checksum and content-based `model_version`, overwrite protection and strict integrity checks (optionally pinned to a trusted, independently configured checksum). | Training and inference |
| `artifact_store.py` | Downloads a model and its sidecar from Google Cloud Storage into a temporary directory (official SDK, Application Default Credentials, bounded SDK retries). Retrieval only; verification stays in `persistence.py`. | Inference API |
| `training.py` | Load → split → fit → evaluate → save → reload and verify. Also provides the command-line entry point. | Training |
| `api/schemas.py` | Pydantic v2 `ChurnPredictionRequest` / `ChurnPredictionResponse` and the explicit API → model field mapping. Validation only; no feature processing. | Inference API |
| `api/service.py` | `ChurnInferenceService`: holds the verified Pipeline in memory and scores one request via `positive_class_proba`. | Inference API |
| `api/main.py` | FastAPI app (`create_app`, `app`): resolves the model source (local or GCS), loads the model at startup and serves `/predict`, `/health`, `/ready`, `/model_version`. | Inference API |

**Why persist the whole Pipeline?** Cleaning, encoding, scaling and the model are saved as one sklearn `Pipeline`, so inference takes the same raw customer rows as training and applies identical transformations. This avoids training-serving skew.

## Getting started

**Colab:** two notebooks run in Colab without any setup:

- [Quickstart](https://colab.research.google.com/github/xuefeiyu2015/customer-churn-ml/blob/main/notebooks/quickstart.ipynb) ([source](notebooks/quickstart.ipynb)): clones the repo, installs locked dependencies with uv, downloads and checksum-verifies the dataset, trains, shows the metrics, and scores raw customers. All model code runs from the package.
- [Analysis notebook](https://colab.research.google.com/github/xuefeiyu2015/customer-churn-ml/blob/main/notebooks/churn_analysis.ipynb) ([source](notebooks/churn_analysis.ipynb)): the full EDA and model-selection workflow. It downloads the dataset with `wget` into `data/` (checksum-verified) if it is missing, then runs top to bottom using only pandas, NumPy, matplotlib and scikit-learn (about 2 minutes).

**Local** (Python 3.13, [uv](https://docs.astral.sh/uv/)):

```bash
uv sync --locked                    # runtime + dev dependencies
uv sync --locked --group notebook   # optional: Jupyter kernel + matplotlib
```

Put the dataset at `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` (git-ignored). Expected SHA-256: `88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a`.

### Train

```bash
uv run python -m customer_churn_ml.training
```

| Argument | Default | Description |
|---|---|---|
| `--data` | `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` | Raw CSV path |
| `--model-out` | `models/churn_random_forest.joblib` | Model path (must end in `.joblib`); metadata is written next to it as `.json` |
| `--overwrite` | off | Replace existing artifacts (otherwise the run fails with `FileExistsError`) |
| `--no-oof` | off | Skip the 5-fold out-of-fold evaluation |

Default paths are resolved relative to the repository root. The command prints the holdout and OOF metrics as JSON. Training takes about 5 seconds.

### Predict from raw customer features

```python
import pandas as pd

from customer_churn_ml.evaluation import positive_class_proba
from customer_churn_ml.persistence import load_metadata, load_model

model = load_model("models/churn_random_forest.joblib")  # trusted files only; no integrity check

# Raw rows exactly as in the CSV; customerID is ignored, Churn is not needed.
customers = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv").drop(columns="Churn")

churn_risk = positive_class_proba(model, customers)  # 1D risk scores for ranking (uncalibrated)
top_500 = customers.assign(churn_risk=churn_risk).nlargest(500, "churn_risk")

print(load_metadata("models/churn_random_forest.joblib")["metadata"]["holdout_metrics"])
```

Invalid inputs raise `ValueError`: missing columns or values, non-numeric numbers, non-Yes/No binary values, and a blank `TotalCharges` with `tenure > 0`.

### Artifact identity and strict loading

Every model saved by `save_model` gets these top-level fields in its `.json` sidecar (the caller's metadata stays under `"metadata"`):

| Field | Example | Meaning |
|---|---|---|
| `artifact_sha256` | `3f2a9c1b…` (64 hex) | SHA-256 of the exact `.joblib` bytes, computed before the file is renamed into place |
| `model_version` | `sha256-3f2a9c1b7d4e` | Readable identifier derived from the checksum; identical bytes give the same version |
| `created_at` | `2026-12-02T10:15:30+00:00` | Timezone-aware UTC save time |
| `git_commit` | 40-hex hash or `null` | Commit of the training code; `null` when git is unavailable. No paths or personal details are recorded |

```python
from customer_churn_ml.persistence import load_verified_model, verify_artifact

model, metadata = load_verified_model("models/churn_random_forest.joblib")  # artifact saved with a checksum
print(metadata["model_version"])

verify_artifact("models/churn_random_forest.joblib")  # check only, no unpickling
```

`load_verified_model` reads the sidecar once and the model bytes once, checks the checksum and `model_version` **before** unpickling, deserializes exactly the verified bytes, and returns the Pipeline together with the metadata snapshot used for the check. `load_model(path, verify=True)` delegates to it. It raises:

- `MissingChecksumError` when `artifact_sha256` is missing or malformed (e.g. a legacy artifact);
- `ArtifactIntegrityError` (the parent class) when the sidecar is not a JSON object, `model_version` is missing or inconsistent, or the file's checksum does not match;
- `FileNotFoundError` when the model or sidecar is missing, and `TypeError` when the file is not a sklearn `Pipeline`.

The expected checksum is never rewritten to match an unexpected file. Training reloads its own artifact through the strict path.

**Legacy artifacts** saved before checksums existed still load with `load_model(path)` (default `verify=False`) and `load_metadata(path)`, but the strict path rejects them. There is intentionally no tool that adds a checksum to an existing file; retrain (with `--overwrite` or a new `--model-out`) to give a model an identity.

### API schema contract

*Status: implemented and served by the FastAPI app below.*

`ChurnPredictionRequest` (`customer_churn_ml.api.schemas`) is the strict external contract for one customer:

- **19 required snake_case fields** (`gender`, `senior_citizen`, …, `monthly_charges`, `total_charges`). Extra fields, including `customerID`, `Churn` and the original CSV names such as `SeniorCitizen`, are rejected.
- **Categoricals:** exact values only, e.g. `"Fiber optic"`, `"No internet service"`, `"Bank transfer (automatic)"`. Wrong capitalization, extra whitespace and unknown values are rejected, not normalized.
- **Numbers:** `senior_citizen` is the integer 0 or 1; `tenure` is a non-negative integer; `monthly_charges` and `total_charges` are finite, non-negative JSON numbers. Numeric strings, booleans, fractional `tenure`, NaN and ±Infinity are rejected.
- **`total_charges`** must be present but may be `null`, only when `tenure` is 0.

`request.to_model_input()` returns exactly the 19 original model columns (`gender`, `SeniorCitizen`, …, `TotalCharges`) with raw values and `None` preserved. Cleaning, imputation (null `TotalCharges` → 0), encoding and scaling remain in the fitted Pipeline.

`ChurnPredictionResponse` has `churn_risk_score` (finite, in [0, 1]), non-empty `model_version` and `request_id`, and `warnings` (defaults to an empty list). The score is an uncalibrated ranking score, not a calibrated or 30-day churn probability.

### Run the inference API

```bash
uv run uvicorn customer_churn_ml.api.main:app            # http://127.0.0.1:8000, Swagger UI at /docs
CHURN_MODEL_PATH=/path/to/model.joblib uv run uvicorn customer_churn_ml.api.main:app
```

Run from the repository root: the default model path is `models/churn_random_forest.joblib`, relative to the working directory. At startup the model is loaded **once** with `load_verified_model`. If the artifact is missing, corrupted or fails strict verification (including legacy artifacts without a checksum), the server refuses to start; there is no fallback to unverified loading.

#### Model source configuration

| Variable | Used in | Meaning |
|---|---|---|
| `CHURN_MODEL_SOURCE` | both | `local` (default) or `gcs`. Any other value (including `GCS` or an empty string) stops startup. |
| `CHURN_MODEL_PATH` | local | Path to the `.joblib` file; the `.json` sidecar must sit next to it. Default `models/churn_random_forest.joblib`. **Ignored in gcs mode**, so the Docker image's default (`/app/models/churn_random_forest.joblib`) does not interfere. |
| `CHURN_MODEL_URI` | gcs (required) | `gs://bucket/path/model.joblib`. The sidecar is the object with the same name ending in `.json` (`gs://bucket/path/model.json`). |
| `CHURN_EXPECTED_SHA256` | gcs (required), local (optional) | Full lowercase 64-character SHA-256 of the `.joblib`: the `artifact_sha256` in the sidecar written by `save_model`. Not the 12-character `model_version`. |

Precedence: `create_app(model_path=...)` always loads that local file and reads none of these variables (used by tests). Otherwise `CHURN_MODEL_SOURCE` decides, and the configuration is validated before any file or network access. The service never falls back from one source to the other: a GCS failure does not load a local file, and vice versa.

#### Loading the model from Google Cloud Storage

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

**Authentication** uses [Application Default Credentials](https://cloud.google.com/docs/authentication/application-default-credentials); no key files are read by the code and none should be baked into the image.

- **Cloud Run:** attach a dedicated service account to the service and grant it `roles/storage.objectViewer` on the model bucket only (read objects, no write).
- **Locally:** `gcloud auth application-default login`, as a user with read access to the bucket.

**Retries and timeouts** (per object, done by the SDK; the application adds no retry loop):

- Transient errors are retried: 408, 429, 500, 502, 503, 504, connection errors and request timeouts.
- Backoff is exponential with full jitter: a random sleep in [0, 1], [0, 2], [0, 4] seconds, then [0, 8] seconds for each later retry.
- Retries stop when the next sleep would pass a **30 s budget**. The last error is raised, wrapped in `google.api_core.exceptions.RetryError`.
- Each HTTP attempt has a 5 s connect and a 15 s read timeout. The read timeout is the longest wait for the next bytes, not a limit on the whole download.
- An attempt already in progress is not cut off at 30 s. The worst case per object is therefore about 30 s plus one attempt, and twice that for the model plus its sidecar.
- Credential lookup is not covered by this budget.

The following fail immediately, without retries: missing objects (404, a deployment error), permission errors (401/403), invalid configuration and integrity failures. The SDK's own CRC32C/MD5 check rejects corrupted or truncated downloads; the SHA-256 check rejects anything else.

**SDK note:** `google-cloud-storage` 3.x may also send a background bucket-metadata request (`storage.buckets.get`) to label its tracing spans. With only `objectViewer` that request gets a 403. The SDK ignores the 403 (debug log only), and it does not affect startup. Set `DISABLE_GCS_PYTHON_CLIENT_OTEL_BUCKET_METADATA=true` to turn the request off.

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

Each prediction logs its request ID, model version, duration and success or failure (standard `logging`); customer features are never logged.

### Test and regenerate figures

```bash
uv run pytest -q                                                  # 471 tests, no cloud access needed
uv run --locked --group notebook python docs/make_figures.py      # measured figures in docs/figures/
```

### Continuous delivery (Cloud Run)

`.github/workflows/cd.yml` releases to the private Cloud Run service `churn-api` (`us-east1`). It runs only when started by hand (**Actions → CD → Run workflow**) on `main`; everything after that is automatic:

1. Run the full test suite.
2. Build one `linux/amd64` image and smoke-test it locally with the synthetic model mounted read-only.
3. Authenticate with Workload Identity Federation as `churn-deploy-sa`. No service account keys are used.
4. Push that same image as `churn-api:<commit SHA>`, then check that the registry digest equals the pushed digest.
5. Record the current stable revision. If production traffic is not 100% on one named revision, stop.
6. Deploy a candidate revision **by digest** with 0% traffic and a temporary tag (`cand-<run id>-<attempt>`), using the pinned GCS model (`sha256-c80eefe58b25`). The candidate keeps the existing runtime service account and resources, including minimum instances = 0 (scale to zero). IAM is left unchanged and the service stays private.
7. Check that the tag points to exactly the new, ready revision. Then run the authenticated smoke test (`scripts/docker_smoke_test.py remote`) against the tag URL.
8. Move 100% of traffic to that revision, check the result, and smoke-test the main service URL. If anything after promotion fails, try to move traffic back to the recorded stable revision.
9. Always remove the temporary tag and confirm it is gone. Old revisions are never deleted.

**Rollback and tag cleanup are best-effort.** They run as later steps on the same runner. If the runner is terminated abruptly, the run is force-cancelled, the short-lived credentials expire, or GCP or GitHub fails, they may not run or finish. A failed rollback or cleanup is reported as `ROLLBACK FAILED` / `CLEANUP FAILED`, but a vanished runner reports nothing. After any failed or cancelled run, check the traffic state and recover by hand if needed (the stable revision is printed by the "Capture stable production revision" step and in the run summary):

```bash
gcloud run services describe churn-api --region us-east1 --format='yaml(status.traffic)'
gcloud run services update-traffic churn-api --region us-east1 --to-revisions <stable-revision>=100
gcloud run services update-traffic churn-api --region us-east1 --remove-tags cand-<run_id>-<attempt>
```

The smoke tests use short-lived Google-signed ID tokens. Each token is minted right before its test, through the same WIF identity. Its audience is the main service URL, also when calling the tag URL. The token reaches the script through an environment variable, never as a command-line argument.

## Engineering reliability

- **Leakage prevention:** scaler statistics and one-hot categories are learned inside the Pipeline from the training split only, and OOF evaluation refits the whole Pipeline per fold. A test with a shifted, holdout-only distribution checks that the fitted statistics exactly equal those of the training rows.
- **Training-serving consistency:** cleaning is the first Pipeline step (`FunctionTransformer(clean_features)`), so training and inference share one code path.
- **Deterministic training:** fixed seeds for the split, CV folds and forest, plus stable tie-breaking in Precision@K. Two runs produce identical predictions and metrics.
- **Serialization parity:** each training run reloads its saved artifact through the strict checksum path and fails if any prediction differs.
- **Metadata:** the `.json` sidecar records hyperparameters, split settings, the K rule, the 40 encoded feature names, holdout and OOF metrics, the dataset SHA-256 and row count, library versions, and the artifact identity (`artifact_sha256`, `model_version`, `created_at`, `git_commit`).
- **Notebook parity:** the package selects the same holdout rows as the analysis notebook and produces bit-identical holdout predictions.
- **471 automated tests:** evaluation 15, preprocessing 14, persistence and artifact integrity 54, training integration 6, API schemas 241 (mostly parametrized cases), API service/endpoints 23, GCS model source 56, remote smoke test 35 and Cloud Run traffic checks 27. The GCS tests use an in-memory fake client, plus the real SDK against a throwaway server on 127.0.0.1 with a fake retry clock. They need no credentials or network.

## Known limitations

- **Static data:** a single snapshot. Results do not establish prospective (future) prediction performance.
- **Scores are not calibrated probabilities:** risk scores are the RandomForest's `predict_proba` output and are used only to rank customers. Calibration was not evaluated, so a score of 0.83 does not mean an 83% chance of churning.
- **Ranking ≠ causal impact:** a high churn score does not mean outreach will retain the customer. Intervention effect, customer value and contact cost are not modeled.
- **Holdout was consulted during model selection:** the original notebook compared models on holdout results before selection was moved to out-of-fold evidence, so the holdout is not a completely untouched final test set.
- **Corrected Precision@K bug:** the original notebook reported holdout Precision@100 = 0.0 because an `(n, 1)` score array was ranked along the wrong axis. This was fixed in the refactor; metrics now reject non-1D input.
- **Unknown categories:** unseen values are one-hot encoded as all zeros. For single-indicator columns (`drop="if_binary"`, e.g. `gender`) they are indistinguishable from the dropped reference category.
- **Not jointly atomic:** the model and metadata files are each written atomically, but not together. A crash between the two writes can leave a model without metadata, or a new model next to old metadata; the strict loader detects both.
- **Trusted artifacts only:** joblib files are pickles and can execute code when loaded.
- **Checksum is not a signature:** the sidecar checksum alone detects corruption, partial copies and model/metadata mismatches, not deliberate tampering. Anyone who can replace the `.joblib` can also edit the `.json`. `CHURN_EXPECTED_SHA256` closes that gap only as far as the deployment configuration is better protected than the bucket. Whoever can change the service's environment variables can still point it at any model. A signature or HMAC with a separately held key would be needed for real authenticity.
- **GCS retrieval:** the model and sidecar are read as two separate objects, so an upload that is caught halfway fails verification and stops startup, rather than being retried. Startup time grows with the retry budget (see above). There is no local cache, so every cold start downloads the model again.
- **Artifact identity caveats:** `git_commit` does not record uncommitted changes; `model_version` depends on the exact bytes, so a different joblib/pickle or library version can change it for an equivalent model; the 12-character version is for display, compare `artifact_sha256` for identity.
- **API is an MVP:** one customer per request, no authentication, rate limiting, batching or monitoring beyond logs; restart the server to load a new model.

## Next steps (not implemented yet)

- Docker containerization

## Repository layout

```
├── data/                           # raw CSV (git-ignored)
├── docs/
│   ├── figures/                    # architecture diagram + measured result charts
│   └── make_figures.py             # regenerates the measured figures
├── models/                         # trained artifacts (*.joblib git-ignored)
├── notebooks/
│   ├── quickstart.ipynb            # Colab-ready end-to-end demo using the package
│   └── churn_analysis.ipynb        # EDA and model-selection record (Colab-ready, downloads data)
├── src/customer_churn_ml/          # preprocessing, evaluation, persistence, training, artifact_store (GCS)
│   └── api/                        # schemas.py, service.py, main.py (FastAPI)
└── tests/                          # 471 pytest tests
```
