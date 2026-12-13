# Architecture

[← README](../README.md) · [Model development](model-development.md) · [API](api.md) · [Deployment](deployment.md) · [Reliability](reliability.md)

The system has three parts that meet only at well-defined artifacts:

1. **Offline training** produces a versioned model artifact: a sklearn Pipeline `.joblib` plus a JSON sidecar.
2. **Continuous delivery** (GitHub Actions) builds, tests and deploys the *service image*. It never trains, uploads or selects a model. The model is pinned in the workflow by GCS URI and SHA-256.
3. **The runtime service** (Cloud Run) downloads and verifies the pinned model once at startup, then serves predictions from memory.

## Runtime data flow

```mermaid
flowchart LR
  CALLER["Caller with roles/run.invoker<br/>(Google-signed ID token)"] -->|"HTTPS + Authorization header"| IAM{"Cloud Run IAM check<br/>(outside the container)"}
  IAM -->|"authorized"| API["FastAPI app<br/>Pydantic validation"]
  API --> SVC["ChurnInferenceService<br/>Pipeline in memory"]
  SVC -->|"churn_risk_score, model_version, request_id"| CALLER
  GCS[("GCS model bucket")] -.->|"once per application process, at startup<br/>(runtime service account, bucket-scoped read)"| SVC
```

- **Authentication is done by Cloud Run IAM, not by the application.** The service is private: Cloud Run rejects requests without a valid ID token from an identity holding `roles/run.invoker` before they reach the container. The FastAPI app itself has no authentication, so a locally run container accepts any request.
- **GCS is not on the request path.** Each application process downloads the model once at startup. A new model needs a new pinned URI and checksum and a new revision.

## Startup sequence (gcs mode)

```mermaid
sequenceDiagram
  participant CR as Cloud Run
  participant App as FastAPI lifespan
  participant GCS as Cloud Storage
  CR->>App: start container (env: CHURN_MODEL_SOURCE=gcs, URI, EXPECTED_SHA256)
  App->>App: validate configuration (no network yet)
  App->>GCS: download .joblib and .json into a temp dir (bounded SDK retries)
  App->>App: sidecar artifact_sha256 == CHURN_EXPECTED_SHA256?<br/>model_version consistent? bytes hash to it?
  alt all checks pass
    App->>App: joblib.load(verified bytes), delete temp dir
    App-->>CR: listening on :8000, /ready → 200 with model_version
  else any failure
    App->>App: delete temp dir, log error type (no secrets)
    App-->>CR: startup fails → revision never becomes ready
  end
```

This failure path was observed on Cloud Run: a revision configured with a wrong trusted checksum never became healthy (see [deployment.md](deployment.md#observed-deployment-evidence)).

## Delivery control flow

```mermaid
flowchart LR
  DEV["Maintainer<br/>(Run workflow on main)"] --> TEST["Job: test<br/>uv sync --locked · pytest"]
  TEST --> BUILD["Job: release<br/>build linux/amd64 image once<br/>local smoke test (synthetic model)"]
  BUILD -->|"GitHub OIDC → WIF"| AUTH["Deploy service account<br/>(short-lived credentials)"]
  AUTH --> PUSH["Push to Artifact Registry<br/>check registry digest = pushed digest"]
  PUSH --> CAND["Deploy candidate by digest<br/>0% traffic + tag"]
  CAND --> GATE{"Candidate smoke test<br/>(ID token, tag URL)"}
  GATE -->|pass| PROMOTE["Promote 100% → final smoke test"]
  GATE -->|fail| REJECT["Reject: no promotion"]
```

The full step order, the promotion gate and the rollback rules are in [deployment.md](deployment.md#continuous-delivery-workflow).

## Identities

| Identity | Used by | Relevant grants (resource-level bindings checked read-only; inherited permissions not audited) |
|---|---|---|
| GitHub OIDC token | `cd.yml` release job only (`id-token: write`) | Exchanged through a WIF provider restricted to this repository, `main` and `workflow_dispatch` |
| Deploy service account (`churn-deploy-sa`) | CD: push, deploy, traffic changes, smoke-test ID tokens | `roles/run.developer` and `roles/run.invoker` on the service, Artifact Registry writer on the image repository, `serviceAccountUser` on the runtime account |
| Runtime service account (`churn-api-sa`) | The running container (Application Default Credentials) | Bucket-scoped read access to model artifacts (`roles/storage.objectViewer` on the model bucket) |

No service account keys exist in the repository, the image or the workflow. The CD workflow never changes IAM, so the service stays private.

## Package modules

| Module | Responsibility | Used in |
|---|---|---|
| `preprocessing.py` | `clean_features`: raw CSV-style rows → validated features (normalization, TotalCharges rule, Yes/No → 1/0; drops `customerID`/`Churn`). `prepare_target`: target → 0/1. `build_preprocessor`: one-hot + scaling `ColumnTransformer` (40 features). | Training and inference |
| `evaluation.py` | Pure metrics: `compute_k`, `precision_at_k`, `lift_at_k`, `positive_class_proba`, `compute_metrics`. Non-1D scores are rejected. | Training |
| `persistence.py` | `save_model`, `load_model`, `load_verified_model`, `verify_artifact`, `load_metadata`: joblib artifact plus JSON sidecar with SHA-256 and content-based `model_version`, overwrite protection and strict integrity checks (optionally pinned to a trusted checksum). | Training and inference |
| `artifact_store.py` | Downloads a model and its sidecar from GCS into a temporary directory (official SDK, Application Default Credentials, bounded retries). Retrieval only; verification stays in `persistence.py`. | Inference API |
| `training.py` | Load → split → fit → evaluate → save → reload and verify; command-line entry point. | Training |
| `api/schemas.py` | Pydantic v2 `ChurnPredictionRequest` / `ChurnPredictionResponse` and the explicit API → model field mapping. Validation only. | Inference API |
| `api/service.py` | `ChurnInferenceService`: holds the verified Pipeline in memory and scores one request. | Inference API |
| `api/main.py` | FastAPI app (`create_app`, `app`): resolves the model source (local or GCS), loads the model at startup, serves `/predict`, `/health`, `/ready`, `/model_version`. | Inference API |

Supporting scripts: `scripts/docker_smoke_test.py` (local and authenticated remote smoke tests) and `scripts/cloud_run_traffic.py` (checks traffic, tag and revision state from `gcloud ... --format=json`).

## Package-level training and inference flow

![Package-level training and inference flow](figures/architecture.svg)

<sub>*Illustrative diagram of the package (training run, persisted Pipeline, library inference). It is hand-drawn, not generated by `make_figures.py`.*</sub>
