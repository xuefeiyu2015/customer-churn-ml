# Customer Churn Risk Ranking — End-to-End ML System

[![CI](https://github.com/xuefeiyu2015/customer-churn-ml/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/xuefeiyu2015/customer-churn-ml/actions/workflows/ci.yml)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Pydantic%20v2-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-container-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![Google Cloud Run](https://img.shields.io/badge/Cloud%20Run-private%20service-4285F4?logo=googlecloud&logoColor=white)](docs/deployment.md)

An end-to-end ML inference system that **ranks telecom customers by churn risk** for a retention team that can contact only **500 of 7,043 customers** (a hypothetical business constraint, not a real client requirement). A tested scikit-learn Pipeline is served by a FastAPI app on a **private Google Cloud Run** service. A manually triggered **continuous delivery** workflow checks each release candidate before it gets any production traffic.

## Key outcomes

| Machine learning (static benchmark) | Engineering (implemented and tested) |
|---|---|
| **Precision@100 = 0.81** on a 1,409-customer holdout (vs. 0.265 at random) | One persisted sklearn Pipeline shared by training and inference |
| **Lift@100 = 3.05×** over random outreach | SHA-256 artifact check **before** deserialization, against an independently configured trusted checksum |
| Average Precision 0.6588 · ROC AUC 0.8441 | Strict Pydantic request/response schemas, FastAPI, Docker |
| Out-of-fold (OOF) Precision@400 = 0.8025 · OOF AP 0.6601 (training split) | **475 automated tests** (many parametrized), GitHub Actions CI |
| Random forest chosen mainly for top-K ranking | Keyless deploys via Workload Identity Federation (WIF); zero-traffic candidate checks before promotion |

**Observed on Cloud Run** ([details](#verified-deployment-and-release-safety)):
- One successful CD run promoted a candidate to 100% traffic. Authenticated `/ready` returned 200 with the pinned model version.
- One controlled failure-injection run rejected a candidate before promotion. The final traffic state still showed 100% on the stable revision.

## Demo and quickstart

- **Colab, package pipeline:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuefeiyu2015/customer-churn-ml/blob/main/notebooks/quickstart.ipynb) installs locked dependencies, downloads and checksum-verifies the data, trains and scores customers.
- **Colab, analysis notebook (EDA and model selection):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xuefeiyu2015/customer-churn-ml/blob/main/notebooks/churn_analysis.ipynb) · [view on GitHub](notebooks/churn_analysis.ipynb)
- **The Cloud Run API is private.** Only identities granted `roles/run.invoker` can call it, so there is no public demo endpoint. Run the API locally instead ([below](#local-setup)).

## System architecture

Solid arrows are the **runtime data flow**; dotted arrows are the **delivery control flow**. GCS is read **once per application process, at startup**, never per prediction.

```mermaid
flowchart LR
  subgraph OFF["Offline training (local or Colab)"]
    CSV[("Telco CSV<br/>7,043 customers")] --> TR["training.py<br/>split · fit · evaluate"]
    TR --> ART["Pipeline .joblib<br/>+ JSON sidecar<br/>(artifact_sha256, model_version)"]
  end
  ART -->|"manual upload,<br/>versioned path"| GCS[("Cloud Storage<br/>model bucket")]

  subgraph GHA["GitHub Actions"]
    REPO["GitHub repo"] -.-> CI["CI on push/PR<br/>tests · Docker build · smoke test"]
    REPO -.-> CD["CD on manual dispatch (main)<br/>tests · build · local smoke test"]
  end
  CD -.->|"OIDC token → WIF"| DSA["Deploy service account<br/>(no keys)"]
  CD -.->|"push tested image"| AR[("Artifact Registry")]
  DSA -.->|"deploy candidate by digest,<br/>smoke test, promote traffic"| RUN

  subgraph CR["Cloud Run service (private, IAM-authenticated)"]
    RUN["Revision: FastAPI + Pipeline in memory<br/>runs as runtime service account"]
  end
  AR -.->|"image by digest"| RUN
  GCS -->|"once per process at startup:<br/>download model + sidecar,<br/>verify SHA-256, then joblib.load"| RUN
  CALLER["Caller with roles/run.invoker<br/>+ Google-signed ID token"] -->|"POST /predict"| RUN
```

Component details, identities and the startup sequence are in [docs/architecture.md](docs/architecture.md).

## Business problem and ML evaluation

In this hypothetical scenario the team can contact about 7.1% of customers (500 / 7,043), so the goal is to **put the likeliest churners at the top of the list**, not to classify everyone. Evaluation uses ranking metrics: **Precision@K**, **Lift@K**, and **Average Precision** for model selection (26.5% churn base rate). K keeps the 500 / 7,043 ratio: **K = 100** on the holdout and **K = 400** on OOF predictions.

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

The candidates were a dummy baseline, logistic regression and a random forest, compared by 5-fold grid search on the training split. The forest's AP advantage (~0.002) is far smaller than the fold-to-fold standard deviation (~0.02). It was chosen mainly for its higher OOF Precision@400 (0.8025 vs. 0.7825); logistic regression remains a simpler alternative. Full comparison, dataset rules and figures: [docs/model-development.md](docs/model-development.md).

## Engineering highlights and design decisions

- **One Pipeline for training and serving.** Cleaning, encoding, scaling and the model are saved as one sklearn `Pipeline`, so the API scores raw customer fields with the training code path. Leakage tests check that preprocessing statistics are learned from the training split only.
- **Verify before unpickling.** `load_verified_model` hashes the exact bytes and checks the sidecar's `artifact_sha256` and `model_version` before `joblib.load`. In Cloud Run, the expected checksum comes from deployment configuration (`CHURN_EXPECTED_SHA256`), not from the bucket. There is no fallback to unverified loading.
- **Strict API contract.** Pydantic v2 rejects extra fields, unknown categories, numeric strings, booleans, NaN and ±Infinity. 422 errors don't echo submitted values, and customer features are never logged.
- **Bounded cloud retries.** The model download uses the official SDK. Transient errors are retried with full-jitter exponential backoff within a 30 s retry budget per object (not a strict end-to-end download deadline); 403/404 fail fast.
- **Least-privilege identities.** GitHub Actions authenticates through WIF as a *deploy* service account, with no stored keys. The service runs as a separate *runtime* service account, granted bucket-scoped read access (`roles/storage.objectViewer`) to the model artifacts.
- **Release safety.** Each release builds one image, tests it locally, pushes it, and deploys it **by digest** as a zero-traffic tagged candidate. An authenticated smoke test checks the candidate before promotion. Rollback after a failure and temporary-tag cleanup are best-effort.

## Verified deployment and release safety

```mermaid
flowchart LR
  S["Record stable revision<br/>(must hold 100% traffic)"] --> D["Deploy candidate by digest<br/>0% traffic + temporary tag"]
  D --> V["Verify the tag points to the new, ready revision"]
  V --> T{"Authenticated smoke test<br/>on candidate tag URL"}
  T -->|pass| P["Promote candidate to 100%"]
  T -->|fail| X["Reject: promotion skipped,<br/>stable keeps 100%"]
  P --> F{"Smoke test on service URL"}
  F -->|pass| OK["Release complete"]
  F -->|fail| RB["Best-effort rollback<br/>to recorded stable revision"]
  OK & X & RB --> C["Best-effort: remove temporary tag,<br/>verify removal"]
```

| Evidence | Observed result |
|---|---|
| [Successful CD run](https://github.com/xuefeiyu2015/customer-churn-ml/actions/runs/48935452449) | Workflow took 128 s (one observation, not a benchmark). Revision `churn-api-ci-48935452449-1` received 100% of traffic. Authenticated `/ready` returned 200 with model `sha256-c80eefe58b25`. |
| [Failure-injection run](https://github.com/xuefeiyu2015/customer-churn-ml/actions/runs/49062529856) | Candidate `churn-api-ci-49062529856-1` started; `/health` and `/ready` returned 200. The smoke test was told to expect a wrong model version and failed with `FAIL GET /ready model_version == sha256-000000000000 (got 'sha256-c80eefe58b25')`. Promotion was skipped and the tag was removed. In the final traffic state checked after the run, the stable revision had 100% of traffic, and a post-run authenticated production `/ready` returned 200. |
| Incorrect trusted checksum (manual test revision) | Cloud Run refused to start the revision (`HealthCheckContainerError`); production traffic was unaffected. |

Continuous availability during these runs was not measured. The automatic **rollback after promotion is implemented but not yet exercised live**. Workflow, identities, recovery commands and run history: [docs/deployment.md](docs/deployment.md).

## Local setup

Python 3.13 and [uv](https://docs.astral.sh/uv/). Download the dataset into `data/` (instructions in [docs/model-development.md](docs/model-development.md#dataset)).

```bash
uv sync --locked                                          # runtime + dev dependencies
uv run python -m customer_churn_ml.training               # train → models/churn_random_forest.joblib + .json
uv run pytest -q                                          # 475 tests, no cloud access or credentials needed
```

Start the API (blocks the terminal; stop with Ctrl+C):

```bash
uv run uvicorn customer_churn_ml.api.main:app             # http://127.0.0.1:8000 (Swagger UI at /docs)
```

**Docker** (the image contains no model; mount one read-only):

```bash
docker build -t churn-api .
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/models:/app/models:ro" churn-api
```

Locally, the API has **no application-level authentication**. On Cloud Run, access is enforced by Cloud Run IAM in front of the container. Endpoints, schemas, an example request and the GCS configuration are in [docs/api.md](docs/api.md).

## Known limitations

- **Static benchmark:** one historical snapshot with no prediction horizon, so there is no prospective churn validation.
- **Holdout reused:** it was consulted during model selection, so it is not an untouched final test set.
- **Uncalibrated scores:** risk scores are for ranking only, not churn probabilities.
- **No causal claim:** a high score does not mean outreach will retain the customer, and no business ROI is shown.
- **Dataset license unclear:** the public mirror states no terms.
- **Trusted artifacts only:** joblib is pickle-based. The checksum detects corruption and mismatches but is **not a digital signature**.
- **Cold starts download the model** from GCS. There has been no systematic load testing.
- **Operations:** no monitoring beyond logs, no application-level authentication or rate limiting. Post-promotion rollback has not been live-tested. The API is a private service, not a public production application.

Full list with details: [docs/reliability.md](docs/reliability.md#known-limitations).

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Components, modules, runtime vs. delivery flows, identities, startup sequence |
| [docs/model-development.md](docs/model-development.md) | Dataset, metrics, model selection, training CLI, artifact identity, reproducibility |
| [docs/api.md](docs/api.md) | Request/response schemas, endpoints, model source configuration, GCS retries |
| [docs/deployment.md](docs/deployment.md) | Docker, CI, CD workflow, WIF and service accounts, recovery commands, deployment evidence |
| [docs/reliability.md](docs/reliability.md) | Test suite, reliability engineering, incidents investigated, limitations |

## Repository structure

```
├── .github/workflows/
│   ├── ci.yml                    # tests + Docker build + container smoke test (push / PR)
│   └── cd.yml                    # manual continuous delivery to Cloud Run
├── Dockerfile                    # python:3.13-slim + uv; serves the API on port 8000
├── docs/                         # technical documentation, figures, make_figures.py
├── notebooks/
│   ├── quickstart.ipynb          # Colab-ready end-to-end demo using the package
│   └── churn_analysis.ipynb      # EDA and model-selection record
├── scripts/
│   ├── docker_smoke_test.py      # local container and authenticated remote smoke tests
│   └── cloud_run_traffic.py      # checks Cloud Run traffic state from gcloud JSON
├── src/customer_churn_ml/        # preprocessing, evaluation, persistence, training, artifact_store
│   └── api/                      # schemas.py, service.py, main.py (FastAPI)
└── tests/                        # 475 pytest tests
```

`data/` (raw CSV) and `models/` (trained artifacts) are created locally and git-ignored.
