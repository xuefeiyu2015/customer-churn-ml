# Reliability and limitations

[← README](../README.md) · [Architecture](architecture.md) · [Model development](model-development.md) · [API](api.md) · [Deployment](deployment.md)

## Automated tests

`uv run pytest -q` runs **475 tests**, many of them parametrized cases. They need no credentials and no network.

| Test file | Tests | Covers |
|---|---|---|
| `test_api_schemas.py` | 241 | Strict request/response validation (mostly parametrized) |
| `test_gcs_model_source.py` | 56 | Model source configuration, GCS download, verification, retries with the real SDK against a local server |
| `test_persistence.py` | 54 | Artifact identity, checksums, strict loading, legacy artifacts |
| `test_remote_smoke.py` | 35 | Remote smoke-test mode: token handling and redaction, redirects, invalid responses |
| `test_api.py` | 27 | Endpoints, startup verification, environment isolation, error handling |
| `test_cloud_run_traffic.py` | 27 | Traffic, tag, revision and minimum-instance checks on Cloud Run JSON |
| `test_evaluation.py` | 15 | Ranking metrics |
| `test_preprocessing.py` | 14 | Cleaning rules and preprocessing |
| `test_training.py` | 6 | End-to-end training, train/holdout separation, determinism, save/load parity, preprocessing fitted on training rows only |

The GCS tests use an in-memory fake client, plus the real `google-cloud-storage` SDK against a throwaway HTTP server on 127.0.0.1 with a fake retry clock. A shared fixture (`tests/conftest.py`) clears `CHURN_MODEL_*` and `CHURN_EXPECTED_SHA256` before every test, so the parent environment cannot change the result.

## Reliability engineering

- **Verify before deserialization:** the checksum and `model_version` are checked before `joblib.load`. In gcs mode they must also match the independently configured `CHURN_EXPECTED_SHA256`. There is no fallback to unverified loading or to another model source.
- **Fail closed at startup:** a misconfigured or unverifiable model stops the process, so Cloud Run never marks the revision ready.
- **Bounded retries:** transient GCS errors are retried with full-jitter backoff within a 30 s retry budget per object (not a strict end-to-end deadline); permanent errors (403/404) fail fast. Details: [api.md](api.md#retries-and-timeouts).
- **Same image from test to production:** built once, tested locally, published, then deployed by verified digest. Details: [deployment.md](deployment.md#continuous-delivery-workflow).
- **Candidate gate:** zero-traffic candidate, authenticated smoke test, then promotion with traffic verification. Best-effort rollback and tag cleanup.
- **No secrets in logs:** customer features are never logged. Validation errors don't echo inputs. Bearer tokens are redacted from smoke-test output.

## Incidents and investigations

| Issue | Diagnosis | Resolution |
|---|---|---|
| Wrong trusted checksum on Cloud Run (deliberate manual test) | A revision with a wrong `CHURN_EXPECTED_SHA256` never became healthy (`HealthCheckContainerError`) | Expected fail-closed behaviour, confirmed; production traffic stayed on the stable revision |
| First CD run failed in the test job (1 of 475 tests) | The workflow-level `CHURN_EXPECTED_SHA256` leaked into pytest, so the synthetic test model was checked against the production checksum and correctly rejected | The pinned model configuration is now limited to the deploy step. A suite-wide fixture isolates model environment variables. Regression tests cover both. |
| Intermittent CI failure in `test_sdk_does_not_retry_permanent_errors[404-NotFound]` | The SDK (3.18) starts a background bucket-metadata thread per client that uses api_core retry. The test's fake clock patches that retry code for the whole process, so a leftover thread's backoff sleep was counted as a download retry. Reproduced deterministically by controlling thread scheduling. | The test fixture disables the background request (production already does), and the local server fails a test that receives any unexpected request. The production retry policy and the retry assertions are unchanged. |

## Known limitations

**Machine learning**
- **Static data:** a single snapshot. Results do not establish prospective (future) prediction performance.
- **Holdout was consulted during model selection:** the original notebook compared models on holdout results before selection moved to out-of-fold evidence. The holdout is not a fully untouched final test set.
- **Scores are not calibrated probabilities:** risk scores are the random forest's `predict_proba` output and are used only for ranking. Calibration was not evaluated, so a score of 0.83 does not mean an 83% chance of churning.
- **Ranking ≠ causal impact:** a high churn score does not mean outreach will retain the customer. Intervention effect, customer value and contact cost are not modeled, and no business ROI is shown.
- **Dataset licensing:** the public mirror states no license terms.
- **Unknown categories:** unseen values are one-hot encoded as all zeros. For single-indicator columns (`drop="if_binary"`, e.g. `gender`) they can't be told apart from the dropped reference category.

**Artifacts and integrity**
- **Trusted artifacts only:** joblib files are pickles and can execute code when loaded.
- **Checksum is not a signature:** the sidecar checksum detects corruption, partial copies and model/metadata mismatches, not deliberate tampering. Anyone who can replace the `.joblib` can also edit the `.json`. `CHURN_EXPECTED_SHA256` closes that gap only as far as the deployment configuration is better protected than the bucket. Anyone who can change the service's environment variables can still point it at any model. Real authenticity would need a signature or HMAC with a separately held key.
- **Not jointly atomic:** the model and metadata files are each written atomically, but not together. A crash between the two writes can leave a model without metadata, or a new model next to old metadata. The strict loader detects both.
- **Artifact identity caveats:**
  - `git_commit` does not record uncommitted changes.
  - `model_version` depends on the exact bytes, so a different joblib, pickle or library version can change it for an equivalent model.
  - The 12-character version is for display; compare `artifact_sha256` for identity.

**Serving and operations**
- **Cold-start model retrieval:** there is no local cache, so every new application process (e.g. each new Cloud Run instance) downloads the model and sidecar from GCS. Startup time grows with the retry budget. An upload caught halfway fails verification and stops startup rather than being retried.
- **No systematic load testing:** there are no latency or throughput benchmarks. The 128 s CD duration is a single observation.
- **Monitoring:** logs only. There are no metrics dashboards, alerting or drift detection.
- **No application-level authentication or rate limiting.** Access control relies on Cloud Run IAM. A locally run server is open.
- **MVP API:** one customer per request, no batching. Restart (a new revision) to load a new model.
- **Rollback after promotion is not live-tested.** It is implemented and best-effort; the pre-promotion rejection path is observed.
- **Private API, not a public production application.** There is no public demo endpoint.
