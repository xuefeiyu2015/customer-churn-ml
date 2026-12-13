# Deployment and release safety

[← README](../README.md) · [Architecture](architecture.md) · [Model development](model-development.md) · [API](api.md) · [Reliability](reliability.md)

The service runs on a private Google Cloud Run service (`churn-api`, `us-east1`). Releases use **continuous delivery**: a maintainer starts the workflow by hand, and from there every check, the promotion and the cleanup run automatically. Nothing deploys on push.

## Docker image

[`Dockerfile`](../Dockerfile): `python:3.13-slim` with uv 0.11.16, `uv sync --locked --no-dev`, and `uvicorn` on port 8000.

- The image contains **no model**. Locally, mount one read-only; on Cloud Run, the app downloads the pinned model from GCS (see [api.md](api.md#loading-the-model-from-google-cloud-storage)).
- Credentials and generated WIF credential files (`gha-creds-*.json`) are excluded by `.dockerignore` and `.gitignore`.
- The container runs as the base image's default user. No non-root user is configured.

```bash
docker build -t churn-api .
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/models:/app/models:ro" churn-api
```

## Continuous integration (`ci.yml`)

Runs on every push and pull request:

1. `uv sync --locked`, then the full pytest suite.
2. Build the Docker image.
3. Create a **synthetic** model with the production `save_model`, outside the checkout so it can never be committed.
4. Start the container with that model mounted read-only and run `scripts/docker_smoke_test.py check`:
   - `/health` and `/ready` return 200;
   - `/ready` and `/model_version` report the expected version;
   - `/predict` returns a finite score in [0, 1] with a request ID;
   - a negative tenure is rejected with 422.

## Continuous delivery workflow

[`.github/workflows/cd.yml`](../.github/workflows/cd.yml) runs only on `workflow_dispatch` and rejects any ref other than `main`.

**Workflow safeguards:**
- Default permission is `contents: read`; only the release job gets `id-token: write`.
- A concurrency group per service with `cancel-in-progress: false` stops two releases from overlapping.
- Jobs and long steps have timeouts.
- Third-party actions are pinned to commit SHAs.

**Test job:** `uv sync --locked` and the full test suite.

**Release job** (one runner):

1. **Build once:** one `linux/amd64` image, before any cloud credentials exist.
2. **Local smoke test:** run the container read-only with a synthetic model, then remove it.
3. **Authenticate:** GitHub OIDC → Workload Identity Federation → deploy service account. No stored keys.
4. **Publish the tested image:**
   - Tag it `churn-api:<commit SHA>` and confirm the image ID is still the tested one.
   - Push it, then check that the registry digest equals the digest the push reported.
5. **Record the stable revision.** Stop if production traffic is not 100% on one named revision.
6. **Deploy the candidate by digest** with `--no-traffic` and a temporary tag `cand-<run id>-<attempt>`.
   - The revision is named `churn-api-ci-<run id>-<attempt>`.
   - The pinned model URI and SHA-256 are set only on this step, never at workflow level, so they can't leak into tests.
   - The runtime service account and resources are kept: 1 CPU, 1 GiB, concurrency 80, minimum 0 and maximum 1 instances per revision.
   - The workflow passes no `--allow-unauthenticated` flag, so IAM stays unchanged and the service stays private.
7. **Verify the candidate.** It must be the latest created *and* ready revision, the tag must point to exactly that revision with 0% traffic, and production must be unchanged.
8. **Candidate smoke test:** `docker_smoke_test.py remote` against the tag URL with a fresh ID token. It checks the explicit expected model version and the full set of endpoint checks.
9. **Promote** to 100%, verify the traffic state, then run a final authenticated smoke test against the service URL.
10. **Failure handling:**
    - Diagnostics on any failure.
    - **Best-effort rollback** to the recorded stable revision if promotion was attempted and the final smoke test did not pass.
    - **Always attempt** (best-effort) to remove the temporary tag, and verify its removal. Revisions are never deleted.
11. **Release summary:** commit, image digest, model version, stable and candidate revisions, promotion outcome.

### ID tokens for smoke tests

Each smoke test gets a short-lived, Google-signed ID token, minted just before use with `google-github-actions/auth` (`token_format: id_token`) through the same WIF identity.
- **Audience:** the canonical service URL, also when calling the candidate's tag URL.
- **Handling:** the token is masked in logs and reaches the script only through an environment variable, never as a command-line argument.
- **In the script:** it is sent only over HTTPS (or to loopback), redirects are not followed, and it is redacted from all PASS and FAIL output.

### Rollback and cleanup are best-effort

They run as later steps on the same runner. They may not run or finish if the runner is terminated abruptly, the run is force-cancelled, the short-lived credentials expire, or GCP or GitHub fails. A failed rollback or cleanup is reported as `ROLLBACK FAILED` / `CLEANUP FAILED`, but a vanished runner reports nothing.

After any failed or cancelled run, check the traffic state and recover by hand if needed. The stable revision is printed by the "Capture stable production revision" step and in the run summary.

```bash
gcloud run services describe churn-api --region us-east1 --format='yaml(status.traffic)'
gcloud run services update-traffic churn-api --region us-east1 --to-revisions <stable-revision>=100
gcloud run services update-traffic churn-api --region us-east1 --remove-tags cand-<run_id>-<attempt>
```

### Controlled failure injection

The manual input `inject_candidate_smoke_failure` (boolean, default `false`) tests the promotion gate. The candidate is deployed normally, with the correct model and checksum. Only the candidate smoke test's *expectation* changes: it expects the well-formed but wrong version `sha256-000000000000`.

Three independent barriers prevent promotion:
1. The step always exits 1 when injecting, even if the script unexpectedly passes.
2. Later steps are skipped after a failure (default `success()`).
3. The promote step also has `if: success() && !inputs.inject_candidate_smoke_failure`.

The step also reports whether the failure had the injected cause (`::notice::`) or a different one (`::error::`).

## Identities and permissions

| Identity | Relevant grants (resource-level bindings checked read-only; inherited permissions not audited) |
|---|---|
| WIF provider | Accepts only this repository, `main`, and `workflow_dispatch` |
| Deploy service account | `roles/run.developer` and `roles/run.invoker` on the service; Artifact Registry writer on the image repository; `serviceAccountUser` on the runtime account |
| Runtime service account | Bucket-scoped read access to model artifacts (`roles/storage.objectViewer` on the model bucket) |

The CD workflow never modifies IAM.

## Observed deployment evidence

| Run | What was observed |
|---|---|
| [CD run 48935452449](https://github.com/xuefeiyu2015/customer-churn-ml/actions/runs/48935452449) (success, commit `ff98bc7`) | Workflow took **128 s** (one observation, not a benchmark or average). Revision `churn-api-ci-48935452449-1` received 100% of traffic. Authenticated `/ready` returned 200 with model `sha256-c80eefe58b25`. |
| [CD run 49062529856](https://github.com/xuefeiyu2015/customer-churn-ml/actions/runs/49062529856) (failure injection, commit `3767cf9`) | See below. |
| Manual revision `churn-api-bad-checksum` | Configured with a wrong `CHURN_EXPECTED_SHA256`. The container failed to start (`HealthCheckContainerError`) and the revision never served traffic. |

Failure-injection run (49062529856), all observed:
- Candidate `churn-api-ci-49062529856-1` deployed and started. The candidate smoke test logged `PASS GET /health -> 200` and `PASS GET /ready -> 200`, then `FAIL GET /ready model_version == sha256-000000000000 (got 'sha256-c80eefe58b25')` and `injected failure observed as expected`.
- The smoke step failed (exit 1).
- **Promote**, the production smoke test and **rollback** were skipped. Diagnostics and **Remove candidate tag** succeeded. The workflow concluded `failure`.
- Final Cloud Run traffic state, checked after the run: 100% of traffic on `churn-api-ci-48935452449-1`, no traffic entry or tag for the rejected candidate. A post-run authenticated production `/ready` returned 200. Availability *during* the run was not continuously monitored.

Not measured or not yet exercised:
- Continuous availability during these runs.
- Automatic **rollback after a post-promotion failure**. It is implemented and its conditions are reviewed, but it has never run live.
