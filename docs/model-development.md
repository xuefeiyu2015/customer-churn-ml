# Model development

[← README](../README.md) · [Architecture](architecture.md) · [API](api.md) · [Deployment](deployment.md) · [Reliability](reliability.md)

## Business problem

In a **hypothetical** business scenario (not a real client requirement), a retention team can contact **500 of 7,043 customers** (~7.1%). What matters is **putting the most likely churners at the top of the list**, not classifying every customer correctly. Evaluation therefore focuses on ranking:

- **Precision@K:** the share of actual churners among the K highest-ranked customers ("of the people we call, how many were really at risk?").
- **Lift@K:** Precision@K divided by the base churn rate ("how much better than calling K people at random?").
- **Average Precision (PR AUC):** the primary model-selection metric, because churn is the minority class (26.5%). **ROC AUC** is reported as a secondary metric.

K keeps the 500 / 7,043 ratio for each evaluation set: **K = 100** on the 1,409-customer holdout and **K = 400** on the 5,634 out-of-fold training predictions. Using K = 500 on the holdout would overstate the budget.

## Dataset

- **IBM Telco Customer Churn**, via [mlbookcamp-code](https://raw.githubusercontent.com/alexeygrigorev/mlbookcamp-code/master/chapter-03-churn-prediction/WA_Fn-UseC_-Telco-Customer-Churn.csv): 7,043 rows × 21 columns (`customerID`, **19 input features**, the `Churn` target).
- **Split:** stratified 80/20 train/holdout with `random_state=42` (5,634 / 1,409 customers).
- **Not redistributed:** the CSV is git-ignored. Put it at `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` and check its SHA-256: `88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a`. The mirror states no license terms, so check the original IBM sample-data terms before reusing the data.
- **TotalCharges rule:** 11 customers have a blank `TotalCharges`. All have `tenure == 0`, so the value becomes 0. A blank value with `tenure > 0` raises an error rather than being imputed silently.

> **Static benchmark.** The dataset has no feature observation cutoff and no prediction horizon, so this is **not** a validated "who will churn in the next 30 days" system.

## Holdout results

| Holdout metric (1,409 customers) | Result |
|---|---|
| **Precision@100** (churners among the 100 highest-risk customers) | **0.81** (vs. 0.265 at random) |
| **Lift@100** over random selection | **3.05×** |
| Average Precision (PR AUC) | 0.6588 |
| ROC AUC | 0.8441 |

<table>
<tr>
<td width="50%"><img src="figures/precision_at_100_vs_random.png" alt="Churners reached among 100 contacts: 81 with the model vs 26.5 expected at random"></td>
<td width="50%"><img src="figures/pr_curve_holdout.png" alt="Holdout precision-recall curve, AP 0.6588"></td>
</tr>
<tr>
<td><sub><b>Measured, holdout.</b> 81 of the 100 top-ranked customers churned, against 26.5 expected from random selection.</sub></td>
<td><sub><b>Measured, holdout.</b> Precision-recall curve of the final model. The dot marks the top-100 operating point.</sub></td>
</tr>
</table>

## Model selection

**Selected model:** `RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=20, class_weight=None, random_state=42, n_jobs=1)`. It was chosen in the [analysis notebook](../notebooks/churn_analysis.ipynb) by 5-fold stratified grid search on the training split. The candidates were a dummy baseline, logistic regression and random forest.

| Training split only | Logistic regression | **Random forest** |
|---|---|---|
| CV AP, mean of 5 folds (± std) | 0.6615 ± 0.0195 | **0.6638 ± 0.0202** |
| OOF AP, pooled | 0.6585 | **0.6601** |
| OOF Precision@400 | 0.7825 | **0.8025** |
| OOF Lift@400 | 2.95× | **3.02×** |

- **CV AP vs. OOF AP:** *mean fold-level CV AP* averages five per-fold scores. *Pooled OOF AP* is one AP over all 5,634 out-of-fold predictions. They measure slightly different things.
- **Why random forest:** the AP gap (~0.002) is far smaller than the fold-to-fold std (~0.02), so the random forest was preferred mainly for its higher Precision@400. Logistic regression remains a simpler, interpretable alternative.

<details>
<summary>Hyperparameter effects (from the analysis notebook, CV on the training split)</summary>

![Train vs validation average precision across hyperparameters](figures/hyperparameter_effects_ap.png)

Increasing `min_samples_leaf` closes the random forest's train/validation gap. Logistic regression barely changes across `C` and `class_weight`.
</details>

No feature-importance chart is included: the analysis did not study feature attributions, and impurity-based importances over one-hot features would be easy to misread.

## Train

```bash
uv sync --locked                    # runtime + dev dependencies
uv sync --locked --group notebook   # optional: Jupyter kernel + matplotlib
uv run python -m customer_churn_ml.training
```

| Argument | Default | Description |
|---|---|---|
| `--data` | `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` | Raw CSV path |
| `--model-out` | `models/churn_random_forest.joblib` | Model path (must end in `.joblib`); metadata is written next to it as `.json` |
| `--overwrite` | off | Replace existing artifacts (otherwise the run fails with `FileExistsError`) |
| `--no-oof` | off | Skip the 5-fold out-of-fold evaluation |

Default paths are resolved relative to the repository root. The command prints the holdout and OOF metrics as JSON. Training takes about 5 seconds.

## Predict from raw customer features (library use)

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

**Why persist the whole Pipeline?** Cleaning, encoding, scaling and the model are saved as one sklearn `Pipeline`, so inference takes the same raw customer rows as training and applies identical transformations. This avoids training-serving skew.

## Artifact identity and strict loading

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

`load_verified_model` reads the sidecar once and the model bytes once. It checks the checksum and `model_version` **before** unpickling, deserializes exactly the verified bytes, and returns the Pipeline together with the metadata snapshot used for the check. With `expected_sha256=...`, the sidecar must also match that independently configured checksum (used by the API in gcs mode). `load_model(path, verify=True)` delegates to it. It raises:

- `MissingChecksumError` when `artifact_sha256` is missing or malformed (e.g. a legacy artifact);
- `ArtifactIntegrityError` (the parent class) when the sidecar is not a JSON object, `model_version` is missing or inconsistent, or the checksum does not match;
- `FileNotFoundError` when the model or sidecar is missing, and `TypeError` when the file is not a sklearn `Pipeline`.

The expected checksum is never rewritten to match an unexpected file. Training reloads its own artifact through the strict path.

**Legacy artifacts** saved before checksums existed still load with `load_model(path)` (default `verify=False`) and `load_metadata(path)`, but the strict path rejects them. There is intentionally no tool that adds a checksum to an existing file; retrain (with `--overwrite` or a new `--model-out`) to give a model an identity.

## Reproducibility

- **Leakage prevention:** scaler statistics and one-hot categories are learned inside the Pipeline from the training split only, and OOF evaluation refits the whole Pipeline per fold. A test with a shifted, holdout-only distribution checks that the fitted statistics exactly equal those of the training rows.
- **Training-serving consistency:** cleaning is the first Pipeline step (`FunctionTransformer(clean_features)`), so training and inference share one code path.
- **Deterministic training:** fixed seeds for the split, CV folds and forest, plus stable tie-breaking in Precision@K. Two runs produce identical predictions and metrics.
- **Serialization parity:** each training run reloads its saved artifact through the strict checksum path and fails if any prediction differs.
- **Metadata:** the sidecar records hyperparameters, split settings, the K rule, the 40 encoded feature names, holdout and OOF metrics, the dataset SHA-256 and row count, library versions, and the artifact identity fields above.
- **Notebook parity:** the package selects the same holdout rows as the analysis notebook and produces bit-identical holdout predictions.
- **Corrected Precision@K bug:** the original notebook reported holdout Precision@100 = 0.0 because an `(n, 1)` score array was ranked along the wrong axis. The refactor fixed it, and the metrics now reject non-1D input.

## Notebooks and figures

- [Quickstart](https://colab.research.google.com/github/xuefeiyu2015/customer-churn-ml/blob/main/notebooks/quickstart.ipynb) ([source](../notebooks/quickstart.ipynb)): clones the repo, installs locked dependencies with uv, downloads and checksum-verifies the dataset, trains, shows the metrics and scores raw customers. All model code runs from the package.
- [Analysis notebook](https://colab.research.google.com/github/xuefeiyu2015/customer-churn-ml/blob/main/notebooks/churn_analysis.ipynb) ([source](../notebooks/churn_analysis.ipynb)): the full EDA and model-selection workflow. It downloads the dataset with `wget` into `data/` (checksum-verified) if missing, then runs top to bottom with pandas, NumPy, matplotlib and scikit-learn (about 2 minutes).

Regenerate the measured figures (trains into a temporary directory, same split and seed):

```bash
uv run --locked --group notebook python docs/make_figures.py
```
