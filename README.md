# Customer Churn Prediction System

An end-to-end machine-learning service for identifying telecommunications customers likely to discontinue service. It includes reproducible data inspection and training, a FastAPI prediction service, pytest coverage, a Docker image definition, and a GitHub Actions workflow that validates pull requests and publishes successful `main` builds to GitHub Container Registry (GHCR).

## Problem and Dataset

The examiner-provided archive supplied `customer_churn.csv` (1,500 rows, 13 columns) and `unseen_customers.csv` (20 rows, 12 columns). The training target is `churn`, with 1,025 `Not Churn` and 475 `Churn` examples. The `customer_id` column is excluded from all model features and from generated prediction/report outputs.

The training data contains missing tenure (22), monthly charges (30), total charges (52), internet service (219), and payment method (30). There are no duplicate rows. Inspection also found six negative tenure values and seven each of negative monthly and total charges. The pipeline marks invalid numeric values missing before imputation. IQR outliers are reported but retained because valid high usage or charges may be predictive.

## Preprocessing and Features

`CustomerDataCleaner` converts non-numeric and logically invalid values to missing, strips/canonicalizes categorical labels, and maps blank or unrecognized categories to `Unknown`. `ColumnTransformer` imputes numeric columns with training-split medians and categorical columns with the most frequent category; it scales numeric values and one-hot encodes categories with unknown-category handling. The full fitted preprocessing/model pipeline is serialized together, so inference uses identical transformations. The holdout data is never used to fit imputers, encoders, or scalers.

Engineered features are created without using the target:

- `tenure_category`: New (0-6 months), Short-Term (7-24), Medium-Term (25-48), Long-Term (over 48); missing tenure becomes `Unknown`.
- `average_monthly_spending_inr`: total charges divided by tenure; zero tenure safely maps to 0 and missing inputs remain imputable.
- `service_usage_count`: count of subscribed internet, phone, tech support, and streaming services.
- `high_support_calls`: 1 for at least 3 support calls in 90 days.
- `frequent_late_payments`: 1 for at least 2 late payments in 6 months.
- `month_to_month_contract`: 1 for month-to-month contracts.
- `loyal_customer`: 1 for tenure of at least 24 months and a one- or two-year contract.

## Models and Evaluation

The training script makes a fixed-seed, stratified 80/20 split and compares Logistic Regression, Random Forest, and Gradient Boosting. Class weighting is used for Logistic Regression and Random Forest. Selection uses `0.50 * F1 + 0.30 * ROC-AUC + 0.20 * recall`, valuing both churn detection and ranking quality instead of accuracy alone. The holdout threshold is the classifier's default 0.5.

Measured on the provided dataset (300-row holdout):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (selected) | 0.7000 | 0.5200 | 0.6842 | 0.5909 | 0.7690 |
| Random Forest | 0.6800 | 0.4941 | 0.4421 | 0.4667 | 0.7085 |
| Gradient Boosting | 0.7367 | 0.6481 | 0.3684 | 0.4698 | 0.7446 |

The selected model's churn recall is 0.6842, meaning it detected 65 of 95 churn cases in the holdout; its confusion matrix is `[[145, 60], [30, 65]]` in actual/predicted class order `[Not Churn, Churn]`. Generated values and plots are in `reports/`.

## Project Files

- `app/`: schemas, FastAPI routes, model loader, data cleaning and feature engineering.
- `scripts/preprocess.py`: dataset inspection and privacy-conscious diagnostics.
- `scripts/train.py`: model training, comparison, evaluation and artifact creation.
- `scripts/evaluate.py`: predictions for all unseen rows.
- `scripts/demo_api.py`: captures real local `/health` and `/predict` responses.
- `tests/`: API, startup, validation, batch, and model artifact tests.
- `models/churn_model.joblib`: selected pipeline and metadata.
- `reports/`: actual inspection, metrics, plots, API output, and unseen predictions.
- `.github/workflows/ci-cd.yml`: validation, Docker build, and main-branch GHCR publish.

## Install and Run Locally

Use Python 3.11. From PowerShell in this project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m scripts.preprocess
python -m scripts.train
python -m scripts.evaluate
python -m scripts.demo_api
pytest -v
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for Swagger. `/health` reports application/model status. `POST /predict` accepts one customer; `POST /predict/batch` accepts 1-100 customers. Missing required properties and invalid numeric ranges return HTTP 422. The model loads once during application startup; an unavailable model produces a degraded health status and HTTP 503 for predictions.

Example request (send to `/predict`):

```json
{
  "tenure_months": 44,
  "monthly_charges_inr": 1224.17,
  "total_charges_inr": 59757.62,
  "contract_type": "Two year",
  "internet_service": "Fiber",
  "phone_service": "Yes",
  "tech_support": "No",
  "streaming_service": "No",
  "payment_method": "Credit card",
  "support_calls_last_90_days": 1,
  "late_payments_last_6_months": 1
}
```

Captured from the trained model on this sample: `{"prediction":"Not Churn","churn_probability":0.0983,"risk_category":"Low"}`. Risk bands are Low below 0.33, Medium from 0.33 to below 0.66, and High from 0.66 upward.

## Docker

The image uses Python 3.11 slim, installs the requirements, copies only the API and trained model, runs as a non-root user, and serves port 8000.

```powershell
docker build -t customer-churn-api:latest .
docker run -d -p 8000:8000 --name churn-container customer-churn-api:latest
Invoke-RestMethod http://localhost:8000/health
docker logs churn-container
docker ps
```

The local Docker CLI is present, but Docker Desktop's Linux engine is unavailable in this environment, so the image could not be run locally. GitHub Actions did build and publish the image; start Docker Desktop before running the local container commands or pulling it here.

## GitHub Actions and GHCR

The workflow runs on pushes to `main` and pull requests targeting `main`. It installs dependencies, runs Ruff, checks Python compilation, runs pytest and loads the artifact. Docker images are built on pull requests without publishing. Successful pushes to `main` build and publish `ghcr.io/<owner>/customer-churn-api` with `latest` and `sha-<commit>` tags using the least-privilege `GITHUB_TOKEN` package permission.

This project is pushed to [madalavindhya/cutomer-churn-prediction-system-](https://github.com/madalavindhya/cutomer-churn-prediction-system-). Push future changes with:

```powershell
git remote -v
git status
git push origin main
```

The committed version change to `1.0.1` triggered Actions. Run [47306226374](https://github.com/madalavindhya/cutomer-churn-prediction-system-/actions/runs/47306226374) completed successfully: validation passed, the hosted Docker build passed, and GHCR publishing passed. The first run failed because the GitHub repository name ends in a hyphen, which made an invalid Docker tag; the workflow was corrected to publish under the stable package name `customer-churn-api`.

The public image is `ghcr.io/madalavindhya/customer-churn-api` with `latest` and `sha-0488c5c` tags. Both tags resolve to OCI index digest `sha256:10c2a1b05920596947a6a03584d5b53659053d77a9b16500e5971d537f29f234`. To demonstrate another automatic run, change `APP_VERSION` to `1.0.2`, retrain, test, commit, and push:

```powershell
python -m scripts.train
python -m scripts.evaluate
python -m scripts.demo_api
pytest -v
git add app/config.py models reports
git commit -m "Bump API version for deployment demo"
git push origin main
```

Inspect **GitHub > Actions** for each stage and the published digest. This GHCR package is public, so Docker login is not required to pull it.

## Tests and Generated Outputs

Run `pytest -v`. The generated `reports/` contents include:

- `dataset_inspection.json` and `.txt`: dimensions, types, first-five sample without IDs, missing/invalid values, duplicates, outliers, and class distribution.
- `model_comparison.csv`, `classification_report.txt`, `confusion_matrix.png`, `roc_curve.png`, `model_evaluation.json`, and `model_metadata.json`.
- `preprocessing_summary.json`, `feature_engineering_sample.csv`, `unseen_predictions.csv`, and `api_demo_output.json`.
- `DEMONSTRATION_GUIDE.md` and `VIVA_QUESTIONS.md`.