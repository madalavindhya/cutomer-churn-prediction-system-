# Practical Demonstration Guide

This guide is ordered for a live examination. The dataset, model, reports, API test suite, and local API responses have already been generated in this project. Re-running the commands demonstrates the full experiment from source. Customer IDs are intentionally excluded from printed predictions and reports.

## 1. Open and Prepare the Project

In VS Code, choose **File > Open Folder** and open `customer-churn-cicd`. Open a PowerShell terminal at that folder:

```powershell
cd "C:\Users\vindya\OneDrive\문서\mlOps external\customer-churn-cicd"
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Expected Python is 3.11. The source CSVs are in `data/`; the trained serialized pipeline is `models/churn_model.joblib`.

## 2. Inspect and Preprocess the Dataset

```powershell
python -m scripts.preprocess
```

The examiner dataset contains 1,500 rows and 13 columns, 1,025 non-churn and 475 churn cases, and no duplicate rows. Missing values include tenure 22, monthly charges 30, total charges 52, internet service 219, and payment method 30. The inspection identifies six negative tenures and seven negative values for each charge field; the training cleaner marks these as missing. IQR outliers are reported and retained. See `reports/dataset_inspection.txt` and `.json`; the sample output intentionally omits `customer_id`.

## 3. Train and Compare Classifiers

```powershell
python -m scripts.train
```

The script makes a stratified, fixed-seed 80/20 split. The cleaner, feature engineer, imputation, scaling, and one-hot encoding are all inside each sklearn pipeline and are fitted only on the training partition. Three models are compared using accuracy, precision, recall, F1, and ROC-AUC. The weighted selection score prioritizes F1 (0.50), ROC-AUC (0.30), and recall (0.20).

Measured holdout comparison:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7000 | 0.5200 | 0.6842 | 0.5909 | 0.7690 |
| Random Forest | 0.6800 | 0.4941 | 0.4421 | 0.4667 | 0.7085 |
| Gradient Boosting | 0.7367 | 0.6481 | 0.3684 | 0.4698 | 0.7446 |

Logistic Regression is selected: its F1/ROC-AUC/recall balance gives the top composite score and it catches 65 of 95 holdout churn cases. See `reports/model_comparison.csv`, `classification_report.txt`, `confusion_matrix.png`, `roc_curve.png`, `model_evaluation.json`, and `feature_engineering_sample.csv`.

## 4. Predict the Unseen Customers

```powershell
python -m scripts.evaluate
```

The script uses the saved model to score all 20 rows of `data/unseen_customers.csv`. It prints the record number, predicted class, probability, and risk band and writes the actual results to `reports/unseen_predictions.csv`. Customer IDs are not printed or saved in that result.

## 5. Show the API and Tests

```powershell
python -m scripts.demo_api
pytest -v
```

`demo_api.py` runs actual requests through FastAPI's TestClient and saves `reports/api_demo_output.json`. Expected health fields include `status: ok`, `model_loaded: true`, model name `Logistic Regression`, and version `1.0.0`. One captured unseen-row prediction was `Not Churn`, probability `0.0983`, risk `Low`. Pytest should finish with `7 passed`.

To run a live server, open another terminal:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In the original terminal, verify health and submit the example request:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = @{
  tenure_months = 44
  monthly_charges_inr = 1224.17
  total_charges_inr = 59757.62
  contract_type = "Two year"
  internet_service = "Fiber"
  phone_service = "Yes"
  tech_support = "No"
  streaming_service = "No"
  payment_method = "Credit card"
  support_calls_last_90_days = 1
  late_payments_last_6_months = 1
} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body $body
```

Swagger is at `http://127.0.0.1:8000/docs`. `/predict` is single-record; `/predict/batch` accepts up to 100 records. Missing required values and negative charge inputs are rejected with HTTP 422.

## 6. Build and Run Docker

Start Docker Desktop and wait for `docker info` to return server information before continuing:

```powershell
docker info
docker build -t customer-churn-api:latest .
docker run -d -p 8000:8000 --name churn-container customer-churn-api:latest
Invoke-RestMethod http://localhost:8000/health
docker ps
docker logs churn-container
```

Send the same JSON body above to `http://localhost:8000/predict`. If a previous container exists, first stop and remove it with `docker stop churn-container` and `docker rm churn-container`. At project setup the Docker CLI was installed but the engine was not running, so these steps still need the local Docker Desktop service.

## 7. Push and Demonstrate CI/CD

The project is prepared for Git. Create an empty repository on GitHub (do not initialize it with a README), then from this project directory:

```powershell
git status
git init
git branch -M main
git add .
git commit -m "Build customer churn prediction system"
git remote add origin https://github.com/<USERNAME>/customer-churn-api.git
git push -u origin main
```

Change `APP_VERSION` in `app/config.py` from `1.0.0` to `1.0.1`, then:

```powershell
python -m scripts.train
python -m scripts.evaluate
python -m scripts.demo_api
pytest -v
git add app/config.py
git add models reports
git commit -m "Bump API version for deployment demo"
git push origin main
```

The push triggers `.github/workflows/ci-cd.yml`. In GitHub, open **Actions**, select **Customer churn CI/CD**, and inspect the run. Validation installs dependencies, lints, compiles, tests, and loads the model. Docker builds on pull requests and pushes; only a validated push to `main` logs in with `GITHUB_TOKEN` and publishes `latest` and `sha-<commit>` tags to GHCR.

No repository remote or GitHub CLI is configured in this workspace, so create the remote and authenticate Git before the push. A workflow run or GHCR image cannot be claimed until this is done and verified in GitHub Actions.

## 8. Pull the Updated GHCR Image

After the Actions publish job succeeds, copy the exact image path from the job summary. If the package is private, authenticate first using a GitHub token with `read:packages` (enter it directly when Docker prompts; never paste it into source or logs):

```powershell
docker login ghcr.io -u <USERNAME>
docker pull ghcr.io/<USERNAME>/customer-churn-api:latest
docker stop churn-container
docker rm churn-container
docker run -d -p 8000:8000 --name churn-container ghcr.io/<USERNAME>/customer-churn-api:latest
Invoke-RestMethod http://localhost:8000/health
docker ps
docker logs churn-container
```

The updated health response should report version `1.0.1`. Confirm the image ID in `docker ps` against `docker images` and the Actions publish digest. GitHub login, workflow run, package publication, and this remote-image verification are pending repository access; do not describe them as complete until actually observed.

## Project Structure

```text
customer-churn-cicd/
├── app/                 # API, schemas, prediction, transforms, config
├── data/                # Examiner training and unseen CSVs
├── models/              # Serialized selected full pipeline
├── notebooks/           # Inspection entry point
├── scripts/             # Inspect, train, evaluate, capture API output
├── tests/               # API and serialized-model tests
├── reports/              # Actual metrics, plots, predictions, guide outputs
├── .github/workflows/   # CI, Docker validation, GHCR publishing
├── Dockerfile
├── requirements.txt
└── README.md
```