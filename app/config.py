"""Application settings shared by training and serving code."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT_DIR / "models" / "churn_model.joblib"))
APP_NAME = "Customer Churn Prediction API"
APP_VERSION = "1.0.1"