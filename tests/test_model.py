"""Serialized model loading and inference contract tests."""

import pandas as pd

from app.config import MODEL_PATH, ROOT_DIR
from app.predictor import ChurnPredictor
from app.transformers import RAW_FEATURE_COLUMNS


def test_model_artifact_loads():
    predictor = ChurnPredictor.from_path(MODEL_PATH)
    assert predictor.model_name
    assert predictor.version


def test_model_predicts_unseen_customer():
    unseen = pd.read_csv(ROOT_DIR / "data" / "unseen_customers.csv")
    sample = unseen.loc[:, RAW_FEATURE_COLUMNS].head(1).to_dict(orient="records")
    result = ChurnPredictor.from_path(MODEL_PATH).predict(sample)[0]
    assert result["prediction"] in {"Churn", "Not Churn"}
    assert 0 <= result["churn_probability"] <= 1
    assert result["risk_category"] in {"Low", "Medium", "High"}