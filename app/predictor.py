"""Load a serialized model once and provide privacy-conscious predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.transformers import RAW_FEATURE_COLUMNS


class ChurnPredictor:
    def __init__(self, artifact: dict[str, Any]) -> None:
        self.pipeline = artifact["pipeline"]
        self.model_name = artifact["model_name"]
        self.version = artifact["version"]

    @classmethod
    def from_path(cls, path: Path) -> ChurnPredictor:
        if not path.is_file():
            raise FileNotFoundError(f"Model artifact not found: {path}")
        artifact = joblib.load(path)
        if not isinstance(artifact, dict) or "pipeline" not in artifact:
            raise ValueError("Model artifact has an invalid format")
        return cls(artifact)

    def predict(self, customers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = [
            {column: customer.get(column) for column in RAW_FEATURE_COLUMNS}
            for customer in customers
        ]
        features = pd.DataFrame(rows, columns=RAW_FEATURE_COLUMNS)
        classes = list(self.pipeline.classes_)
        positive_index = classes.index(1)
        probabilities = self.pipeline.predict_proba(features)[:, positive_index]
        labels = self.pipeline.predict(features)
        results = []
        for label, probability in zip(labels, probabilities, strict=True):
            if probability < 0.33:
                risk = "Low"
            elif probability < 0.66:
                risk = "Medium"
            else:
                risk = "High"
            results.append(
                {
                    "prediction": "Churn" if int(label) == 1 else "Not Churn",
                    "churn_probability": round(float(probability), 4),
                    "risk_category": risk,
                }
            )
        return results