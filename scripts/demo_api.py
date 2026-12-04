"""Capture real local health and prediction responses for the demonstration."""

from __future__ import annotations

import json

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.config import ROOT_DIR


def main() -> None:
    unseen = pd.read_csv(ROOT_DIR / "data" / "unseen_customers.csv")
    sample = unseen.iloc[0].where(pd.notna(unseen.iloc[0]), None).to_dict()
    sample.pop("customer_id", None)
    sample = {key: value.item() if hasattr(value, "item") else value for key, value in sample.items()}
    with TestClient(app) as client:
        health = client.get("/health").json()
        prediction_response = client.post("/predict", json=sample)
        prediction_response.raise_for_status()
        output = {
            "health_response": health,
            "prediction_request": sample,
            "prediction_response": prediction_response.json(),
        }
    path = ROOT_DIR / "reports" / "api_demo_output.json"
    path.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(output, indent=2, allow_nan=False))
    print(f"Saved {path.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()