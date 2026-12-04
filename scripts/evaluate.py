"""Run the selected model against the examiner's unseen customer records."""

from __future__ import annotations

import pandas as pd

from app.config import MODEL_PATH, ROOT_DIR
from app.predictor import ChurnPredictor
from app.transformers import RAW_FEATURE_COLUMNS

UNSEEN_PATH = ROOT_DIR / "data" / "unseen_customers.csv"
OUTPUT_PATH = ROOT_DIR / "reports" / "unseen_predictions.csv"


def main() -> None:
    unseen = pd.read_csv(UNSEEN_PATH)
    predictor = ChurnPredictor.from_path(MODEL_PATH)
    records = unseen.loc[:, RAW_FEATURE_COLUMNS].to_dict(orient="records")
    results = predictor.predict(records)
    report = pd.DataFrame(results)
    report.insert(0, "record_number", range(1, len(report) + 1))
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUTPUT_PATH, index=False)
    print(f"Model: {predictor.model_name} v{predictor.version}")
    print(f"Unseen records scored: {len(report)}")
    print(report.to_string(index=False))
    print(f"Saved {OUTPUT_PATH.relative_to(ROOT_DIR)} (customer IDs omitted)")


if __name__ == "__main__":
    main()