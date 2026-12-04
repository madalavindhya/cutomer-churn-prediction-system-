"""Inspect the examiner dataset and write reproducible preprocessing diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from app.transformers import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "customer_churn.csv"
REPORTS_DIR = ROOT / "reports"


def inspect_dataset(path: Path = DATA_PATH) -> dict[str, Any]:
    frame = pd.read_csv(path)
    numeric_features = [column for column in NUMERIC_COLUMNS if column in frame]
    categorical_features = [column for column in CATEGORICAL_COLUMNS if column in frame]
    numeric = frame[numeric_features].apply(pd.to_numeric, errors="coerce")
    bounds = {
        "tenure_months": (0, 120),
        "monthly_charges_inr": (0, None),
        "total_charges_inr": (0, None),
        "support_calls_last_90_days": (0, 90),
        "late_payments_last_6_months": (0, 6),
    }
    invalid_counts: dict[str, int] = {}
    outlier_counts: dict[str, int] = {}
    for column, values in numeric.items():
        lower, upper = bounds[column]
        invalid = values < lower
        if upper is not None:
            invalid |= values > upper
        invalid_counts[column] = int(invalid.sum())
        valid = values[~invalid].dropna()
        if len(valid):
            q1, q3 = valid.quantile([0.25, 0.75])
            spread = q3 - q1
            outlier_counts[column] = int(((valid < q1 - 1.5 * spread) | (valid > q3 + 1.5 * spread)).sum())
        else:
            outlier_counts[column] = 0

    target_counts = frame["churn"].value_counts(dropna=False).to_dict() if "churn" in frame else {}
    sample = frame.drop(columns=["customer_id"], errors="ignore").head().astype(object)
    sample = sample.where(pd.notna(sample), None)
    return {
        "shape": {"rows": int(frame.shape[0]), "columns": int(frame.shape[1])},
        "columns": list(frame.columns),
        "dtypes": {column: str(dtype) for column, dtype in frame.dtypes.items()},
        "missing_values": {column: int(count) for column, count in frame.isna().sum().items()},
        "duplicate_rows": int(frame.duplicated().sum()),
        "invalid_numeric_values": invalid_counts,
        "iqr_outlier_counts": outlier_counts,
        "churn_distribution": {str(label): int(count) for label, count in target_counts.items()},
        "categorical_values": {
            column: sorted(str(value) for value in frame[column].dropna().unique())
            for column in categorical_features
        },
        "numerical_features": numeric_features,
        "categorical_features": categorical_features,
        "first_five_records_without_customer_id": sample.to_dict(orient="records"),
    }


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report = inspect_dataset()
    json_path = REPORTS_DIR / "dataset_inspection.json"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    lines = [
        "Customer churn dataset inspection",
        f"Dimensions: {report['shape']['rows']} rows x {report['shape']['columns']} columns",
        f"Duplicate records: {report['duplicate_rows']}",
        f"Churn distribution: {report['churn_distribution']}",
        f"Numerical features: {', '.join(report['numerical_features'])}",
        f"Categorical features: {', '.join(report['categorical_features'])}",
        "Missing values:",
        json.dumps(report["missing_values"], indent=2),
        "Invalid numeric values:",
        json.dumps(report["invalid_numeric_values"], indent=2),
        "IQR outlier counts:",
        json.dumps(report["iqr_outlier_counts"], indent=2),
        "First five records (customer_id omitted):",
        pd.DataFrame(report["first_five_records_without_customer_id"]).to_string(index=False),
    ]
    text = "\n".join(lines) + "\n"
    (REPORTS_DIR / "dataset_inspection.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved {json_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()