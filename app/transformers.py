"""Reusable cleaning and feature engineering for training and inference."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

NUMERIC_COLUMNS = [
    "tenure_months",
    "monthly_charges_inr",
    "total_charges_inr",
    "support_calls_last_90_days",
    "late_payments_last_6_months",
]
CATEGORICAL_COLUMNS = [
    "contract_type",
    "internet_service",
    "phone_service",
    "tech_support",
    "streaming_service",
    "payment_method",
]
RAW_FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
ENGINEERED_NUMERIC_COLUMNS = [
    "average_monthly_spending_inr",
    "service_usage_count",
    "high_support_calls",
    "frequent_late_payments",
    "month_to_month_contract",
    "loyal_customer",
]
MODEL_NUMERIC_COLUMNS = NUMERIC_COLUMNS + ENGINEERED_NUMERIC_COLUMNS
MODEL_CATEGORICAL_COLUMNS = CATEGORICAL_COLUMNS + ["tenure_category"]


class CustomerDataCleaner(BaseEstimator, TransformerMixin):
    """Normalize labels and turn logically impossible numeric values into missing."""

    def fit(self, X: pd.DataFrame, y: object = None) -> CustomerDataCleaner:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        missing_columns = set(RAW_FEATURE_COLUMNS) - set(X.columns)
        if missing_columns:
            raise ValueError(f"Missing required feature columns: {sorted(missing_columns)}")

        frame = X.loc[:, RAW_FEATURE_COLUMNS].copy()
        for column in NUMERIC_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

        bounds = {
            "tenure_months": (0, 120),
            "monthly_charges_inr": (0, None),
            "total_charges_inr": (0, None),
            "support_calls_last_90_days": (0, 90),
            "late_payments_last_6_months": (0, 6),
        }
        for column, (lower, upper) in bounds.items():
            invalid = frame[column] < lower
            if upper is not None:
                invalid |= frame[column] > upper
            frame.loc[invalid, column] = np.nan

        for column in CATEGORICAL_COLUMNS:
            labels = frame[column].astype("string").str.strip()
            labels = labels.mask(labels.eq(""), pd.NA).fillna("Unknown")
            frame[column] = labels.str.casefold().map(self._normalize_label(column)).fillna("Unknown")

        return frame

    @staticmethod
    def _normalize_label(column: str) -> dict[str, str]:
        mappings = {
            "contract_type": {
                "month-to-month": "Month-to-month",
                "month to month": "Month-to-month",
                "monthly": "Month-to-month",
                "one year": "One year",
                "two year": "Two year",
                "unknown": "Unknown",
            },
            "internet_service": {
                "dsl": "DSL",
                "fiber": "Fiber",
                "fiber optic": "Fiber",
                "no": "No",
                "unknown": "Unknown",
            },
            "phone_service": {"yes": "Yes", "no": "No", "unknown": "Unknown"},
            "tech_support": {"yes": "Yes", "no": "No", "unknown": "Unknown"},
            "streaming_service": {"yes": "Yes", "no": "No", "unknown": "Unknown"},
            "payment_method": {
                "bank transfer": "Bank transfer",
                "credit card": "Credit card",
                "electronic check": "Electronic check",
                "mailed check": "Mailed check",
                "unknown": "Unknown",
            },
        }
        return mappings[column]


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add behavioral indicators without using customer identity or the target."""

    def fit(self, X: pd.DataFrame, y: object = None) -> ChurnFeatureEngineer:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X.copy()
        tenure = frame["tenure_months"]
        frame["tenure_category"] = pd.cut(
            tenure,
            bins=[-np.inf, 6, 24, 48, np.inf],
            labels=["New Customer", "Short-Term Customer", "Medium-Term Customer", "Long-Term Customer"],
        ).astype("object").fillna("Unknown")
        frame["average_monthly_spending_inr"] = frame["total_charges_inr"].div(
            tenure.replace(0, np.nan)
        ).where(tenure.ne(0), 0)
        frame["service_usage_count"] = (
            frame["internet_service"].isin(["DSL", "Fiber"]).astype(int)
            + frame["phone_service"].eq("Yes").astype(int)
            + frame["tech_support"].eq("Yes").astype(int)
            + frame["streaming_service"].eq("Yes").astype(int)
        )
        frame["high_support_calls"] = frame["support_calls_last_90_days"].ge(3).astype(int)
        frame["frequent_late_payments"] = frame["late_payments_last_6_months"].ge(2).astype(int)
        frame["month_to_month_contract"] = frame["contract_type"].eq("Month-to-month").astype(int)
        frame["loyal_customer"] = (
            tenure.ge(24) & frame["contract_type"].isin(["One year", "Two year"])
        ).astype(int)
        return frame