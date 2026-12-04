"""Train, compare, evaluate, and serialize churn classifiers."""

from __future__ import annotations

import json
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.config import APP_VERSION, MODEL_PATH, ROOT_DIR
from app.transformers import (
    MODEL_CATEGORICAL_COLUMNS,
    MODEL_NUMERIC_COLUMNS,
    RAW_FEATURE_COLUMNS,
    CustomerDataCleaner,
    ChurnFeatureEngineer,
)

DATA_PATH = ROOT_DIR / "data" / "customer_churn.csv"
REPORTS_DIR = ROOT_DIR / "reports"
RANDOM_STATE = 42


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, MODEL_NUMERIC_COLUMNS),
            ("categorical", categorical, MODEL_CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
    )


def build_pipeline(classifier: Any) -> Pipeline:
    return Pipeline(
        steps=[
            ("clean", CustomerDataCleaner()),
            ("features", ChurnFeatureEngineer()),
            ("preprocess", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset = pd.read_csv(DATA_PATH)
    if dataset["churn"].isna().any():
        raise ValueError("Training target contains missing labels")
    target = dataset["churn"].map({"Not Churn": 0, "Churn": 1})
    if target.isna().any():
        raise ValueError("Unexpected churn labels found; expected 'Churn' or 'Not Churn'")
    features = dataset.loc[:, RAW_FEATURE_COLUMNS]
    engineered_sample = ChurnFeatureEngineer().transform(
        CustomerDataCleaner().transform(features.head())
    )
    engineered_sample.to_csv(REPORTS_DIR / "feature_engineering_sample.csv", index=False)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target.astype(int),
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    classifiers = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.05, max_depth=2, random_state=RANDOM_STATE
        ),
    }

    fitted: dict[str, Pipeline] = {}
    rows: list[dict[str, float | str]] = []
    probabilities: dict[str, Any] = {}
    predictions: dict[str, Any] = {}
    for model_name, classifier in classifiers.items():
        pipeline = build_pipeline(classifier)
        pipeline.fit(x_train, y_train)
        predicted = pipeline.predict(x_test)
        probability = pipeline.predict_proba(x_test)[:, list(pipeline.classes_).index(1)]
        precision = precision_score(y_test, predicted, zero_division=0)
        recall = recall_score(y_test, predicted, zero_division=0)
        f1 = f1_score(y_test, predicted, zero_division=0)
        roc_auc = roc_auc_score(y_test, probability)
        selection_score = 0.5 * f1 + 0.3 * roc_auc + 0.2 * recall
        rows.append(
            {
                "model": model_name,
                "accuracy": accuracy_score(y_test, predicted),
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "roc_auc": roc_auc,
                "selection_score": selection_score,
            }
        )
        fitted[model_name] = pipeline
        predictions[model_name] = predicted
        probabilities[model_name] = probability

    comparison = pd.DataFrame(rows).sort_values(
        ["selection_score", "f1_score", "roc_auc", "recall"], ascending=False
    )
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False, float_format="%.4f")
    best_name = str(comparison.iloc[0]["model"])
    best_pipeline = fitted[best_name]
    best_prediction = predictions[best_name]
    best_probability = probabilities[best_name]
    report_text = classification_report(
        y_test,
        best_prediction,
        labels=[0, 1],
        target_names=["Not Churn", "Churn"],
        digits=4,
        zero_division=0,
    )
    (REPORTS_DIR / "classification_report.txt").write_text(report_text, encoding="utf-8")

    matrix = confusion_matrix(y_test, best_prediction, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Not Churn", "Churn"],
        yticklabels=["Not Churn", "Churn"],
        xlabel="Predicted label",
        ylabel="Actual label",
        title=f"Confusion Matrix: {best_name}",
    )
    for row_index in range(2):
        for column_index in range(2):
            axis.text(column_index, row_index, str(matrix[row_index, column_index]), ha="center", va="center")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=160)
    plt.close(figure)

    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, best_probability)
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot(false_positive_rate, true_positive_rate, label=f"{best_name} (AUC={roc_auc_score(y_test, best_probability):.3f})")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC Curve")
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(REPORTS_DIR / "roc_curve.png", dpi=160)
    plt.close(figure)

    metric_row = comparison.loc[comparison["model"] == best_name].iloc[0].to_dict()
    metadata = {
        "model_name": best_name,
        "version": APP_VERSION,
        "random_state": RANDOM_STATE,
        "selection_strategy": "0.50 * F1 + 0.30 * ROC-AUC + 0.20 * recall on stratified holdout",
        "positive_class": "Churn",
        "training_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "features": RAW_FEATURE_COLUMNS,
        "metrics": {key: float(value) for key, value in metric_row.items() if key != "model"},
    }
    joblib.dump({"pipeline": best_pipeline, **metadata}, MODEL_PATH)
    (REPORTS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    evaluation = {
        "best_model": best_name,
        "metrics": metadata["metrics"],
        "confusion_matrix": matrix.tolist(),
        "classification_report": report_text,
        "comparison": comparison.round(4).to_dict(orient="records"),
    }
    (REPORTS_DIR / "model_evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    preprocessing_summary = {
        "source_rows": int(len(dataset)),
        "duplicate_rows": int(dataset.duplicated().sum()),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "target_used_for_feature_engineering": False,
        "customer_id_used_as_feature": False,
        "preprocessing_fitted_on": "training split only",
        "pipeline_steps": ["CustomerDataCleaner", "ChurnFeatureEngineer", "ColumnTransformer", best_name],
    }
    (REPORTS_DIR / "preprocessing_summary.json").write_text(
        json.dumps(preprocessing_summary, indent=2), encoding="utf-8"
    )

    print("Model comparison (stratified 80/20 holdout):")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSelected model: {best_name}")
    print(f"Classification report:\n{report_text}")
    print(f"Confusion matrix [actual rows, predicted columns]:\n{matrix}")
    print(f"Saved model: {MODEL_PATH.relative_to(ROOT_DIR)}")
    print("Saved evaluation artifacts in reports/")


if __name__ == "__main__":
    main()