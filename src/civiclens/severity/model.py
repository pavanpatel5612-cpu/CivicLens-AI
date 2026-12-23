"""Severity prediction model.

This module trains, saves, loads, and uses a simple ML model to predict
complaint severity (Low, Medium, High).

Model:
- Logistic Regression (multiclass) on simple numeric features.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from civiclens.config import MODELS_DIR
from civiclens.severity.features import FEATURE_NAMES, build_severity_features, features_to_row
from civiclens.severity.labels import SEVERITY_LEVELS
from civiclens.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_MODEL_PATH = MODELS_DIR / "severity" / "severity_model.joblib"


def load_severity_dataset(csv_path: str | Path) -> tuple[list[list[float]], list[str], list[dict[str, Any]]]:
    """Load severity dataset from CSV.

    Required columns:
    - category
    - complaint_frequency
    - public_risk
    - duration_days
    - severity
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    X: list[list[float]] = []
    y: list[str] = []
    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"category", "complaint_frequency", "public_risk", "duration_days", "severity"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"CSV must contain columns {sorted(required)}. Found: {reader.fieldnames}")

        for row_num, row in enumerate(reader, start=2):
            category = (row.get("category") or "").strip()
            severity = (row.get("severity") or "").strip()
            if severity not in SEVERITY_LEVELS:
                raise ValueError(f"Row {row_num} has invalid severity '{severity}'.")

            try:
                frequency = float(row.get("complaint_frequency") or 0)
                risk = float(row.get("public_risk") or 0)
                days = float(row.get("duration_days") or 0)
            except ValueError as e:
                raise ValueError(f"Row {row_num} has invalid numeric values: {e}") from e

            features = build_severity_features(category, frequency, risk, days)
            X.append(features_to_row(features))
            y.append(severity)
            rows.append({
                "category": category,
                "complaint_frequency": frequency,
                "public_risk": risk,
                "duration_days": days,
                "severity": severity,
            })

    if not X:
        raise ValueError("Dataset is empty.")

    return X, y, rows


def build_severity_model() -> LogisticRegression:
    """Create a simple multiclass Logistic Regression model."""
    # Note: scikit-learn >=1.7 removed the deprecated multi_class parameter.
    return LogisticRegression(max_iter=1000, random_state=42)


def train_severity_model(
    X: list[list[float]],
    y: list[str],
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train and evaluate severity model using a stratified train/test split."""
    if len(X) != len(y):
        raise ValueError("X and y must have the same length.")
    if len(X) < 10:
        raise ValueError("Dataset is too small for a train/test split.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    model = build_severity_model()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test).tolist()
    accuracy = float(accuracy_score(y_test, y_pred))
    report = classification_report(y_test, y_pred, labels=SEVERITY_LEVELS, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=SEVERITY_LEVELS)

    logger.info("Severity model trained. accuracy=%.4f", accuracy)

    return {
        "model": model,
        "accuracy": accuracy,
        "report": report,
        "confusion_matrix": cm,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
    }


def save_severity_model(model: LogisticRegression, model_path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    """Save the trained severity model to disk."""
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Severity model saved to %s", path)
    return path


def load_severity_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> LogisticRegression:
    """Load a trained severity model from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Severity model file not found: {path}. Train the model first.")
    model = joblib.load(path)
    logger.info("Severity model loaded from %s", path)
    return model


def predict_severity(
    category: str,
    complaint_frequency: int | float,
    public_risk: int | float,
    duration_days: int | float,
    model: LogisticRegression | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Predict severity for one complaint case."""
    if model is None:
        model = load_severity_model(model_path)

    features = build_severity_features(category, complaint_frequency, public_risk, duration_days)
    row = [features_to_row(features)]
    predicted = str(model.predict(row)[0])

    probabilities = model.predict_proba(row)[0]
    classes = [str(c) for c in model.classes_]
    confidence = float(probabilities[classes.index(predicted)])

    return {
        "severity": predicted,
        "confidence": confidence,
        "features": features,
        "feature_names": FEATURE_NAMES,
    }


def train_and_evaluate_severity(
    data_path: str | Path,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    """Load data, train, evaluate, save model, and return results."""
    X, y, rows = load_severity_dataset(data_path)
    results = train_severity_model(X, y, test_size=test_size, random_state=random_state)
    save_severity_model(results["model"], model_path=model_path)
    results["model_path"] = str(model_path)
    results["num_samples"] = len(y)
    results["class_counts"] = {label: y.count(label) for label in SEVERITY_LEVELS}
    results["rows"] = rows
    return results


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[3]
    data_path = project_root / "data" / "samples" / "severity_sample.csv"
    model_path = project_root / "models" / "severity" / "severity_model.joblib"
    results = train_and_evaluate_severity(data_path=data_path, model_path=model_path)

    print("=== Severity Model Evaluation (Actual) ===")
    print(f"Samples: {results['num_samples']}")
    print(f"Class counts: {results['class_counts']}")
    print(f"Train/Test: {len(results['X_train'])}/{len(results['X_test'])}")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print("\nClassification report:")
    print(results["report"])
    print("Confusion matrix (rows=true, cols=pred, order=" + str(SEVERITY_LEVELS) + "):")
    print(results["confusion_matrix"])
