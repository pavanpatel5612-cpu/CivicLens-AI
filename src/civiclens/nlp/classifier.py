"""Complaint category classifier.

This module trains, saves, loads, and uses a simple ML model to classify
civic complaints into categories:
- Pothole
- Garbage
- Drainage
- Road Damage

Model used:
- TF-IDF (turns text into numbers)
- Logistic Regression (simple classifier)
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from civiclens.config import MODELS_DIR
from civiclens.nlp.labels import CATEGORIES
from civiclens.nlp.preprocess import clean_text
from civiclens.utils.logging import get_logger

logger = get_logger(__name__)

# Default locations (can be overridden in function calls)
DEFAULT_MODEL_PATH = MODELS_DIR / "nlp" / "complaint_classifier.joblib"


def load_dataset(csv_path: str | Path) -> tuple[list[str], list[str]]:
    """Load complaint dataset from a CSV file.

    The CSV must have two columns:
    - complaint_text
    - category

    Optional columns (like 'source') are ignored.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    texts: list[str] = []
    labels: list[str] = []

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required_columns = {"complaint_text", "category"}
        if reader.fieldnames is None or not required_columns.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"CSV must contain columns {sorted(required_columns)}. "
                f"Found: {reader.fieldnames}"
            )

        for row_num, row in enumerate(reader, start=2):
            text = (row.get("complaint_text") or "").strip()
            label = (row.get("category") or "").strip()

            if not text or not label:
                raise ValueError(f"Row {row_num} has missing text or category.")

            if label not in CATEGORIES:
                raise ValueError(
                    f"Row {row_num} has unsupported category '{label}'. "
                    f"Allowed categories: {CATEGORIES}"
                )

            texts.append(text)
            labels.append(label)

    if not texts:
        raise ValueError("Dataset is empty.")

    # Basic data-quality checks (helps avoid accidental leakage/duplicates).
    normalized = [clean_text(t) for t in texts]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Dataset contains duplicate complaint texts after cleaning.")

    return texts, labels


def build_model() -> Pipeline:
    """Create a TF-IDF + Logistic Regression model pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    ngram_range=(1, 2),  # use single words and 2-word phrases
                    min_df=1,
                ),
            ),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=42),
            ),
        ]
    )


def train_model(
    texts: list[str],
    labels: list[str],
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train the classifier and evaluate it on a test split.

    Returns a dictionary containing:
    - model: trained pipeline
    - accuracy: test accuracy (float)
    - report: classification report text
    - y_test: true labels for test set
    - y_pred: predicted labels for test set
    """
    if len(texts) != len(labels):
        raise ValueError("texts and labels must have the same length.")
    if len(texts) < 4:
        raise ValueError("Dataset is too small to split into train and test sets.")

    # Split data into train and test sets (stratify keeps class balance).
    # IMPORTANT: we split raw texts (not pre-vectorized features) to avoid data leakage.
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    # Extra safety check: no identical cleaned text should appear in both splits.
    train_clean = {clean_text(t) for t in X_train}
    test_clean = {clean_text(t) for t in X_test}
    overlap = train_clean.intersection(test_clean)
    if overlap:
        raise ValueError(
            f"Data leakage risk: {len(overlap)} cleaned texts appear in both train and test splits."
        )

    model = build_model()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    report = classification_report(y_test, y_pred, labels=CATEGORIES, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=CATEGORIES)

    logger.info(
        "Model trained. accuracy=%.4f precision=%.4f recall=%.4f f1=%.4f",
        accuracy,
        precision,
        recall,
        f1,
    )

    return {
        "model": model,
        "accuracy": accuracy,
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "report": report,
        "confusion_matrix": cm,
        "X_train": X_train,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
    }


def save_model(model: Pipeline, model_path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    """Save the trained model to disk."""
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Model saved to %s", path)
    return path


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load a trained model from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found: {path}. Train the model first."
        )

    model = joblib.load(path)
    logger.info("Model loaded from %s", path)
    return model


def predict_complaint(
    text: str,
    model: Pipeline | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Predict category for a new complaint.

    Args:
        text: Complaint text.
        model: Optional already-loaded model. If None, model is loaded from disk.
        model_path: Path to saved model (used when model is None).

    Returns:
        Dictionary with predicted category and confidence.
    """
    if not text or not text.strip():
        raise ValueError("Complaint text cannot be empty.")

    if model is None:
        model = load_model(model_path)

    cleaned = clean_text(text)
    predicted_label = str(model.predict([cleaned])[0])

    # Get confidence score (probability for the predicted class).
    probabilities = model.predict_proba([cleaned])[0]
    classes = [str(c) for c in model.classes_]
    confidence = float(probabilities[classes.index(predicted_label)])

    return {
        "text": text,
        "cleaned_text": cleaned,
        "category": predicted_label,
        "confidence": confidence,
    }


def train_and_evaluate(
    data_path: str | Path,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    """Load data, train model, evaluate, save model, and return results."""
    texts, labels = load_dataset(data_path)
    results = train_model(
        texts=texts,
        labels=labels,
        test_size=test_size,
        random_state=random_state,
    )
    save_model(results["model"], model_path=model_path)
    results["model_path"] = str(model_path)
    results["num_samples"] = len(texts)
    results["category_counts"] = {label: labels.count(label) for label in CATEGORIES}
    return results


if __name__ == "__main__":
    # Simple manual run for demonstration.
    project_root = Path(__file__).resolve().parents[3]
    data_path = project_root / "data" / "samples" / "complaints_sample.csv"
    model_path = project_root / "models" / "nlp" / "complaint_classifier.joblib"

    results = train_and_evaluate(data_path=data_path, model_path=model_path)

    print("=== Complaint Classification (Actual Evaluation) ===")
    print(f"Samples: {results['num_samples']}")
    print(f"Category counts: {results['category_counts']}")
    print(f"Train size: {len(results['X_train'])}")
    print(f"Test size: {len(results['X_test'])}")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Precision (weighted): {results['precision']:.4f}")
    print(f"Recall (weighted): {results['recall']:.4f}")
    print(f"F1-score (weighted): {results['f1_score']:.4f}")
    print("\nClassification report:")
    print(results["report"])
    print("Confusion matrix (rows=true, cols=pred, order=" + str(CATEGORIES) + "):")
    print(results["confusion_matrix"])

    example = "There is a huge pothole near my house"
    prediction = predict_complaint(example, model=results["model"])
    print("Example prediction:")
    print(prediction)
