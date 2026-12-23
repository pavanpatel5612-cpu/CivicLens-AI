"""Basic tests for the NLP complaint classification module.

These tests use the small labeled sample dataset included in the project.
Run with:
    $env:PYTHONPATH="src"; python tests/test_nlp.py
"""

import sys
import tempfile
from pathlib import Path

# Add src/ to Python path so "civiclens" can be imported when running directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from civiclens.nlp.classifier import (  # noqa: E402
    load_dataset,
    load_model,
    predict_complaint,
    save_model,
    train_model,
)
from civiclens.nlp.labels import CATEGORIES  # noqa: E402
from civiclens.nlp.preprocess import clean_text  # noqa: E402


DATA_PATH = PROJECT_ROOT / "data" / "samples" / "complaints_sample.csv"


def run_tests() -> None:
    """Run basic tests for preprocessing, training, saving/loading, and prediction."""

    # 1) Preprocessing test
    raw = "  Pothole!!!  near   SCHOOL gate?? "
    cleaned = clean_text(raw)
    assert cleaned == "pothole near school gate", f"Unexpected cleaned text: {cleaned}"
    print("[PASS] Text preprocessing works.")

    # 2) Dataset loading test
    texts, labels = load_dataset(DATA_PATH)
    assert len(texts) == len(labels)
    assert len(texts) == 200, f"Expected 200 sample rows, got {len(texts)}."
    assert set(labels).issubset(set(CATEGORIES))
    for category in CATEGORIES:
        assert labels.count(category) == 50, f"Expected 50 samples for {category}."
    print(f"[PASS] Dataset loaded (rows={len(texts)}, categories={sorted(set(labels))}).")

    # 3) Training/evaluation test (actual stratified train/test split)
    results = train_model(texts, labels, test_size=0.25, random_state=42)
    model = results["model"]
    accuracy = results["accuracy"]
    assert 0.0 <= accuracy <= 1.0, "Accuracy should be between 0 and 1."
    assert 0.0 <= results["precision"] <= 1.0
    assert 0.0 <= results["recall"] <= 1.0
    assert 0.0 <= results["f1_score"] <= 1.0
    assert len(results["X_test"]) == 50
    assert len(results["X_train"]) == 150
    assert len(results["y_pred"]) == len(results["y_test"])
    assert results["confusion_matrix"].shape == (4, 4)
    # Ensure no train/test leakage (exact cleaned-text overlap)
    train_clean = {clean_text(t) for t in results["X_train"]}
    test_clean = {clean_text(t) for t in results["X_test"]}
    assert train_clean.isdisjoint(test_clean), "Train/test leakage detected."
    print(f"[PASS] Model trained and evaluated (test_accuracy={accuracy:.4f}).")

    # 4) Save/load test
    with tempfile.TemporaryDirectory() as temp_dir:
        model_path = Path(temp_dir) / "complaint_classifier.joblib"
        save_model(model, model_path)
        assert model_path.exists(), "Saved model file should exist."

        loaded_model = load_model(model_path)
        print("[PASS] Model saved and loaded.")

        # 5) Prediction test (using loaded model)
        prediction = predict_complaint(
            "Garbage is overflowing near the market",
            model=loaded_model,
        )
        assert prediction["category"] in CATEGORIES
        assert 0.0 <= prediction["confidence"] <= 1.0
        assert "cleaned_text" in prediction
        print(
            "[PASS] Prediction returned valid result "
            f"(category={prediction['category']}, confidence={prediction['confidence']:.4f})."
        )

        # 6) Empty input validation
        try:
            predict_complaint("   ", model=loaded_model)
            raise AssertionError("Empty text should raise ValueError.")
        except ValueError:
            print("[PASS] Empty complaint text correctly raised ValueError.")

    print("\nAll NLP tests passed.")


if __name__ == "__main__":
    run_tests()


def test_run():
    run_tests()

