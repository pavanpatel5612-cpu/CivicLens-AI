"""Train and evaluate the complaint classifier.

This script:
1. Loads the labeled sample dataset.
2. Splits data into train/test sets (stratified).
3. Trains a TF-IDF + Logistic Regression model.
4. Prints actual evaluation metrics.
5. Saves the trained model and a JSON evaluation report.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running as: python scripts/train_nlp.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from civiclens.nlp.classifier import train_and_evaluate  # noqa: E402
from civiclens.nlp.labels import CATEGORIES  # noqa: E402


def main() -> None:
    data_path = PROJECT_ROOT / "data" / "samples" / "complaints_sample.csv"
    model_path = PROJECT_ROOT / "models" / "nlp" / "complaint_classifier.joblib"
    report_path = PROJECT_ROOT / "outputs" / "reports" / "nlp_evaluation_report.json"

    results = train_and_evaluate(
        data_path=data_path,
        model_path=model_path,
        test_size=0.25,
        random_state=42,
    )

    # Prepare a JSON-serializable report (no fake metrics; all from this run).
    report = {
        "dataset_path": str(data_path),
        "model_path": str(model_path),
        "num_samples": results["num_samples"],
        "category_counts": results["category_counts"],
        "train_size": len(results["X_train"]),
        "test_size": len(results["X_test"]),
        "split": {
            "method": "train_test_split",
            "test_size": 0.25,
            "random_state": 42,
            "stratified": True,
        },
        "metrics": {
            "accuracy": results["accuracy"],
            "precision_weighted": results["precision"],
            "recall_weighted": results["recall"],
            "f1_weighted": results["f1_score"],
        },
        "labels_order": CATEGORIES,
        "confusion_matrix": results["confusion_matrix"].tolist(),
        "classification_report": results["report"],
        "notes": [
            "Dataset is a small synthetic/demo set clearly labeled in CSV (source=synthetic_demo).",
            "Metrics are from a single stratified train/test split and may vary on other data.",
        ],
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== NLP Complaint Classifier Evaluation (Actual) ===")
    print(f"Dataset: {data_path}")
    print(f"Samples: {report['num_samples']} | Categories: {report['category_counts']}")
    print(f"Train/Test: {report['train_size']}/{report['test_size']} (stratified)")
    print(f"Accuracy:  {report['metrics']['accuracy']:.4f}")
    print(f"Precision: {report['metrics']['precision_weighted']:.4f} (weighted)")
    print(f"Recall:    {report['metrics']['recall_weighted']:.4f} (weighted)")
    print(f"F1-score:  {report['metrics']['f1_weighted']:.4f} (weighted)")
    print("\nClassification report:")
    print(report["classification_report"])
    print("Confusion matrix (rows=true, cols=pred, order=" + str(CATEGORIES) + "):")
    print(results["confusion_matrix"])
    print(f"\nSaved model: {model_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
