"""Basic tests for severity prediction and priority scoring.

Run with:
    $env:PYTHONPATH="src"; python tests/test_severity_priority.py
"""

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from civiclens.database.db import init_db  # noqa: E402
from civiclens.database.repository import create_complaint, get_complaint_by_id, update_complaint  # noqa: E402
from civiclens.priority.scorer import calculate_priority_score  # noqa: E402
from civiclens.severity.features import normalize_to_100  # noqa: E402
from civiclens.severity.model import (  # noqa: E402
    load_severity_dataset,
    load_severity_model,
    predict_severity,
    save_severity_model,
    train_severity_model,
)


DATA_PATH = PROJECT_ROOT / "data" / "samples" / "severity_sample.csv"


def run_tests() -> None:
    # 1) Normalization checks (0-100)
    assert normalize_to_100(0, 0, 20) == 0.0
    assert normalize_to_100(20, 0, 20) == 100.0
    assert normalize_to_100(10, 0, 20) == 50.0
    assert normalize_to_100(5, 1, 10) == (4 / 9) * 100  # within range
    # clamping
    assert normalize_to_100(50, 0, 20) == 100.0
    assert normalize_to_100(-5, 0, 20) == 0.0
    print("[PASS] Normalization to 0-100 works (including clamping).")

    # 2) Priority formula tests (manual/transparent scenarios)
    low = calculate_priority_score(
        severity="Low",
        complaint_frequency=1,
        public_risk=2,
        duration_days=1,
    )
    # severity_norm=25, freq_norm=5, risk_norm=11.11..., duration_norm=3.33...
    # score = 25*0.4 + 5*0.3 + 11.111*0.2 + 3.333*0.1 = 10 + 1.5 + 2.2222 + 0.3333 = 14.0555
    assert low["priority_level"] == "Low"
    assert 14.0 <= low["priority_score"] <= 14.2
    print(f"[PASS] Low scenario priority score={low['priority_score']} level={low['priority_level']}.")

    medium = calculate_priority_score(
        severity="Medium",
        complaint_frequency=8,
        public_risk=5,
        duration_days=10,
    )
    # severity_norm=60, freq_norm=40, risk_norm=44.44..., duration_norm=33.33...
    # score = 60*0.4 + 40*0.3 + 44.444*0.2 + 33.333*0.1 = 24 + 12 + 8.8888 + 3.3333 = 48.2221
    assert medium["priority_level"] == "Medium"
    assert 48.1 <= medium["priority_score"] <= 48.4
    print(f"[PASS] Medium scenario priority score={medium['priority_score']} level={medium['priority_level']}.")

    high = calculate_priority_score(
        severity="High",
        complaint_frequency=20,
        public_risk=10,
        duration_days=30,
    )
    # all normalized to 100 -> score = 100
    assert high["priority_score"] == 100.0
    assert high["priority_level"] == "High"
    print(f"[PASS] High scenario priority score={high['priority_score']} level={high['priority_level']}.")

    # 3) Dataset load
    X, y, rows = load_severity_dataset(DATA_PATH)
    assert len(X) == len(y) == 150
    assert set(y) == {"Low", "Medium", "High"}
    assert y.count("Low") == 50
    assert y.count("Medium") == 50
    assert y.count("High") == 50
    print(f"[PASS] Severity dataset loaded (rows={len(rows)}, classes balanced).")

    # 4) Train/test + prediction
    results = train_severity_model(X, y, test_size=0.25, random_state=42)
    model = results["model"]
    assert 0.0 <= results["accuracy"] <= 1.0
    assert len(results["X_train"]) == 112  # 75% of 150 = 112.5 -> sklearn split gives 112/38? depends
    assert len(results["X_test"]) == 38
    # But avoid brittle exactness across versions; check totals instead
    assert len(results["X_train"]) + len(results["X_test"]) == 150
    print(f"[PASS] Severity model trained (test_accuracy={results['accuracy']:.4f}, n_test={len(results['X_test'])}).")

    # 5) Save/load and predict
    with tempfile.TemporaryDirectory() as temp_dir:
        model_path = Path(temp_dir) / "severity_model.joblib"
        save_severity_model(model, model_path)
        loaded = load_severity_model(model_path)

        pred = predict_severity(
            category="Pothole",
            complaint_frequency=15,
            public_risk=9,
            duration_days=20,
            model=loaded,
        )
        assert pred["severity"] in {"Low", "Medium", "High"}
        assert 0.0 <= pred["confidence"] <= 1.0
        assert "features" in pred
        print(f"[PASS] Severity prediction works (severity={pred['severity']}, confidence={pred['confidence']:.4f}).")

        # 6) Integration with existing SQLite database (no DB foundation changes)
        db_path = Path(temp_dir) / "test.db"
        init_db(db_path)
        complaint_id = create_complaint(
            complaint_text="Large pothole near school",
            category="Pothole",
            db_path=db_path,
        )

        # Predict severity and calculate priority, then store in DB.
        severity_result = predict_severity(
            category="Pothole",
            complaint_frequency=12,
            public_risk=9,
            duration_days=14,
            model=loaded,
        )
        priority_result = calculate_priority_score(
            severity=severity_result["severity"],
            complaint_frequency=12,
            public_risk=9,
            duration_days=14,
        )

        updated = update_complaint(
            complaint_id,
            db_path=db_path,
            severity=severity_result["severity"],
            priority_score=priority_result["priority_score"],
        )
        assert updated is True

        stored = get_complaint_by_id(complaint_id, db_path=db_path)
        assert stored["severity"] == severity_result["severity"]
        assert stored["priority_score"] == priority_result["priority_score"]
        print(
            "[PASS] Integrated with SQLite DB "
            f"(severity={stored['severity']}, priority_score={stored['priority_score']})."
        )

    print("\nAll severity/priority tests passed.")


if __name__ == "__main__":
    run_tests()


def test_run():
    run_tests()

