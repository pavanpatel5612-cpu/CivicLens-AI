"""Integration tests for dashboard service layer.

These tests verify the Streamlit dashboard backend integration (services)
using the real local modules and a temporary SQLite database.

Run with:
    $env:PYTHONPATH="src"; python tests/test_dashboard_integration.py
"""

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from app.services import (  # noqa: E402
    analyze_complaint,
    ensure_database,
    get_category_counts,
    get_complaint_details,
    get_dashboard_stats,
    get_priority_counts,
    get_severity_counts,
    list_complaints,
    save_complaint_from_analysis,
    update_complaint_status,
)
from civiclens.database.db import init_db  # noqa: E402
from civiclens.nlp.classifier import load_model as load_nlp_model  # noqa: E402
from civiclens.severity.model import load_severity_model  # noqa: E402


def run_tests() -> None:
    # Use real trained models if present (created by previous module runs).
    nlp_model = load_nlp_model(PROJECT_ROOT / "models" / "nlp" / "complaint_classifier.joblib")
    severity_model = load_severity_model(PROJECT_ROOT / "models" / "severity" / "severity_model.joblib")
    print("[PASS] Loaded existing NLP and severity models for integration test.")

    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = Path(temp_dir) / "dashboard_test.db"
        ensure_database(db_path)

        # 1) Empty stats
        stats = get_dashboard_stats(db_path=db_path)
        assert stats == {"total": 0, "pending": 0, "resolved": 0, "high_priority": 0}
        print("[PASS] Empty dashboard stats computed from real DB.")

        # 2) Analyze complaint (uses real NLP + severity + priority + duplicate modules)
        analysis = analyze_complaint(
            complaint_text="There is a huge pothole near the school gate",
            complaint_frequency=10,
            public_risk=9,
            duration_days=14,
            nlp_model=nlp_model,
            severity_model=severity_model,
            db_path=db_path,
        )
        assert analysis["category"] in {"Pothole", "Garbage", "Drainage", "Road Damage"}
        assert analysis["severity"] in {"Low", "Medium", "High"}
        assert 0 <= analysis["priority_score"] <= 100
        assert "duplicate" in analysis
        print(
            "[PASS] Complaint analyzed via integrated modules "
            f"(category={analysis['category']}, severity={analysis['severity']}, priority={analysis['priority_score']})."
        )

        # 3) Save to DB
        complaint_id = save_complaint_from_analysis(analysis, image_path=None, status="open", db_path=db_path)
        assert complaint_id > 0
        saved = get_complaint_details(complaint_id, db_path=db_path)
        assert saved is not None
        assert saved["complaint_text"].startswith("There is a huge pothole")
        assert saved["severity"] == analysis["severity"]
        assert saved["priority_score"] == analysis["priority_score"]
        print(f"[PASS] Analyzed complaint saved to SQLite (id={complaint_id}).")

        # 4) Add second complaint and check filters/stats
        analysis2 = analyze_complaint(
            complaint_text="Garbage overflowing near market and smelling bad",
            complaint_frequency=3,
            public_risk=6,
            duration_days=5,
            nlp_model=nlp_model,
            severity_model=severity_model,
            db_path=db_path,
        )
        save_complaint_from_analysis(analysis2, image_path="outputs/uploads/example.jpg", status="open", db_path=db_path)

        stats2 = get_dashboard_stats(db_path=db_path)
        assert stats2["total"] == 2
        assert stats2["pending"] == 2
        assert stats2["resolved"] == 0
        print(f"[PASS] Dashboard stats updated from DB (total={stats2['total']}, pending={stats2['pending']}).")

        # 5) List/filter/update
        all_rows = list_complaints(db_path=db_path)
        assert len(all_rows) == 2
        pothole_rows = list_complaints(db_path=db_path, category="Pothole")
        assert len(pothole_rows) >= 1
        assert all(r["category"] == "Pothole" for r in pothole_rows)

        updated = update_complaint_status(complaint_id, "resolved", db_path=db_path)
        assert updated is True
        details = get_complaint_details(complaint_id, db_path=db_path)
        assert details["status"] == "resolved"
        print("[PASS] Complaint listing/filtering/status update works.")

        # 6) Analytics counts (from real DB data)
        cat_counts = get_category_counts(db_path=db_path)
        sev_counts = get_severity_counts(db_path=db_path)
        pr_counts = get_priority_counts(db_path=db_path)
        assert sum(cat_counts.values()) == 2
        assert sum(sev_counts.values()) == 2
        assert sum(pr_counts.values()) == 2
        print(f"[PASS] Analytics counts computed (categories={cat_counts}, severities={sev_counts}, priorities={pr_counts}).")

        # 7) Duplicate detection integration (same/similar complaint)
        dup_analysis = analyze_complaint(
            complaint_text="Huge pothole near school gate causing danger",
            complaint_frequency=10,
            public_risk=9,
            duration_days=14,
            nlp_model=nlp_model,
            severity_model=severity_model,
            db_path=db_path,
        )
        # Duplicate result is real; may or may not match depending on threshold/category.
        assert "is_duplicate" in dup_analysis["duplicate"]
        assert "matches" in dup_analysis["duplicate"]
        print(f"[PASS] Duplicate check integrated (is_duplicate={dup_analysis['duplicate']['is_duplicate']}, matches={dup_analysis['duplicate']['match_count']}).")

        # 8) Invalid input handling
        try:
            analyze_complaint(
                complaint_text="   ",
                nlp_model=nlp_model,
                severity_model=severity_model,
                db_path=db_path,
            )
            raise AssertionError("Empty complaint text should raise ValueError")
        except ValueError:
            print("[PASS] Empty complaint text rejected.")

    print("\nAll dashboard integration tests passed.")


if __name__ == "__main__":
    run_tests()


def test_run():
    run_tests()

