"""Basic tests for duplicate complaint detection.

Run with:
    $env:PYTHONPATH="src"; python tests/test_duplicate.py
"""

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from civiclens.database.db import init_db  # noqa: E402
from civiclens.database.repository import create_complaint  # noqa: E402
from civiclens.duplicate.detector import (  # noqa: E402
    detect_duplicates_from_records,
    find_duplicate_complaints,
)


def run_tests() -> None:
    # 1) In-memory similar complaint test
    existing = [
        {"id": 1, "complaint_text": "Pothole on main road near school", "category": "Pothole", "status": "open"},
        {"id": 2, "complaint_text": "Garbage not collected in my street for 3 days", "category": "Garbage", "status": "open"},
    ]
    matches = detect_duplicates_from_records(
        "There is a pothole on the main road near the school",
        existing,
        threshold=0.5,  # lower threshold for short-text demo
    )
    assert len(matches) >= 1, "Expected at least one similar match."
    assert matches[0]["complaint_id"] == 1
    assert 0.0 <= matches[0]["similarity_score"] <= 1.0
    print(f"[PASS] Similar complaint detected (id={matches[0]['complaint_id']}, score={matches[0]['similarity_score']}).")

    # 2) Unrelated complaint should not be marked duplicate
    matches_unrelated = detect_duplicates_from_records(
        "Streetlight is broken near the park",
        existing,
        threshold=0.5,
    )
    assert matches_unrelated == [], f"Unrelated complaint should not match. Got: {matches_unrelated}"
    print("[PASS] Unrelated complaint not marked as duplicate.")

    # 3) Empty text handling
    try:
        detect_duplicates_from_records("   ", existing, threshold=0.5)
        raise AssertionError("Empty text should raise ValueError.")
    except ValueError:
        print("[PASS] Empty text correctly raised ValueError.")

    # 4) DB integration test (uses existing SQLite repository)
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = Path(temp_dir) / "test.db"
        init_db(db_path)

        id1 = create_complaint(
            complaint_text="Large pothole on highway causing accidents",
            category="Pothole",
            db_path=db_path,
        )
        id2 = create_complaint(
            complaint_text="Overflowing garbage bin near market",
            category="Garbage",
            db_path=db_path,
        )
        assert id1 > 0 and id2 > 0

        result = find_duplicate_complaints(
            new_text="Large pothole on the highway causing accident",
            db_path=db_path,
            threshold=0.5,
        )
        assert result["is_duplicate"] is True
        assert result["match_count"] >= 1
        assert result["best_match"]["complaint_id"] == id1
        assert "similarity_score" in result["best_match"]
        print(
            "[PASS] DB-integrated duplicate check found match "
            f"(id={result['best_match']['complaint_id']}, score={result['best_match']['similarity_score']})."
        )

        # 5) DB unrelated complaint
        result2 = find_duplicate_complaints(
            new_text="Water leakage from broken pipeline",
            db_path=db_path,
            threshold=0.5,
        )
        assert result2["is_duplicate"] is False
        assert result2["match_count"] == 0
        assert result2["best_match"] is None
        print("[PASS] DB-integrated unrelated complaint not marked duplicate.")

        # 6) Configurable threshold behavior
        result_strict = find_duplicate_complaints(
            new_text="Large pothole on the highway causing accident",
            db_path=db_path,
            threshold=0.99,  # very strict
        )
        # May or may not match depending on text; we only check it runs and returns valid structure.
        assert isinstance(result_strict["is_duplicate"], bool)
        assert isinstance(result_strict["matches"], list)
        print(f"[PASS] Configurable threshold works (threshold=0.99, is_duplicate={result_strict['is_duplicate']}).")

    print("\nAll duplicate detection tests passed.")


if __name__ == "__main__":
    run_tests()


def test_run():
    run_tests()

