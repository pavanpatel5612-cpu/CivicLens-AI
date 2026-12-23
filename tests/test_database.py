"""Basic tests for database operations.

These tests use a temporary SQLite database file so they do not affect real data.
Run with:
    $env:PYTHONPATH="src"; python tests/test_database.py
"""

import os
import sys
import tempfile
from pathlib import Path

# Add src/ to Python path so "civiclens" can be imported when running directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from civiclens.database.db import init_db  # noqa: E402
from civiclens.database.repository import (  # noqa: E402
    create_complaint,
    delete_complaint,
    get_all_complaints,
    get_complaint_by_id,
    update_complaint,
)


def run_tests() -> None:
    """Run basic CRUD tests against a temporary database."""
    # Create a temporary database file for testing.
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = Path(temp_dir) / "test_civiclens.db"

        # 1) Initialize database (creates tables)
        init_db(db_path)
        assert db_path.exists(), "Database file should be created."
        print("[PASS] Database initialized and file created.")

        # 2) Create a complaint
        complaint_id = create_complaint(
            complaint_text="Pothole on main road near school",
            category="roads",
            image_path="data/samples/pothole.jpg",
            status="open",
            db_path=db_path,
        )
        assert isinstance(complaint_id, int) and complaint_id > 0
        print(f"[PASS] Created complaint (id={complaint_id}).")

        # 3) Read the complaint by ID
        complaint = get_complaint_by_id(complaint_id, db_path=db_path)
        assert complaint is not None, "Complaint should exist."
        assert complaint["complaint_text"] == "Pothole on main road near school"
        assert complaint["category"] == "roads"
        assert complaint["image_path"] == "data/samples/pothole.jpg"
        assert complaint["severity"] is None  # not predicted yet
        assert complaint["priority_score"] is None  # not calculated yet
        assert complaint["status"] == "open"
        assert complaint["created_at"] is not None
        print("[PASS] Read complaint by ID and verified fields.")

        # 4) Update the complaint
        updated = update_complaint(
            complaint_id,
            db_path=db_path,
            severity="High",
            priority_score=85.5,
            status="in_progress",
        )
        assert updated is True, "Update should return True for existing complaint."
        updated_complaint = get_complaint_by_id(complaint_id, db_path=db_path)
        assert updated_complaint["severity"] == "High"
        assert updated_complaint["priority_score"] == 85.5
        assert updated_complaint["status"] == "in_progress"
        print("[PASS] Updated complaint and verified changes.")

        # 5) Create another complaint and list all
        create_complaint(
            complaint_text="Garbage not collected for 3 days",
            category="sanitation",
            db_path=db_path,
        )
        all_complaints = get_all_complaints(db_path=db_path)
        assert len(all_complaints) == 2, "Should have 2 complaints."
        print(f"[PASS] Listed all complaints (count={len(all_complaints)}).")

        # 6) Delete a complaint
        deleted = delete_complaint(complaint_id, db_path=db_path)
        assert deleted is True, "Delete should return True for existing complaint."
        missing = get_complaint_by_id(complaint_id, db_path=db_path)
        assert missing is None, "Deleted complaint should not be found."
        print("[PASS] Deleted complaint and verified it is gone.")

        # 7) Basic validation/error handling check
        try:
            create_complaint(complaint_text="   ", db_path=db_path)
            raise AssertionError("Empty complaint_text should raise ValueError.")
        except ValueError:
            print("[PASS] Empty complaint_text correctly raised ValueError.")

    print("\nAll database tests passed.")


if __name__ == "__main__":
    run_tests()


def test_run():
    run_tests()

