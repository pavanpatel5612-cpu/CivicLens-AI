"""Dashboard helper functions.

This file contains small functions used by the Streamlit dashboard.
Keeping logic here makes the UI code cleaner and easier to test.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from civiclens.config import DB_PATH, DEFAULT_STATUS, YOLO_CONFIDENCE_THRESHOLD, YOLO_MODEL_PATH
from civiclens.database.db import init_db
from civiclens.database.repository import (
    create_complaint,
    get_all_complaints,
    get_complaint_by_id,
    update_complaint,
)
from civiclens.duplicate.detector import find_duplicate_complaints
from civiclens.nlp.classifier import load_model as load_nlp_model
from civiclens.nlp.classifier import predict_complaint as predict_complaint_category
from civiclens.priority.scorer import calculate_priority_score
from civiclens.severity.model import load_severity_model, predict_severity
from civiclens.vision.detector import detect_objects_in_image, detect_objects_in_video


# Simple default values used when the user does not provide them in the form.
# These are transparent assumptions (not fake predictions).
DEFAULT_COMPLAINT_FREQUENCY = 1
DEFAULT_PUBLIC_RISK = 5
DEFAULT_DURATION_DAYS = 1


def ensure_database(db_path: str | Path = DB_PATH) -> None:
    """Make sure the database and tables exist."""
    init_db(db_path)


def get_dashboard_stats(db_path: str | Path = DB_PATH) -> dict[str, int]:
    """Calculate overview stats from real database records."""
    complaints = get_all_complaints(db_path=db_path)
    total = len(complaints)
    pending = sum(1 for c in complaints if (c.get("status") or "").lower() in {"open", "in_progress"})
    resolved = sum(1 for c in complaints if (c.get("status") or "").lower() in {"resolved", "closed"})
    high_priority = sum(1 for c in complaints if (c.get("priority_score") or 0) >= 70)
    return {
        "total": total,
        "pending": pending,
        "resolved": resolved,
        "high_priority": high_priority,
    }


def load_models() -> dict[str, Any]:
    """Load NLP and severity models.

    Returns a dict with model objects or error messages.
    The dashboard uses this to show clear status instead of crashing.
    """
    status: dict[str, Any] = {"nlp_model": None, "severity_model": None, "errors": []}

    try:
        status["nlp_model"] = load_nlp_model()
    except Exception as e:
        status["errors"].append(f"NLP model not available: {e}")

    try:
        status["severity_model"] = load_severity_model()
    except Exception as e:
        status["errors"].append(f"Severity model not available: {e}")

    return status


def analyze_complaint(
    complaint_text: str,
    category_override: str | None = None,
    complaint_frequency: int = DEFAULT_COMPLAINT_FREQUENCY,
    public_risk: int = DEFAULT_PUBLIC_RISK,
    duration_days: int = DEFAULT_DURATION_DAYS,
    nlp_model: Any | None = None,
    severity_model: Any | None = None,
    db_path: str | Path = DB_PATH,
) -> dict[str, Any]:
    """Run complaint analysis using existing modules.

    Steps:
    1. Predict category (NLP model) unless user overrides.
    2. Predict severity (ML model) using category + inputs.
    3. Calculate custom priority score.
    4. Check duplicates against SQLite records.

    Returns a structured result dictionary.
    """
    if not complaint_text or not complaint_text.strip():
        raise ValueError("Complaint text cannot be empty.")

    result: dict[str, Any] = {"complaint_text": complaint_text.strip()}

    # 1) Category prediction (real ML model)
    if category_override:
        result["category"] = category_override
        result["category_confidence"] = None
        result["category_source"] = "manual"
    else:
        cat_pred = predict_complaint_category(complaint_text, model=nlp_model)
        result["category"] = cat_pred["category"]
        result["category_confidence"] = cat_pred["confidence"]
        result["category_source"] = "ml_model"

    # 2) Severity prediction (real ML model)
    sev_pred = predict_severity(
        category=result["category"],
        complaint_frequency=complaint_frequency,
        public_risk=public_risk,
        duration_days=duration_days,
        model=severity_model,
    )
    result["severity"] = sev_pred["severity"]
    result["severity_confidence"] = sev_pred["confidence"]

    # 3) Custom priority score (transparent formula)
    priority = calculate_priority_score(
        severity=result["severity"],
        complaint_frequency=complaint_frequency,
        public_risk=public_risk,
        duration_days=duration_days,
    )
    result["priority_score"] = priority["priority_score"]
    result["priority_level"] = priority["priority_level"]
    result["priority_breakdown"] = priority

    # 4) Duplicate detection (TF-IDF + cosine similarity against DB)
    duplicate = find_duplicate_complaints(
        new_text=complaint_text,
        db_path=db_path,
        category=result["category"],
    )
    result["duplicate"] = duplicate

    # Inputs used (for transparency)
    result["inputs"] = {
        "complaint_frequency": complaint_frequency,
        "public_risk": public_risk,
        "duration_days": duration_days,
    }
    return result


def save_complaint_from_analysis(
    analysis: dict[str, Any],
    image_path: str | None = None,
    status: str = DEFAULT_STATUS,
    db_path: str | Path = DB_PATH,
) -> int:
    """Save analyzed complaint into SQLite."""
    return create_complaint(
        complaint_text=analysis["complaint_text"],
        category=analysis.get("category"),
        image_path=image_path,
        severity=analysis.get("severity"),
        priority_score=analysis.get("priority_score"),
        status=status,
        db_path=db_path,
    )


def list_complaints(
    db_path: str | Path = DB_PATH,
    status: str | None = None,
    category: str | None = None,
    search_text: str | None = None,
) -> list[dict[str, Any]]:
    """List complaints with simple filters (applied in Python for clarity)."""
    complaints = get_all_complaints(db_path=db_path)

    if status and status != "All":
        complaints = [c for c in complaints if c.get("status") == status]

    if category and category != "All":
        complaints = [c for c in complaints if c.get("category") == category]

    if search_text:
        q = search_text.strip().lower()
        complaints = [
            c for c in complaints
            if q in (c.get("complaint_text") or "").lower()
            or q in str(c.get("id") or "").lower()
        ]

    # Sort by priority score (highest first), then newest.
    complaints.sort(key=lambda c: (c.get("priority_score") is None, -(c.get("priority_score") or 0), -(c.get("id") or 0)))
    return complaints


def update_complaint_status(
    complaint_id: int,
    new_status: str,
    db_path: str | Path = DB_PATH,
) -> bool:
    """Update only the status of a complaint."""
    return update_complaint(complaint_id, db_path=db_path, status=new_status)


def get_complaint_details(complaint_id: int, db_path: str | Path = DB_PATH) -> dict[str, Any] | None:
    """Fetch a complaint by ID."""
    return get_complaint_by_id(complaint_id, db_path=db_path)


def run_image_analysis(
    image_path: str | Path,
    conf_threshold: float = YOLO_CONFIDENCE_THRESHOLD,
    model_path: str | Path = YOLO_MODEL_PATH,
) -> dict[str, Any]:
    """Run existing YOLO detection pipeline and return actual results."""
    return detect_objects_in_image(
        image_path=image_path,
        model_path=model_path,
        conf_threshold=conf_threshold,
        save_output=True,
    )


def run_video_analysis(
    video_path: str | Path,
    conf_threshold: float = YOLO_CONFIDENCE_THRESHOLD,
    model_path: str | Path = YOLO_MODEL_PATH,
    frame_stride: int = 5,
    max_frames: int = 30,
) -> dict[str, Any]:
    """Run YOLO detection on sampled video frames (lightweight demo)."""
    return detect_objects_in_video(
        video_path=video_path,
        model_path=model_path,
        conf_threshold=conf_threshold,
        frame_stride=frame_stride,
        max_frames=max_frames,
    )


def get_category_counts(db_path: str | Path = DB_PATH) -> dict[str, int]:
    """Count complaints by category from DB."""
    counts: dict[str, int] = {}
    for c in get_all_complaints(db_path=db_path):
        cat = c.get("category") or "Uncategorized"
        counts[cat] = counts.get(cat, 0) + 1
    return counts


def get_severity_counts(db_path: str | Path = DB_PATH) -> dict[str, int]:
    """Count complaints by severity from DB."""
    counts: dict[str, int] = {"Low": 0, "Medium": 0, "High": 0, "Unknown": 0}
    for c in get_all_complaints(db_path=db_path):
        sev = c.get("severity") or "Unknown"
        if sev not in counts:
            counts[sev] = 0
        counts[sev] += 1
    return counts


def get_priority_counts(db_path: str | Path = DB_PATH) -> dict[str, int]:
    """Count complaints by priority level from DB (derived from score)."""
    counts = {"Low": 0, "Medium": 0, "High": 0, "Unknown": 0}
    for c in get_all_complaints(db_path=db_path):
        score = c.get("priority_score")
        if score is None:
            counts["Unknown"] += 1
        elif score >= 70:
            counts["High"] += 1
        elif score >= 40:
            counts["Medium"] += 1
        else:
            counts["Low"] += 1
    return counts


