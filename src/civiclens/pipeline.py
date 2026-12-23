"""End-to-end pipeline.

This module connects the main CivicLens modules in one place:
- NLP category prediction
- severity prediction
- duplicate detection
- priority scoring
- optional SQLite save

The dashboard/services can call this pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from civiclens.database.repository import create_complaint
from civiclens.duplicate.detector import find_duplicate_complaints
from civiclens.nlp.classifier import predict_complaint as predict_complaint_category
from civiclens.priority.scorer import calculate_priority_score
from civiclens.severity.model import predict_severity


def run_complaint_pipeline(
    complaint_text: str,
    *,
    category_override: str | None = None,
    complaint_frequency: int = 1,
    public_risk: int = 5,
    duration_days: int = 1,
    image_path: str | None = None,
    save_to_db: bool = False,
    status: str = "open",
    db_path: str | Path | None = None,
    nlp_model: Any | None = None,
    severity_model: Any | None = None,
) -> dict[str, Any]:
    """Run the full complaint-analysis pipeline.

    Returns a dictionary with category, severity, priority, duplicate info,
    and optionally the saved complaint ID.
    """
    if not complaint_text or not complaint_text.strip():
        raise ValueError("Complaint text cannot be empty.")

    text = complaint_text.strip()

    # 1) Category prediction (or manual override)
    if category_override:
        category = category_override
        category_confidence = None
        category_source = "manual"
    else:
        cat = predict_complaint_category(text, model=nlp_model)
        category = cat["category"]
        category_confidence = cat["confidence"]
        category_source = "ml_model"

    # 2) Severity prediction
    sev = predict_severity(
        category=category,
        complaint_frequency=complaint_frequency,
        public_risk=public_risk,
        duration_days=duration_days,
        model=severity_model,
    )

    # 3) Duplicate detection
    duplicate = find_duplicate_complaints(text, db_path=db_path, category=category)

    # 4) Priority scoring
    priority = calculate_priority_score(
        severity=sev["severity"],
        complaint_frequency=complaint_frequency,
        public_risk=public_risk,
        duration_days=duration_days,
    )

    result: dict[str, Any] = {
        "complaint_text": text,
        "category": category,
        "category_confidence": category_confidence,
        "category_source": category_source,
        "severity": sev["severity"],
        "severity_confidence": sev["confidence"],
        "priority_score": priority["priority_score"],
        "priority_level": priority["priority_level"],
        "priority_breakdown": priority,
        "duplicate": duplicate,
        "inputs": {
            "complaint_frequency": complaint_frequency,
            "public_risk": public_risk,
            "duration_days": duration_days,
        },
        "image_path": image_path,
        "saved_complaint_id": None,
    }

    # 5) Optional DB save
    if save_to_db:
        complaint_id = create_complaint(
            complaint_text=text,
            category=category,
            image_path=image_path,
            severity=sev["severity"],
            priority_score=priority["priority_score"],
            status=status,
            db_path=db_path,
        )
        result["saved_complaint_id"] = complaint_id

    return result
