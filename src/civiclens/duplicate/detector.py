"""Duplicate complaint detector.

This file compares a new complaint with existing complaints.
It uses TF-IDF + cosine similarity to find likely duplicates.

Important:
- This uses text similarity only (simple and explainable).
- A configurable threshold decides what counts as a duplicate.
- It returns matching IDs and similarity scores (no fake results).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sklearn.metrics.pairwise import cosine_similarity

from civiclens.config import DUPLICATE_SIMILARITY_THRESHOLD
from civiclens.database.repository import get_all_complaints
from civiclens.duplicate.vectorizer import build_vectorizer
from civiclens.nlp.preprocess import clean_text
from civiclens.utils.logging import get_logger

logger = get_logger(__name__)


def detect_duplicates_from_records(
    new_text: str,
    existing_complaints: list[dict[str, Any]],
    threshold: float = DUPLICATE_SIMILARITY_THRESHOLD,
) -> list[dict[str, Any]]:
    """Find similar complaints from an in-memory list.

    Args:
        new_text: New complaint text.
        existing_complaints: List of complaint dicts (must contain 'id' and 'complaint_text').
        threshold: Similarity score (0-1). Matches >= threshold are returned.

    Returns:
        List of matches sorted by similarity (highest first). Each item:
        {
            "complaint_id": int,
            "similarity_score": float,
            "complaint_text": str,
            "category": str | None,
            "status": str | None
        }
    """
    if not new_text or not new_text.strip():
        raise ValueError("Complaint text cannot be empty.")

    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")

    # Clean and keep only valid existing records.
    cleaned_new = clean_text(new_text)
    valid_records: list[dict[str, Any]] = []
    existing_texts: list[str] = []

    for record in existing_complaints:
        text = (record.get("complaint_text") or "").strip()
        if not text:
            continue
        valid_records.append(record)
        existing_texts.append(text)

    if not valid_records:
        return []

    # Vectorize existing complaints and the new complaint together.
    # This puts them in the same TF-IDF feature space for a fair comparison.
    vectorizer = build_vectorizer()
    existing_matrix = vectorizer.fit_transform(existing_texts)
    new_matrix = vectorizer.transform([cleaned_new])

    # Cosine similarity returns values from 0 (unrelated) to 1 (very similar).
    similarities = cosine_similarity(new_matrix, existing_matrix)[0]

    matches: list[dict[str, Any]] = []
    for record, score in zip(valid_records, similarities):
        sim = float(score)
        if sim >= float(threshold):
            matches.append(
                {
                    "complaint_id": int(record["id"]),
                    "similarity_score": round(sim, 4),
                    "complaint_text": record.get("complaint_text"),
                    "category": record.get("category"),
                    "status": record.get("status"),
                }
            )

    # Highest similarity first.
    matches.sort(key=lambda item: item["similarity_score"], reverse=True)
    return matches


def find_duplicate_complaints(
    new_text: str,
    db_path: str | Path | None = None,
    threshold: float | None = None,
    category: str | None = None,
) -> dict[str, Any]:
    """Check a new complaint against complaints stored in the SQLite database.

    Args:
        new_text: New complaint text.
        db_path: Optional DB path (useful for tests).
        threshold: Optional similarity threshold (defaults to config value).
        category: Optional category filter (compare only within same category).

    Returns:
        Dictionary with duplicate check result.
    """
    if not new_text or not new_text.strip():
        raise ValueError("Complaint text cannot be empty.")

    use_threshold = DUPLICATE_SIMILARITY_THRESHOLD if threshold is None else float(threshold)

    complaints = get_all_complaints(db_path=db_path)

    # Optional filter: compare within same category to reduce false matches.
    if category:
        complaints = [c for c in complaints if c.get("category") == category]

    matches = detect_duplicates_from_records(
        new_text=new_text,
        existing_complaints=complaints,
        threshold=use_threshold,
    )

    result = {
        "is_duplicate": len(matches) > 0,
        "threshold": use_threshold,
        "match_count": len(matches),
        "matches": matches,
        "best_match": matches[0] if matches else None,
    }

    logger.info(
        "Duplicate check completed (is_duplicate=%s, match_count=%s, threshold=%.2f)",
        result["is_duplicate"],
        result["match_count"],
        use_threshold,
    )
    return result
