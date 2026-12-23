"""Database repository (CRUD).

This file contains functions to save and fetch complaints/results.
The rest of the app will use these functions instead of raw SQL everywhere.
"""

import sqlite3
from pathlib import Path
from typing import Any

from civiclens.config import DEFAULT_STATUS
from civiclens.database.db import get_connection
from civiclens.utils.logging import get_logger

logger = get_logger(__name__)

# Columns that are allowed to be updated via update_complaint().
ALLOWED_UPDATE_FIELDS = {
    "complaint_text",
    "category",
    "image_path",
    "severity",
    "priority_score",
    "status",
}


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    """Convert a sqlite3.Row to a plain dictionary."""
    if row is None:
        return None
    return dict(row)


def create_complaint(
    complaint_text: str,
    category: str | None = None,
    image_path: str | None = None,
    severity: str | None = None,
    priority_score: float | None = None,
    status: str = DEFAULT_STATUS,
    db_path: str | Path | None = None,
) -> int:
    """Insert a new complaint into the database.

    Args:
        complaint_text: The complaint message (required).
        category: Complaint category (e.g., roads, sanitation). Optional for now.
        image_path: Path to an uploaded image (optional).
        severity: Predicted severity (optional, filled by severity module later).
        priority_score: Calculated priority score (optional, filled later).
        status: Complaint status (default: "open").
        db_path: Optional custom database path (useful for tests).

    Returns:
        The ID of the newly created complaint.

    Raises:
        ValueError: If complaint_text is empty.
        sqlite3.Error: If the database insert fails.
    """
    if not complaint_text or not complaint_text.strip():
        raise ValueError("complaint_text is required and cannot be empty.")

    query = """
        INSERT INTO complaints
            (complaint_text, category, image_path, severity, priority_score, status)
        VALUES (?, ?, ?, ?, ?, ?)
    """
    values = (
        complaint_text.strip(),
        category,
        image_path,
        severity,
        priority_score,
        status,
    )

    connection = get_connection(db_path)
    try:
        cursor = connection.cursor()
        cursor.execute(query, values)
        connection.commit()
        complaint_id = int(cursor.lastrowid)
        logger.info("Created complaint with id=%s", complaint_id)
        return complaint_id
    except sqlite3.Error as e:
        connection.rollback()
        logger.error("Failed to create complaint: %s", e)
        raise
    finally:
        connection.close()


def get_complaint_by_id(
    complaint_id: int,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Fetch a single complaint by its ID.

    Returns:
        A dictionary with complaint data, or None if not found.
    """
    query = "SELECT * FROM complaints WHERE id = ?"

    connection = get_connection(db_path)
    try:
        cursor = connection.cursor()
        cursor.execute(query, (complaint_id,))
        row = cursor.fetchone()
        return _row_to_dict(row)
    except sqlite3.Error as e:
        logger.error("Failed to fetch complaint id=%s: %s", complaint_id, e)
        raise
    finally:
        connection.close()


def get_all_complaints(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Fetch all complaints, newest first.

    Returns:
        A list of complaint dictionaries.
    """
    query = "SELECT * FROM complaints ORDER BY created_at DESC, id DESC"

    connection = get_connection(db_path)
    try:
        cursor = connection.cursor()
        cursor.execute(query)
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
    except sqlite3.Error as e:
        logger.error("Failed to fetch complaints: %s", e)
        raise
    finally:
        connection.close()


def update_complaint(
    complaint_id: int,
    db_path: str | Path | None = None,
    **fields: Any,
) -> bool:
    """Update fields of an existing complaint.

    Args:
        complaint_id: ID of the complaint to update.
        db_path: Optional custom database path.
        **fields: Columns to update (e.g., status="resolved", priority_score=80).

    Returns:
        True if a row was updated, False if the complaint was not found.

    Raises:
        ValueError: If no valid fields are provided.
        sqlite3.Error: If the database update fails.
    """
    if not fields:
        raise ValueError("No fields provided to update.")

    invalid_fields = set(fields.keys()) - ALLOWED_UPDATE_FIELDS
    if invalid_fields:
        raise ValueError(f"Invalid fields for update: {sorted(invalid_fields)}")

    # Build a safe parameterized SET clause (column names are validated above).
    set_clause = ", ".join([f"{field} = ?" for field in fields.keys()])
    values = list(fields.values()) + [complaint_id]
    query = f"UPDATE complaints SET {set_clause} WHERE id = ?"

    connection = get_connection(db_path)
    try:
        cursor = connection.cursor()
        cursor.execute(query, values)
        connection.commit()
        updated = cursor.rowcount > 0
        if updated:
            logger.info("Updated complaint id=%s fields=%s", complaint_id, list(fields.keys()))
        else:
            logger.warning("No complaint found to update (id=%s)", complaint_id)
        return updated
    except sqlite3.Error as e:
        connection.rollback()
        logger.error("Failed to update complaint id=%s: %s", complaint_id, e)
        raise
    finally:
        connection.close()


def delete_complaint(
    complaint_id: int,
    db_path: str | Path | None = None,
) -> bool:
    """Delete a complaint by ID.

    Returns:
        True if a row was deleted, False if the complaint was not found.
    """
    query = "DELETE FROM complaints WHERE id = ?"

    connection = get_connection(db_path)
    try:
        cursor = connection.cursor()
        cursor.execute(query, (complaint_id,))
        connection.commit()
        deleted = cursor.rowcount > 0
        if deleted:
            logger.info("Deleted complaint id=%s", complaint_id)
        else:
            logger.warning("No complaint found to delete (id=%s)", complaint_id)
        return deleted
    except sqlite3.Error as e:
        connection.rollback()
        logger.error("Failed to delete complaint id=%s: %s", complaint_id, e)
        raise
    finally:
        connection.close()
