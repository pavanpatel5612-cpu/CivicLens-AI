"""Input validation helpers.

This file checks user inputs (text, image path, etc.).
Validation prevents errors and confusing behavior.
"""

from __future__ import annotations

from pathlib import Path


def is_non_empty_text(value: str | None) -> bool:
    """Return True if value is a non-empty string after trimming spaces."""
    return isinstance(value, str) and value.strip() != ""


def validate_image_file_exists(path: str | Path) -> Path:
    """Check that a path exists and is a file."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Image file not found: {p}")
    return p
