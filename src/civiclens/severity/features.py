"""Severity feature engineering.

This file turns complaint details into ML features.
Features used (simple and explainable):
- category (complaint type)
- complaint_frequency (how many times similar issue reported)
- public_risk (1-10 scale)
- duration_days (how long issue has existed)

It also includes a small helper to normalize values to a 0-100 scale.
"""

from __future__ import annotations

from typing import Any

# Categories supported by the project (kept in sync with NLP labels).
CATEGORIES = ["Pothole", "Garbage", "Drainage", "Road Damage"]


def clamp(value: float, min_value: float, max_value: float) -> float:
    """Limit a value to a range [min_value, max_value]."""
    return max(min_value, min(max_value, value))


def normalize_to_100(value: float, min_value: float, max_value: float) -> float:
    """Normalize a value to 0-100.

    Formula:
        normalized = ((value - min_value) / (max_value - min_value)) * 100

    If min_value == max_value, return 0 to avoid division by zero.
    The result is clamped to [0, 100].
    """
    if max_value == min_value:
        return 0.0
    scaled = ((value - min_value) / (max_value - min_value)) * 100.0
    return clamp(scaled, 0.0, 100.0)


def build_severity_features(
    category: str,
    complaint_frequency: int | float,
    public_risk: int | float,
    duration_days: int | float,
) -> dict[str, Any]:
    """Build a feature dictionary for severity prediction.

    Args:
        category: Complaint category (Pothole/Garbage/Drainage/Road Damage).
        complaint_frequency: Number of similar complaints (0 or more).
        public_risk: Risk score (1-10, where 10 is most risky).
        duration_days: How many days the issue has existed (0 or more).

    Returns:
        Dictionary of features ready for the ML model.
    """
    if category not in CATEGORIES:
        raise ValueError(f"Unsupported category '{category}'. Allowed: {CATEGORIES}")

    # Convert inputs safely to numbers and clamp to reasonable ranges.
    freq = clamp(float(complaint_frequency), 0.0, 30.0)
    risk = clamp(float(public_risk), 1.0, 10.0)
    days = clamp(float(duration_days), 0.0, 60.0)

    # One-hot encode category (simple explicit encoding, easy for beginners).
    features: dict[str, Any] = {
        "complaint_frequency": freq,
        "public_risk": risk,
        "duration_days": days,
        "cat_pothole": 1 if category == "Pothole" else 0,
        "cat_garbage": 1 if category == "Garbage" else 0,
        "cat_drainage": 1 if category == "Drainage" else 0,
        "cat_road_damage": 1 if category == "Road Damage" else 0,
    }
    return features


def features_to_row(features: dict[str, Any]) -> list[float]:
    """Convert feature dict to a fixed-order numeric row for the ML model."""
    return [
        float(features["complaint_frequency"]),
        float(features["public_risk"]),
        float(features["duration_days"]),
        float(features["cat_pothole"]),
        float(features["cat_garbage"]),
        float(features["cat_drainage"]),
        float(features["cat_road_damage"]),
    ]


FEATURE_NAMES = [
    "complaint_frequency",
    "public_risk",
    "duration_days",
    "cat_pothole",
    "cat_garbage",
    "cat_drainage",
    "cat_road_damage",
]
