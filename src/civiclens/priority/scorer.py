"""Priority scoring.

This file calculates a priority score (0-100) using a clear, explainable formula.

Required weighted formula:
- Severity         = 40%
- Complaint frequency = 30%
- Public risk      = 20%
- Duration         = 10%

All inputs are normalized to a 0-100 scale before applying weights.
"""

from __future__ import annotations

from typing import Any

from civiclens.severity.features import normalize_to_100


# Weight for each factor (must add up to 1.0).
WEIGHTS = {
    "severity": 0.40,
    "complaint_frequency": 0.30,
    "public_risk": 0.20,
    "duration": 0.10,
}

# Map severity labels to a 0-100 scale.
SEVERITY_TO_SCORE = {
    "Low": 25.0,
    "Medium": 60.0,
    "High": 100.0,
}


def severity_to_normalized_score(severity: str) -> float:
    """Convert severity label to normalized score (0-100)."""
    if severity not in SEVERITY_TO_SCORE:
        raise ValueError(f"Unsupported severity '{severity}'. Allowed: {list(SEVERITY_TO_SCORE.keys())}")
    return SEVERITY_TO_SCORE[severity]


def priority_level_from_score(score: float) -> str:
    """Convert numeric priority score (0-100) to Low/Medium/High."""
    if score >= 70:
        return "High"
    if score >= 40:
        return "Medium"
    return "Low"


def calculate_priority_score(
    severity: str,
    complaint_frequency: int | float,
    public_risk: int | float,
    duration_days: int | float,
) -> dict[str, Any]:
    """Calculate priority score and level.

    Math (step by step):
    1. Normalize each input to 0-100:
       - severity_norm: Low=25, Medium=60, High=100
       - frequency_norm = ((freq - min_freq) / (max_freq - min_freq)) * 100
       - risk_norm      = ((risk - min_risk) / (max_risk - min_risk)) * 100
       - duration_norm  = ((days - min_days) / (max_days - min_days)) * 100
    2. Apply weights (total 100%):
       priority = severity_norm*0.40 + frequency_norm*0.30 + risk_norm*0.20 + duration_norm*0.10
    3. Clamp result to 0-100 and map to Low/Medium/High.

    Normalization ranges used (simple, documented assumptions):
    - complaint_frequency: 0 to 20 reports
    - public_risk: 1 to 10
    - duration_days: 0 to 30 days
    Values outside ranges are clamped by normalize_to_100().
    """
    severity_norm = severity_to_normalized_score(severity)
    frequency_norm = normalize_to_100(float(complaint_frequency), 0.0, 20.0)
    risk_norm = normalize_to_100(float(public_risk), 1.0, 10.0)
    duration_norm = normalize_to_100(float(duration_days), 0.0, 30.0)

    # Weighted sum (weights add to 1.0, so result stays on 0-100 scale)
    priority_score = (
        (severity_norm * WEIGHTS["severity"])
        + (frequency_norm * WEIGHTS["complaint_frequency"])
        + (risk_norm * WEIGHTS["public_risk"])
        + (duration_norm * WEIGHTS["duration"])
    )

    # Safety clamp (should already be in range)
    priority_score = max(0.0, min(100.0, priority_score))
    priority_level = priority_level_from_score(priority_score)

    return {
        "priority_score": round(priority_score, 2),
        "priority_level": priority_level,
        "normalized_inputs": {
            "severity": round(severity_norm, 2),
            "complaint_frequency": round(frequency_norm, 2),
            "public_risk": round(risk_norm, 2),
            "duration_days": round(duration_norm, 2),
        },
        "weights_percent": {
            "severity": 40,
            "complaint_frequency": 30,
            "public_risk": 20,
            "duration": 10,
        },
        "formula": "priority = severity_norm*0.40 + frequency_norm*0.30 + risk_norm*0.20 + duration_norm*0.10",
    }
