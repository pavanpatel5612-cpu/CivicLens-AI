"""Detection visualization helpers.

This file draws bounding boxes and labels on images.
It saves annotated images for the dashboard.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _get_cv2():
    try:
        import cv2  # type: ignore
    except Exception as e:
        raise ImportError(
            "OpenCV (cv2) is not available. Install opencv-python-headless (recommended for servers) "
            "or opencv-python, then restart the app."
        ) from e
    return cv2


def draw_detections(image_bgr: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
    """Draw bounding boxes, labels, and confidence scores on an image.

    Args:
        image_bgr: OpenCV image (BGR).
        detections: List of detection dicts with label/confidence/bbox_xyxy.

    Returns:
        Annotated image copy (BGR).
    """
    cv2 = _get_cv2()
    annotated = image_bgr.copy()

    for det in detections:
        label = str(det.get("label", "object"))
        confidence = float(det.get("confidence", 0.0))
        bbox = det.get("bbox_xyxy", [0, 0, 0, 0])
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]

        # Draw rectangle and label background/text.
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 0), 2)
        text = f"{label} {confidence:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        text_y = max(y1, text_h + 8)
        cv2.rectangle(
            annotated,
            (x1, text_y - text_h - 8),
            (x1 + text_w + 4, text_y + baseline - 4),
            (0, 200, 0),
            -1,
        )
        cv2.putText(
            annotated,
            text,
            (x1 + 2, text_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    return annotated


def save_annotated_image(
    image_bgr: np.ndarray,
    original_filename: str,
    output_dir: str | Path,
) -> Path:
    """Save annotated image to disk and return the saved path."""
    cv2 = _get_cv2()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    original = Path(original_filename)
    output_path = out_dir / f"{original.stem}_annotated{original.suffix or '.jpg'}"
    ok = cv2.imwrite(str(output_path), image_bgr)
    if not ok:
        raise ValueError(f"Failed to save annotated image to: {output_path}")
    return output_path
