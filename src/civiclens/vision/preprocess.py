"""Image preprocessing helpers (OpenCV).

This file reads and validates images before detection.
It uses OpenCV for basic image loading/checks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def _get_cv2():
    """Import OpenCV lazily so the rest of the app can run without cv2."""
    try:
        import cv2  # type: ignore
    except Exception as e:
        raise ImportError(
            "OpenCV (cv2) is not available. Install opencv-python-headless (recommended for servers) "
            "or opencv-python, then restart the app."
        ) from e
    return cv2


def validate_image_path(image_path: str | Path) -> Path:
    """Validate that an image path exists and has a supported extension."""
    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    if not path.is_file():
        raise ValueError(f"Image path is not a file: {path}")

    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format '{path.suffix}'. "
            f"Supported formats: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}"
        )

    return path


def validate_video_path(video_path: str | Path) -> Path:
    """Validate that a video path exists and has a supported extension."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Video path is not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported video format '{path.suffix}'. "
            f"Supported formats: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}"
        )
    return path


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image from disk using OpenCV (BGR format).

    Raises clear errors for invalid/missing images.
    """
    cv2 = _get_cv2()
    path = validate_image_path(image_path)
    image = cv2.imread(str(path))

    if image is None:
        # cv2.imread returns None when file exists but cannot be decoded.
        raise ValueError(f"Could not read image file (invalid or corrupted): {path}")

    return image


def to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert OpenCV BGR image to RGB."""
    cv2 = _get_cv2()
    if image_bgr is None or not isinstance(image_bgr, np.ndarray):
        raise ValueError("image_bgr must be a valid numpy image array.")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
