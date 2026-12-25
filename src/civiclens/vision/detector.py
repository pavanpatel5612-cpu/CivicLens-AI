"""Pothole and garbage detector (YOLO).

This file loads a YOLO model and runs detection on an image.
It returns labels, confidence scores, and bounding boxes.

IMPORTANT NOTE (honest limitation):
- Standard pretrained COCO YOLO models do NOT include "pothole" or "garbage".
- This module reports only classes the loaded model actually supports.
- For real pothole/garbage detection, train/use a custom YOLO model and update
  the configured model path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from civiclens.config import (
    VISION_OUTPUT_DIR,
    YOLO_CONFIDENCE_THRESHOLD,
    YOLO_MODEL_FALLBACK_NAME,
    YOLO_MODEL_PATH,
)
from civiclens.utils.logging import get_logger
from civiclens.vision.preprocess import (
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
    load_image,
    validate_image_path,
    validate_video_path,
)
from civiclens.vision.visualize import draw_detections, save_annotated_image

logger = get_logger(__name__)

# COCO pretrained models do not natively support these civic classes.
UNSUPPORTED_CIVIC_CLASSES = {"pothole", "garbage"}


def _get_model_class_names(model: Any) -> dict[int, str]:
    """Get class names from a loaded YOLO model."""
    names = getattr(model, "names", None)
    if names is None:
        return {}
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    # Ultralytics sometimes exposes names as a list.
    return {i: str(name) for i, name in enumerate(names)}


def load_yolo_model(model_path: str | Path = YOLO_MODEL_PATH, fallback_model_name: str | None = YOLO_MODEL_FALLBACK_NAME):
    """Load an Ultralytics YOLO model.

    Loading strategy (deployment-friendly):
    1. Use local model file if present (recommended for custom civic models).
    2. If missing, fall back to a compatible pretrained Ultralytics model name
       (default: yolov8n.pt). Ultralytics may download it on first use.

    This keeps the project functional for object-detection demos while making
    it clear that COCO-pretrained models do not detect pothole/garbage.
    """
    path = Path(model_path)

    try:
        from ultralytics import YOLO  # imported here so other modules can still work without ultralytics
    except ImportError as e:
        raise ImportError(
            "ultralytics is not installed. Install dependencies to use the vision module."
        ) from e

    # Prefer local file; fallback to pretrained model name when local file is absent.
    source = str(path) if path.exists() else (fallback_model_name or str(path))

    try:
        model = YOLO(source)
    except Exception as e:
        logger.error("Failed to load YOLO model from %s: %s", source, e)
        if not path.exists():
            raise FileNotFoundError(
                f"Local YOLO model file not found: {path} and fallback load failed ({e}). "
                "Check internet access for first-time pretrained model download or place a local .pt file."
            ) from e
        raise

    logger.info("YOLO model loaded (source=%s)", source)
    return model


def detect_objects_in_image(
    image_path: str | Path,
    model_path: str | Path = YOLO_MODEL_PATH,
    conf_threshold: float = YOLO_CONFIDENCE_THRESHOLD,
    save_output: bool = True,
    output_dir: str | Path = VISION_OUTPUT_DIR,
    model: Any | None = None,
) -> dict[str, Any]:
    """Run YOLO object detection on a civic issue image.

    Args:
        image_path: Path to input image.
        model_path: Path to YOLO model weights (.pt). Configurable.
        conf_threshold: Minimum confidence to include a detection.
        save_output: Whether to save annotated image.
        output_dir: Folder for annotated output images.
        model: Optional pre-loaded YOLO model (useful for tests/reuse).

    Returns:
        A dictionary with detections and metadata. No fake detections are added.
    """
    path = validate_image_path(image_path)
    # Load image to fail early on invalid/corrupted files.
    image_bgr = load_image(path)

    if model is None:
        model = load_yolo_model(model_path)

    # Run actual model inference (Ultralytics YOLO).
    results = model.predict(source=str(path), conf=conf_threshold, verbose=False)
    detections: list[dict[str, Any]] = []
    annotated_path = None

    if results:
        result = results[0]
        names = _get_model_class_names(model)
        boxes = getattr(result, "boxes", None)
        if boxes is not None:
            for box in boxes:
                cls_id = int(box.cls[0].item())
                label = names.get(cls_id, str(cls_id))
                confidence = float(box.conf[0].item())
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                detections.append(
                    {
                        "label": label,
                        "confidence": round(confidence, 4),
                        "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    }
                )

    # Always save an annotated image (even with zero detections) so the UI can
    # show a real output artifact from the detection run.
    annotated_bgr = draw_detections(image_bgr, detections)
    annotated_path = save_annotated_image(annotated_bgr, path.name, output_dir) if save_output else None

    class_names = _get_model_class_names(model)
    supported_civic = sorted(list(UNSUPPORTED_CIVIC_CLASSES.intersection({n.lower() for n in class_names.values()})))
    unsupported_civic = sorted(list(UNSUPPORTED_CIVIC_CLASSES - {n.lower() for n in class_names.values()}))
    model_source = str(model_path) if Path(model_path).exists() else YOLO_MODEL_FALLBACK_NAME

    response = {
        "image_path": str(path),
        "model_path": str(model_path),
        "model_source": model_source,
        "conf_threshold": float(conf_threshold),
        "num_detections": len(detections),
        "detections": detections,
        "annotated_image_path": str(annotated_path) if annotated_path else None,
        "model_classes_count": len(class_names),
        "supported_civic_classes": supported_civic,
        "unsupported_civic_classes": unsupported_civic,
        "note": (
            "Detections come from the loaded YOLO model. Standard COCO pretrained models "
            "do not natively detect 'pothole' or 'garbage'."
        ),
    }

    logger.info("Detection complete for %s (detections=%s)", path, len(detections))
    return response






def detect_objects_in_video(
    video_path: str | Path,
    model_path: str | Path = YOLO_MODEL_PATH,
    conf_threshold: float = YOLO_CONFIDENCE_THRESHOLD,
    output_dir: str | Path = VISION_OUTPUT_DIR,
    frame_stride: int = 5,
    max_frames: int = 30,
    model: Any | None = None,
) -> dict[str, Any]:
    """Run YOLO detection on sampled video frames and save annotated frame images.

    This is a lightweight video demo pipeline (frame sampling), not full video tracking.
    It avoids heavy processing and is safer for local/Cloud demos.
    """
    path = validate_video_path(video_path)
    if frame_stride < 1:
        raise ValueError("frame_stride must be >= 1")
    if max_frames < 1:
        raise ValueError("max_frames must be >= 1")

    if model is None:
        model = load_yolo_model(model_path)

    try:
        import cv2  # type: ignore
    except Exception as e:
        raise ImportError(
            "OpenCV (cv2) is not available. Install opencv-python-headless (recommended for servers) "
            "or opencv-python, then restart the app."
        ) from e

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {path}")

    frame_results: list[dict[str, Any]] = []
    frame_index = 0
    sampled = 0
    detections_total = 0
    class_counts: dict[str, int] = {}

    try:
        while sampled < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % frame_stride != 0:
                frame_index += 1
                continue

            results = model.predict(source=frame, conf=conf_threshold, verbose=False)
            detections: list[dict[str, Any]] = []
            if results:
                result = results[0]
                names = _get_model_class_names(model)
                boxes = getattr(result, "boxes", None)
                if boxes is not None:
                    for box in boxes:
                        cls_id = int(box.cls[0].item())
                        label = names.get(cls_id, str(cls_id))
                        confidence = float(box.conf[0].item())
                        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                        detections.append({
                            "label": label,
                            "confidence": round(confidence, 4),
                            "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        })
                        class_counts[label] = class_counts.get(label, 0) + 1

            annotated = draw_detections(frame, detections)
            annotated_name = f"{Path(path.name).stem}_frame_{frame_index}.jpg"
            annotated_path = save_annotated_image(annotated, annotated_name, output_dir)

            frame_results.append({
                "frame_index": frame_index,
                "num_detections": len(detections),
                "detections": detections,
                "annotated_image_path": str(annotated_path),
            })
            detections_total += len(detections)
            sampled += 1
            frame_index += 1
    finally:
        cap.release()

    class_names = _get_model_class_names(model)
    supported_civic = sorted(list(UNSUPPORTED_CIVIC_CLASSES.intersection({n.lower() for n in class_names.values()})))
    unsupported_civic = sorted(list(UNSUPPORTED_CIVIC_CLASSES - {n.lower() for n in class_names.values()}))

    return {
        "video_path": str(path),
        "model_path": str(model_path),
        "model_source": str(model_path) if Path(model_path).exists() else YOLO_MODEL_FALLBACK_NAME,
        "conf_threshold": float(conf_threshold),
        "frame_stride": frame_stride,
        "max_frames": max_frames,
        "sampled_frames": len(frame_results),
        "total_detections": detections_total,
        "class_counts": class_counts,
        "frames": frame_results,
        "model_classes_count": len(class_names),
        "supported_civic_classes": supported_civic,
        "unsupported_civic_classes": unsupported_civic,
        "note": (
            "Frame-sampled YOLO video detection. Standard COCO pretrained models do not natively detect pothole or garbage."
        ),
    }
