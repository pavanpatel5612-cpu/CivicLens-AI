"""Project configuration.

This file stores paths and basic settings used across the project.
Keeping settings in one place makes the project easy to change and explain.
"""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Database
DB_PATH = DATA_DIR / "civiclens.db"

# Default complaint values
DEFAULT_STATUS = "open"
VALID_STATUSES = ["open", "in_progress", "resolved", "closed"]

# Duplicate detection
# Cosine similarity ranges from 0 (different) to 1 (identical).
# 0.80 is a conservative starting point for TF-IDF text similarity.
DUPLICATE_SIMILARITY_THRESHOLD = 0.80

# Vision / YOLO detection
# Default points to a local model file path. You can change this to a custom-trained
# civic model later (e.g., pothole/garbage classes).
YOLO_MODEL_PATH = MODELS_DIR / "yolo" / "yolov8n.pt"
# Fallback model name used by Ultralytics when the local file is missing.
# This allows a compatible pretrained COCO model (yolov8n.pt) to be auto-downloaded.
YOLO_MODEL_FALLBACK_NAME = "yolov8n.pt"
# Confidence threshold for reporting detections (0-1).
YOLO_CONFIDENCE_THRESHOLD = 0.25
# Folder where annotated detection images will be saved.
VISION_OUTPUT_DIR = OUTPUTS_DIR / "detections"

# IMPORTANT (COCO pretrained YOLO limitation):
# Standard COCO models do NOT include 'pothole' or 'garbage' classes.
# This project keeps the vision pipeline ready for a custom-trained model.
# Do not claim pothole/garbage detection unless your model actually supports it.

