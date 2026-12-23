# YOLO model folder

This module supports YOLO models through a configurable path in `src/civiclens/config.py`:
- `YOLO_MODEL_PATH` (default: `models/yolo/yolov8n.pt`)

## Important limitation (COCO pretrained models)
Standard COCO-pretrained YOLO models (e.g., `yolov8n.pt`) **do NOT natively detect**:
- `pothole`
- `garbage`

Do not claim pothole/garbage detection unless you load a **custom-trained** model that includes those classes.

## How to use
1. Place your YOLO weights file in this folder (example: `yolov8n.pt` or a custom `best.pt`).
2. Update `YOLO_MODEL_PATH` in `src/civiclens/config.py` if needed.
3. Run detection through `civiclens.vision.detector.detect_objects_in_image(...)`.

## Future custom training (recommended for CivicLens)
Train a custom YOLO model with civic classes such as `pothole` and `garbage`, then set `YOLO_MODEL_PATH` to that model. Keep evaluation metrics honest and based on real validation results.
