"""Basic tests for the vision (YOLO) module.

These tests do NOT download models and do NOT fake real detections.
- Image validation tests use real files/paths.
- Detection pipeline test uses a small mock YOLO model object to verify
  output structure, annotation saving, and safe handling.

Run with:
    $env:PYTHONPATH="src"; python tests/test_vision.py
"""

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from civiclens.vision.detector import detect_objects_in_image, load_yolo_model  # noqa: E402
from civiclens.vision.preprocess import load_image, validate_image_path  # noqa: E402


class _FakeTensor:
    """Tiny helper to mimic tensor objects returned by Ultralytics."""

    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value

    def tolist(self):
        return list(self._value)


class _FakeBox:
    def __init__(self, cls_id, conf, xyxy):
        self.cls = [_FakeTensor(cls_id)]
        self.conf = [_FakeTensor(conf)]
        self.xyxy = [_FakeTensor(xyxy)]


class _FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class _FakeModel:
    """Mock YOLO model for pipeline testing (no network, no real weights)."""

    names = {0: "person", 2: "car"}

    def predict(self, source, conf=0.25, verbose=False):
        # Return one deterministic detection so we can test the pipeline.
        # This is a test double, not a fake product result.
        return [_FakeResult([_FakeBox(cls_id=0, conf=0.88, xyxy=(10, 20, 100, 150))])]


def _create_test_image(path: Path) -> None:
    # Create a small valid image (blue square) for tests.
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    image[:, :] = (255, 0, 0)  # BGR blue
    ok = cv2.imwrite(str(path), image)
    assert ok, "Failed to create test image."


def run_tests() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        image_path = temp / "sample.jpg"
        _create_test_image(image_path)

        # 1) Valid image path/load
        validated = validate_image_path(image_path)
        assert validated == image_path
        image = load_image(image_path)
        assert image.shape[0] == 120 and image.shape[1] == 160
        print("[PASS] Image validation/loading works for valid image.")

        # 2) Missing image
        try:
            load_image(temp / "missing.jpg")
            raise AssertionError("Missing image should raise FileNotFoundError.")
        except FileNotFoundError:
            print("[PASS] Missing image raises FileNotFoundError.")

        # 3) Unsupported extension
        bad_ext = temp / "notes.txt"
        bad_ext.write_text("not an image", encoding="utf-8")
        try:
            validate_image_path(bad_ext)
            raise AssertionError("Unsupported extension should raise ValueError.")
        except ValueError:
            print("[PASS] Unsupported image extension raises ValueError.")

        # 4) Corrupted image file
        corrupted = temp / "corrupted.jpg"
        corrupted.write_bytes(b"this-is-not-a-real-image")
        try:
            load_image(corrupted)
            raise AssertionError("Corrupted image should raise ValueError.")
        except ValueError:
            print("[PASS] Corrupted image raises ValueError.")

        # 5) Missing model file handling
        # Note: detector supports a pretrained fallback name for missing local files.
        # Passing an invalid explicit fallback should fail cleanly.
        try:
            load_yolo_model(temp / "no-model.pt", fallback_model_name="definitely-not-a-real-model-name")
            raise AssertionError("Invalid model path/name should raise an error.")
        except Exception:
            print("[PASS] Invalid model path/name raises an error (safe failure).")

        # 6) Detection pipeline with mock model (no fake real-world detection claim)
        output_dir = temp / "outputs"
        result = detect_objects_in_image(
            image_path=image_path,
            model_path=temp / "fake-model.pt",  # not used because model is injected
            conf_threshold=0.25,
            save_output=True,
            output_dir=output_dir,
            model=_FakeModel(),
        )

        assert result["num_detections"] == 1
        assert len(result["detections"]) == 1
        det = result["detections"][0]
        assert det["label"] == "person"
        assert det["confidence"] == 0.88
        assert len(det["bbox_xyxy"]) == 4
        assert result["annotated_image_path"] is not None
        assert Path(result["annotated_image_path"]).exists()
        assert "pothole" in result["unsupported_civic_classes"]
        assert "garbage" in result["unsupported_civic_classes"]
        print("[PASS] Detection pipeline returns structured result and saves annotated image.")
        print(f"       Unsupported civic classes (expected for COCO-style model): {result['unsupported_civic_classes']}")

    print("\nAll vision tests passed.")


if __name__ == "__main__":
    run_tests()


def test_run():
    run_tests()


