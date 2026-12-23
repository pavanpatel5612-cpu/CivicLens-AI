# Testing & Evaluation Guide

This project separates **correctness tests** (does the code behave as specified?) from **model evaluation** (how well does a trained model perform on data?). We never fake either.

## 1. Automated tests (pytest)

Run all tests:
```bash
pytest -q
```

Run a specific module:
```bash
pytest tests/test_priority.py -q
```

### What we test
- **`test_priority.py`** – the priority formula: known inputs produce the expected score and component breakdown; clamping and duplicate penalty behave correctly. (Deterministic, no ML.)
- **`test_duplicate.py`** – similarity/threshold logic: identical/near-identical texts flagged as duplicates; unrelated texts are not.
- **`test_nlp.py`** – preprocessing is stable; classifier wrapper loads a small fixture model and returns a valid label + confidence in [0,1].
- **`test_severity.py`** – feature builder produces expected columns/defaults; model wrapper returns a valid severity label.
- **`test_pipeline.py`** – smoke test: a sample complaint flows through the pipeline and returns a structured result with required fields.

### Principles
- Tests use small, local fixtures under `data/samples/` or in-test fixtures.
- No network calls in tests.
- Model-performance tests assert *shape/validity*, not inflated accuracy numbers.

## 2. Model evaluation (real metrics)

Evaluation is done by scripts against a held-out test split. Example (once implemented):
```bash
python scripts/evaluate_models.py
```

This will:
- load the saved NLP and severity models,
- run them on a test split (or a provided labeled test CSV),
- compute metrics (accuracy, precision, recall, F1, confusion matrix),
- save a report to `outputs/reports/` (JSON/CSV and optionally plots).

**Important:** we only report metrics that were produced by this command on a real dataset. The README/docs will be updated with numbers only after an actual run, and the report file will be included as evidence.

## 3. Vision model evaluation
For YOLO detection, use Ultralytics validation:
```bash
yolo val model=models/yolo/best.pt data=<your-data.yaml>
```
mAP/precision/recall come from this run. If using pretrained generic weights (not trained on potholes/garbage), we state that clearly and do not present those as project accuracy.

## 4. Manual smoke checks
- Launch the app: `streamlit run app/streamlit_app.py`
- Submit a sample complaint from `data/samples/`.
- Upload a sample image and confirm detections (or a clear "no model/weights" message).
- Verify the triage queue shows severity, duplicate flag, and priority breakdown.

## 5. Adding new tests
- Place tests in `tests/` named `test_<module>.py`.
- Keep tests deterministic (fix random seeds when needed).
- Prefer testing pure logic (scoring, feature building, similarity) over end-to-end model training in CI.
