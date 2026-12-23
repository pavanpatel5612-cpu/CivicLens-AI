# CivicLens AI – Smart City Problem Intelligence System

CivicLens AI is a modular Python project that helps a city team triage civic issues (potholes, garbage, drainage, road damage) using **real ML/NLP**, a **transparent priority formula**, **duplicate detection**, and a **YOLO-based vision pipeline** integrated into a Streamlit dashboard.

> This project is built for a student/internship demo with an emphasis on **honesty, explainability, and working code** (no fake predictions/metrics).

## Key features (implemented)
- **Complaint classification (ML/NLP)**: TF-IDF + Logistic Regression for `Pothole`, `Garbage`, `Drainage`, `Road Damage`.
- **Severity prediction (ML)**: Logistic Regression predicts `Low/Medium/High` using category + complaint frequency + public risk + duration.
- **Custom priority engine (transparent)**: Weighted score (0–100) with documented formula and normalized inputs.
- **Duplicate complaint detection**: TF-IDF + cosine similarity against SQLite records (configurable threshold).
- **YOLO vision pipeline (Ultralytics)**: Image upload, real YOLO inference, bounding boxes + confidence, annotated image saved.
- **SQLite persistence**: Complaints stored in `data/civiclens.db` (auto-created).
- **Streamlit dashboard**: Overview, Submit Complaint, AI Image Analysis, Complaint Management, Analytics (dark navy + cyan theme).

## Important honesty notes (read before demo)
- **No fake AI results**: predictions come from trained local models; detections come from the loaded YOLO model.
- **No fake accuracy**: metrics shown below were produced by actual runs on the included synthetic/demo datasets.
- **Synthetic/demo datasets**:
  - `data/samples/complaints_sample.csv` (200 labeled rows, 50 per class, `source=synthetic_demo`)
  - `data/samples/severity_sample.csv` (150 labeled rows, balanced Low/Medium/High, `source=synthetic_demo`)
- **YOLO limitation (COCO pretrained)**: standard COCO-pretrained YOLO models (e.g., `yolov8n.pt`) **do NOT natively detect** `pothole` or `garbage`. The app reports unsupported civic classes honestly. For real pothole/garbage detection, use a **custom-trained YOLO model** and update `YOLO_MODEL_PATH`.

## Actual evaluation results (from real runs)
### Complaint classifier (TF-IDF + Logistic Regression)
- Dataset: 200 synthetic/demo samples (50 per category), stratified train/test split (150/50)
- Accuracy: **0.9600**
- Precision (weighted): **0.9615**
- Recall (weighted): **0.9600**
- F1-score (weighted): **0.9600**
- Report saved to: `outputs/reports/nlp_evaluation_report.json`

### Severity model (Logistic Regression)
- Dataset: 150 synthetic/demo samples (50 per severity), stratified train/test split (112/38)
- Accuracy: **0.9211**
- Report saved to: `outputs/reports/severity_evaluation_report.json`

> These results are for small, clean synthetic/demo datasets and may be lower on real-world noisy civic complaints.

## Tech stack
- Python, Streamlit, SQLite
- scikit-learn, pandas, numpy, joblib
- OpenCV, Ultralytics YOLO
- Plotly (charts)

## Project structure (main parts)
- `app/` – Streamlit dashboard (`streamlit_app.py`, `services.py`, `components/ui.py`)
- `src/civiclens/` – core modules (`nlp/`, `severity/`, `priority/`, `duplicate/`, `vision/`, `database/`)
- `scripts/` – training scripts (`train_nlp.py`, `train_severity.py`)
- `data/samples/` – synthetic/demo labeled datasets
- `models/` – saved model artifacts (NLP/severity saved locally; YOLO weights path configurable)
- `tests/` – test scripts (runnable directly and via pytest)

## Setup (Windows PowerShell)
```powershell
# From project root
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

## Train/evaluate models (recommended before running dashboard)
```powershell
$env:PYTHONPATH="src"
python scripts/train_nlp.py
python scripts/train_severity.py
```
This creates/updates:
- `models/nlp/complaint_classifier.joblib`
- `models/severity/severity_model.joblib`
- reports in `outputs/reports/`

## Run the dashboard (exact command)
```powershell
# From project root (PowerShell)
$env:PYTHONPATH="src"; streamlit run app/streamlit_app.py
```

Then open the local URL shown by Streamlit (usually `http://localhost:8501`).

## YOLO setup (vision module)
- Configured in `src/civiclens/config.py` via `YOLO_MODEL_PATH` (default: `models/yolo/yolov8n.pt`)
- If the model file is missing, the app shows a clear error (no fake detections).
- For a quick demo of the vision pipeline, place a YOLO `.pt` model at the configured path.
- **Do not claim pothole/garbage detection** unless your custom model was trained for those classes.

## Tests (actual commands)
Run all tests (pytest):
```powershell
$env:PYTHONPATH="src"; python -m pytest -q
```

Or run scripts directly:
```powershell
$env:PYTHONPATH="src"; python tests/test_database.py
$env:PYTHONPATH="src"; python tests/test_nlp.py
$env:PYTHONPATH="src"; python tests/test_severity_priority.py
$env:PYTHONPATH="src"; python tests/test_duplicate.py
$env:PYTHONPATH="src"; python tests/test_vision.py
$env:PYTHONPATH="src"; python tests/test_dashboard_integration.py
```

## Feature list (demo-ready)
- Submit complaint text and analyze it with real ML models
- Predict complaint category (NLP)
- Predict severity (ML)
- Calculate custom priority score (0–100) + Low/Medium/High
- Detect duplicate complaints against SQLite history
- Save complaints to SQLite and manage statuses
- Dashboard analytics from real DB records
- YOLO image upload + annotated detection output (actual model output only)
- Clear unsupported-class reporting for COCO models

## Remaining limitations
- Datasets are synthetic/demo and small; real-world performance may differ.
- Severity/priority depend on user-provided inputs (frequency/risk/duration) when not measured automatically.
- Duplicate detection is text-similarity based (TF-IDF + cosine), not semantic embeddings.
- COCO YOLO does not detect pothole/garbage without custom training.
- No authentication/roles (single-user local demo).

## GitHub upload instructions
```powershell
git init
git add .
git commit -m "Initial CivicLens AI implementation"
# Create a new empty repo on GitHub, then:
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

Before pushing, make sure you do **not** commit secrets. Large model weights are ignored by `.gitignore` (recommended).
