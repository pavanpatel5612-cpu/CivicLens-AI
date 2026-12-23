# Setup Guide

## Prerequisites
- Python 3.10+ (3.11 recommended)
- Windows/macOS/Linux
- (Optional) NVIDIA GPU for faster YOLO inference/training; CPU works for the demo

## 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

## 2. Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Notes:
- `ultralytics` installs PyTorch; on CPU-only machines this is fine but larger. For a specific CUDA build, install PyTorch from https://pytorch.org first, then install the rest.
- If you only want to run the text/ML modules (no vision), you can skip `ultralytics` and `opencv-python` initially.

## 3. Project data & models
- Place raw complaint data in `data/raw/complaints/` (CSV with `text,label` columns; schema documented in the training script).
- Place training/validation images in `data/raw/images/` (YOLO format) if you plan to train detection.
- Trained model artifacts are saved under `models/`:
  - `models/nlp/` – complaint classifier + vectorizer (`.joblib`)
  - `models/severity/` – severity model + encoders (`.joblib`)
  - `models/yolo/` – YOLO weights (`best.pt`). You may also use an official pretrained YOLO model for a quick demo, but document which weights are used.

## 4. Initialize the database
```bash
python -m scripts.seed_demo_data
```
(Will be implemented in a later step; it creates the SQLite DB and loads sample complaints.)

## 5. Train models (when scripts are implemented)
```bash
python scripts/train_nlp.py
python scripts/train_severity.py
python scripts/evaluate_models.py
```
Evaluation writes real metrics to `outputs/reports/`. Do not hardcode metrics in code or docs.

## 6. Run the dashboard
```bash
streamlit run app/streamlit_app.py
```

## 7. Run tests
```bash
pytest -q
```

## Configuration
All tunable values (paths, thresholds, priority weights) live in `src/civiclens/config.py` so behavior is easy to audit and change.
