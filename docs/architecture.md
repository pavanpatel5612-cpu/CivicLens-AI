# CivicLens AI – Architecture & Folder Structure

This document explains the planned architecture. It is written so an AI/ML student can understand *why* each part exists, not just *what* it is.

## 1. Design goals
- **Modular:** each capability is a separate package with a small, testable API.
- **Real & honest:** predictions come from trained models or deterministic rules; we report metrics only from actual evaluation runs.
- **Explainable:** every score/label can be traced to inputs (features, confidences, similarity scores, formula terms).
- **Local-first:** runs on a student laptop using SQLite and local model weights.

## 2. Folder structure

```
CivicLens-AI/
├── app/                          # Streamlit UI (presentation layer)
│   ├── streamlit_app.py          # App entry point / router
│   ├── pages/                    # Multi-page views
│   │   ├── 1_Report_Issue.py     # Submit complaint + optional image
│   │   ├── 2_Detections.py       # Run/view pothole-garbage detections
│   │   ├── 3_Triage_Queue.py     # Prioritized complaint queue
│   │   └── 4_Analytics.py        # Charts, metrics, model info
│   └── components/               # Reusable UI widgets (cards, maps, tables)
│
├── src/civiclens/                # Core application package (business logic)
│   ├── __init__.py
│   ├── config.py                 # Paths, thresholds, model names, constants
│   ├── pipeline.py               # Orchestrates end-to-end flow
│   │
│   ├── vision/                   # Pothole & garbage detection
│   │   ├── __init__.py
│   │   ├── detector.py           # YOLO model load + inference wrapper
│   │   ├── preprocess.py         # OpenCV image/video preprocessing
│   │   └── visualize.py          # Draw bounding boxes, save annotated images
│   │
│   ├── nlp/                      # Complaint classification
│   │   ├── __init__.py
│   │   ├── preprocess.py         # Text cleaning, tokenization helpers
│   │   ├── classifier.py         # Train/load/predict category model
│   │   └── labels.py             # Category label definitions
│   │
│   ├── severity/                 # Severity prediction (ML)
│   │   ├── __init__.py
│   │   ├── features.py           # Feature engineering (text + metadata)
│   │   ├── model.py              # Train/load/predict severity
│   │   └── labels.py             # Low/Medium/High definitions
│   │
│   ├── duplicate/                # Duplicate complaint detection
│   │   ├── __init__.py
│   │   ├── vectorizer.py         # TF-IDF vectorization
│   │   └── detector.py           # Cosine-similarity search + thresholding
│   │
│   ├── priority/                 # Custom priority scoring
│   │   ├── __init__.py
│   │   └── scorer.py             # Transparent, configurable scoring formula
│   │
│   ├── database/                 # Persistence (SQLite)
│   │   ├── __init__.py
│   │   ├── db.py                 # Connection/init helpers
│   │   ├── schema.py             # Table definitions / migrations
│   │   └── repository.py         # CRUD for complaints, detections, scores
│   │
│   └── utils/                    # Shared helpers
│       ├── __init__.py
│       ├── io.py                 # File/path helpers
│       ├── logging.py            # Logging setup
│       └── validators.py         # Input validation
│
├── data/
│   ├── raw/
│   │   ├── images/               # Raw images for detection/training
│   │   └── complaints/           # Raw complaint CSV/text datasets
│   ├── processed/                # Cleaned datasets / feature tables
│   └── samples/                  # Small sample inputs for demos & tests
│
├── models/                       # Saved model artifacts (gitignored if large)
│   ├── yolo/                     # YOLO weights (e.g., best.pt) + notes
│   ├── nlp/                      # Serialized classifier + vectorizer
│   └── severity/                 # Serialized severity model + encoder
│
├── scripts/                      # Runnable scripts (train/evaluate/demo)
│   ├── train_nlp.py              # Train complaint classifier
│   ├── train_severity.py         # Train severity model
│   ├── evaluate_models.py        # Print real metrics from saved test splits
│   └── seed_demo_data.py         # Load sample data into SQLite for demo
│
├── tests/                        # Automated tests
│   ├── test_nlp.py
│   ├── test_severity.py
│   ├── test_duplicate.py
│   ├── test_priority.py
│   └── test_pipeline.py
│
├── docs/
│   ├── architecture.md           # This file
│   ├── setup.md                  # Environment & run instructions
│   └── testing.md                # Testing/evaluation guide
│
├── outputs/                      # Runtime outputs (gitignored)
│   ├── reports/                  # Evaluation reports, confusion matrices
│   └── uploads/                  # User-uploaded images
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 3. Module responsibilities & logic

### 3.1 Vision (`src/civiclens/vision`)
- **Input:** image/video frame (path or numpy array).
- **Output:** list of detections `{label, confidence, bbox[x1,y1,x2,y2]}` and an annotated image.
- **Logic:**
  - `preprocess.py` uses OpenCV to read/resize/normalize and handle BGR/RGB conversion.
  - `detector.py` wraps a YOLO model (Ultralytics). We will support either a pre-trained/custom-trained weight file placed in `models/yolo/`.
  - We do NOT hardcode fake detections. If no model weights are present, the UI shows a clear "model not loaded / train or provide weights" state.
- **Why YOLO:** single-stage detector, good speed/accuracy tradeoff for pothole/garbage localization.

### 3.2 NLP complaint classification (`src/civiclens/nlp`)
- **Input:** raw complaint text.
- **Output:** `category` + `confidence` (probability) + optional top-k.
- **Logic:**
  - `preprocess.py`: lowercase, remove noise, normalize whitespace; keep it simple and explainable.
  - `classifier.py`: baseline uses `TF-IDF + LogisticRegression` (scikit-learn) because it is fast, interpretable, and easy to train on small datasets. The model and vectorizer are saved to `models/nlp/`.
  - `labels.py` defines the allowed categories in one place.
- **Honesty:** accuracy/F1 are computed by `scripts/evaluate_models.py` on a held-out test split and written to `outputs/reports/`. We will not claim numbers before running evaluation.

### 3.3 Severity prediction (`src/civiclens/severity`)
- **Input:** structured features (category, text length/keywords, location type, detection confidence, user-reported urgency, etc.).
- **Output:** severity label `Low|Medium|High` + class probabilities.
- **Logic:**
  - `features.py` builds a numeric feature vector. Feature choices are documented (e.g., "pothole on main road" + high detection confidence => higher severity).
  - `model.py`: baseline `RandomForestClassifier` or `LogisticRegression` (multiclass) trained on labeled data; saved to `models/severity/`.
  - Handles missing data with explicit defaults (no silent guessing).
- **Why ML here:** severity depends on multiple interacting factors; a small supervised model captures this better than a single hard rule, while remaining explainable via feature importance.

### 3.4 Duplicate complaint detection (`src/civiclens/duplicate`)
- **Input:** new complaint text (+ optional location/category).
- **Output:** `is_duplicate`, `matched_complaint_id`, `similarity_score`.
- **Logic:**
  - `vectorizer.py` fits/loads a TF-IDF vectorizer over complaint corpus.
  - `detector.py` computes cosine similarity against stored complaints (or within the same area/category to reduce false matches).
  - A configurable threshold (e.g., 0.85) decides duplicates; the threshold is stored in `config.py` and surfaced in the UI.
- **Why this approach:** transparent, fast, no external API, works well for near-identical reports.

### 3.5 Priority scoring (`src/civiclens/priority`)
- **Input:** severity, model confidence, duplicate count, category risk weight, age/time factor, detection confidence (if image).
- **Output:** numeric `priority_score` (0–100) and a breakdown of components.
- **Logic (planned formula, configurable):**
  ```
  priority = clamp(0, 100,
      W_severity * severity_score
    + W_confidence * model_confidence
    + W_impact * category_impact
    + W_evidence * detection_confidence
    + W_recency * recency_factor
    - W_duplicate * duplicate_penalty
  )
  ```
  - Each weight and mapping is defined in config and documented. The function returns the component breakdown so the UI can explain *why* an item ranks high.
- **Why a formula (not just ML):** priority is a policy decision; a transparent formula is auditable and easy to tune by city staff.

### 3.6 Database (`src/civiclens/database`)
- **SQLite** for a simple, zero-setup demo.
- **Tables (planned):** `complaints`, `detections`, `predictions`, `priority_scores` (or a unified `complaints` table with nullable fields). `schema.py` is the single source of truth.
- `repository.py` provides typed CRUD functions so the UI never writes raw SQL inline.

### 3.7 Pipeline (`src/civiclens/pipeline.py`)
- Orchestrates: ingest -> (detect/classify) -> severity -> duplicate check -> priority -> persist.
- Returns a structured result object so the UI and tests use the same entry point.

### 3.8 Streamlit dashboard (`app/`)
- Pages: Report Issue, Detections, Triage Queue, Analytics.
- Calls into `src/civiclens` (no business logic in the UI layer).
- Shows confidence, severity, duplicate status, and the priority-score breakdown for transparency.

## 4. Data flow (end-to-end)

1. User submits text (and optionally an image).
2. Image -> vision detector -> detections + annotated image.
3. Text -> NLP classifier -> category + confidence.
4. Features (category, detection, metadata) -> severity model -> severity + probabilities.
5. Text -> duplicate detector -> similarity vs existing complaints.
6. All signals -> priority scorer -> score + breakdown.
7. Persist everything to SQLite; show in Triage Queue sorted by priority.

## 5. Configuration & reproducibility
- `src/civiclens/config.py` centralizes paths, thresholds, weights, and model filenames.
- Random seeds fixed in training scripts for reproducible splits.
- Dependencies pinned in `requirements.txt`.

## 6. Testing strategy
- **Unit tests:** priority formula, duplicate similarity, preprocessors, feature builder (deterministic).
- **Model tests:** load a tiny sample model/fixture and assert prediction shape/labels (no "accuracy > X%" fairy tales).
- **Integration/smoke:** run pipeline on a sample complaint/image and assert a full result is produced.

## 7. Step-by-step build plan (next)
1. Scaffold (this step) ✅
2. Config, logging, DB schema + repository
3. NLP preprocessing + classifier (train/eval scripts)
4. Severity features + model (train/eval)
5. Duplicate detection
6. Priority scorer
7. Vision detector wrapper (YOLO + OpenCV)
8. Pipeline integration
9. Streamlit dashboard
10. Tests, sample data, docs polish

This order builds the text/ML core first (works without GPU/weights), then adds vision and UI.
