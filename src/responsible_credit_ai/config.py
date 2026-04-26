from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(
    os.getenv("RESPONSIBLE_CREDIT_AI_ROOT", Path(__file__).resolve().parents[2])
).resolve()
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
DOCS_DIR = PROJECT_ROOT / "docs"
DB_PATH = Path(os.getenv("RESPONSIBLE_CREDIT_AI_DB_PATH", DATA_DIR / "app.db")).resolve()

MODEL_PATH = ARTIFACT_DIR / "model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
FEATURE_SCHEMA_PATH = ARTIFACT_DIR / "feature_schema.json"

DEFAULT_APPROVE_CUTOFF = 0.35
DEFAULT_DECLINE_CUTOFF = 0.65
RANDOM_STATE = 42
