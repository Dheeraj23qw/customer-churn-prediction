"""Filesystem locations, overridable through environment variables for container deployments."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = Path(os.environ.get("CHURN_MODELS_DIR", PROJECT_ROOT / "models"))
DATA_DIR = Path(os.environ.get("CHURN_DATA_DIR", PROJECT_ROOT / "data"))

MODEL_PATH = MODELS_DIR / "churn_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
FEATURE_IMPORTANCE_PATH = MODELS_DIR / "feature_importances.json"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

RAW_DATA_PATH = DATA_DIR / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "cleaned_telco_churn.csv"

# SHA-256 of the IBM Telco Customer Churn CSV this model was trained on.
RAW_DATA_SHA256 = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"

MAX_BATCH_ROWS = int(os.environ.get("CHURN_MAX_BATCH_ROWS", "1000"))
