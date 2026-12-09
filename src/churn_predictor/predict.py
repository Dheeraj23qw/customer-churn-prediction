"""Inference: load the trained pipeline once, score customers and assign risk tiers.

One tiering policy everywhere (single customer, batch, API, dashboard):

* High Risk    probability >= the tuned threshold (chosen out-of-fold at training time) -> predicted churn
* Medium Risk  probability >= 60% of the threshold
* Low Risk     otherwise
"""

import json
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pydantic import ValidationError

from . import config
from .data_loader import normalize_features
from .schemas import FEATURE_COLUMNS, Customer

RISK_COLORS = {"High Risk": "#EF4444", "Medium Risk": "#F59E0B", "Low Risk": "#10B981"}
MEDIUM_FRACTION = 0.6
DEFAULT_THRESHOLD = 0.5


class InvalidCustomerError(ValueError):
    """Raised when a customer record does not match the input contract."""


def _read_json(path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def load_model_assets():
    """Loads (pipeline, metrics, feature importances) once per process."""
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {config.MODEL_PATH}. Run `python -m churn_predictor.train` first.")
    return joblib.load(config.MODEL_PATH), _read_json(config.METRICS_PATH), _read_json(config.FEATURE_IMPORTANCE_PATH)


@lru_cache(maxsize=1)
def model_metadata() -> dict[str, Any]:
    return _read_json(config.MODEL_METADATA_PATH) or {}


def tuned_threshold() -> float:
    _, metrics, _ = load_model_assets()
    raw = (metrics or {}).get("optimal_threshold", DEFAULT_THRESHOLD)
    return float(raw.get("threshold", DEFAULT_THRESHOLD) if isinstance(raw, dict) else raw)


def get_risk_level(prob: float, threshold: float | None = None) -> str:
    t = tuned_threshold() if threshold is None else threshold
    if not 0.0 < t <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    if prob >= t:
        return "High Risk"
    if prob >= t * MEDIUM_FRACTION:
        return "Medium Risk"
    return "Low Risk"


def get_risk_color(risk_level: str) -> str:
    return RISK_COLORS[risk_level]


def validate_customer(c: dict[str, Any]) -> dict[str, Any]:
    try:
        return Customer.model_validate(c).model_dump()
    except ValidationError as e:
        raise InvalidCustomerError(str(e)) from e


def analyze_customer_risk_factors(c: dict[str, Any]) -> list[str]:
    """Human-interpretable reasons for elevated or low churn risk."""
    reasons = []
    contract = c.get("Contract", "")
    if contract == "Month-to-month":
        reasons.append("⚠️ Month-to-month contract (highest correlation with churn)")
    elif contract in ("One year", "Two year"):
        reasons.append("✅ Long-term contract (strong retention factor)")
    tenure = float(c.get("tenure", 0))
    if tenure <= 6:
        reasons.append("⚠️ Early lifecycle customer (tenure ≤ 6 months)")
    elif tenure >= 24:
        reasons.append(f"✅ High tenure loyalty ({int(tenure)} months with company)")
    internet = c.get("InternetService", "")
    if internet == "Fiber optic":
        reasons.append("⚠️ Fiber optic plan (historically higher churn rate if unbundled)")
    if c.get("TechSupport") == "No" and internet != "No":
        reasons.append("⚠️ No Tech Support add-on service subscribed")
    elif c.get("TechSupport") == "Yes":
        reasons.append("✅ Active Tech Support protection")
    if c.get("OnlineSecurity") == "No" and internet != "No":
        reasons.append("⚠️ No Online Security protection")
    payment = c.get("PaymentMethod", "")
    if payment == "Electronic check":
        reasons.append("⚠️ Electronic check payment (associated with payment friction)")
    elif "automatic" in payment.lower():
        reasons.append("✅ Automated billing configured")
    monthly = float(c.get("MonthlyCharges", 0))
    if monthly > 80:
        reasons.append(f"⚠️ High monthly bill (${monthly:.2f}/mo)")
    return reasons


def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return normalize_features(pd.DataFrame(rows, columns=FEATURE_COLUMNS))


def predict_churn(customer: dict[str, Any], threshold: float | None = None) -> dict[str, Any]:
    """Validates and scores one customer."""
    clean = validate_customer(customer)
    model, _, _ = load_model_assets()
    t = tuned_threshold() if threshold is None else threshold
    prob = float(model.predict_proba(_frame([clean]))[0, 1])
    level = get_risk_level(prob, t)
    return {
        "churn_prediction": int(level == "High Risk"),
        "churn_probability": prob,
        "churn_probability_pct": f"{prob * 100:.1f}%",
        "risk_level": level,
        "risk_color": get_risk_color(level),
        "threshold_used": t,
        "key_factors": analyze_customer_risk_factors(clean),
    }


def predict_batch(df: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    """Scores every row (extra columns such as customerID are kept, not used)."""
    if len(df) > config.MAX_BATCH_ROWS:
        raise InvalidCustomerError(f"batch has {len(df)} rows; the limit is {config.MAX_BATCH_ROWS}")
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise InvalidCustomerError(f"missing columns: {', '.join(missing)}")
    raw = df[FEATURE_COLUMNS].copy()
    # Raw exports leave TotalCharges blank for new customers; fill it as training does.
    raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"].astype(str).str.strip(), errors="coerce").fillna(
        raw["MonthlyCharges"] * raw["tenure"]
    )
    rows = []
    for i, rec in enumerate(raw.to_dict(orient="records")):
        try:
            rows.append(validate_customer(rec))
        except InvalidCustomerError as e:
            raise InvalidCustomerError(f"row {i}: {e}") from e
    model, _, _ = load_model_assets()
    t = tuned_threshold() if threshold is None else threshold
    probs = model.predict_proba(_frame(rows))[:, 1]
    out = df.copy()
    out["Churn_Probability"] = np.round(probs, 4)
    out["Risk_Level"] = [get_risk_level(float(p), t) for p in probs]
    out["Churn_Prediction"] = (out["Risk_Level"] == "High Risk").astype(int)
    return out


if __name__ == "__main__":
    sample = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 3,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 79.85,
        "TotalCharges": 239.55,
    }
    print(json.dumps(predict_churn(sample), indent=2))
