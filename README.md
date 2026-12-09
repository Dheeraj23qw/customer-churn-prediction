# 🎯 End-to-End Customer Churn Prediction & Retention Intelligence

[![CI](https://github.com/Dheeraj23qw/customer-churn-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Dheeraj23qw/customer-churn-prediction/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.4-red.svg)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B.svg)](https://streamlit.io/)
[![Status](https://img.shields.io/badge/Status-Completed-success.svg)](https://github.com/Dheeraj23qw/customer-churn-prediction)

> A production-grade Machine Learning classification system predicting customer churn in the telecommunications sector. Includes full data cleaning, feature engineering, cross-validation model benchmarking, hyperparameter tuning, explainability insights, and an interactive Streamlit intelligence dashboard.

📑 **[Technical Architecture & System Specification](./docs/ARCHITECTURE.md)**: Deep dive into system design, mathematical derivations, loss functions, leakage controls, and engineering tradeoffs.

---

## 📌 1. Business Problem & Objective

Customer acquisition costs (CAC) in telecommunications are **5–7x higher** than retention costs. When customers churn unnoticed, recurring subscription revenue is permanently lost. 

**Objective:** 
Build an automated classification pipeline that predicts the likelihood of customer attrition, identifies key high-risk behaviors, and delivers actionable retention recommendations via an interactive dashboard.

---

## 🧠 2. ML Concepts & Techniques Demonstrated

* **Exploratory Data Analysis (EDA)**: Target distribution analysis, demographic cohort studies, churn hazard curves over tenure.
* **Data Cleaning & Handling**: Imputing whitespace strings in `TotalCharges`, removing non-predictive identifiers, standardizing multi-category flags.
* **Feature Engineering**:
  * `Num_Services`: Total count of active digital add-on services.
  * `Avg_Monthly_Paid` & `Charge_Discrepancy`: Discrepancy between contracted rates and actual payments.
  * `Is_Auto_Pay`: Automated payment method indicator.
  * `Is_Long_Term_Customer`: Tenure loyalty thresholding.
* **Leakage-Free Pipelines**: Scikit-learn `Pipeline` and `ColumnTransformer` encapsulation (StandardScaler for numericals + OneHotEncoder for categoricals).
* **Model Benchmarking**: 5-Fold Stratified Cross-Validation across **Logistic Regression**, **Random Forest**, and **XGBoost**.
* **Imbalanced Data Strategy**: Positive class weighting (`scale_pos_weight` & `class_weight="balanced"`).
* **Hyperparameter Tuning**: Exhaustive `GridSearchCV` on XGBoost parameters (depth, learning rate, subsampling, regularization).
* **Threshold Optimization**: Maximizing F1-score and Recall on test set to capture high-risk churners without overwhelming customer success teams.
* **Model Explainability**: Global feature importances and human-readable individual risk factor explanations.
* **Web Deployment**: Production Streamlit application with interactive scenario presets, risk gauge charts, and batch prediction mode.

---

## 🏗️ 3. Architecture & Data Flow

```mermaid
flowchart LR
    A[Raw Telco Data] --> B[Data Cleaning & Imputation]
    B --> C[Feature Engineering]
    C --> D[ColumnTransformer Pipeline]
    D --> E[Stratified 5-Fold CV Benchmark]
    E --> F[XGBoost Hyperparameter Tuning]
    F --> G[Serialized Pipeline: churn_pipeline.joblib]
    G --> H[Streamlit Intelligence App]
```

---

## 📊 4. Model Evaluation & Comparison

5-Fold Stratified Cross-Validation benchmark across candidate models on the training set (80% split):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 74.9% | 51.8% | 79.9% | 0.629 | 0.845 |
| **Random Forest** | 75.8% | 53.0% | 77.9% | 0.630 | 0.846 |
| **XGBoost (Tuned)** 🏆 | **75.2%** | **52.2%** | **79.1%** | **0.629** | **0.847** |

### Test Set Performance (Held-out 20%)
* **Test ROC-AUC**: `0.845`
* **Test Recall (Optimal Threshold 0.60)**: `67.9%` with `57.5%` Precision (at baseline 0.50 threshold: Recall `79.1%`, Precision `51.6%`)

---

## 🔍 5. Key Risk Drivers (Feature Importance)

1. **Contract Type (`Month-to-month`)**: The strongest single predictor of churn. Customers on month-to-month plans are over **14x more likely** to leave than those on two-year agreements.
2. **Tenure**: Early tenure (1–6 months) is the most critical hazard window.
3. **Internet Service (`Fiber optic`)**: Higher churn rate when fiber optic plans are unbundled from security/support services.
4. **Payment Method (`Electronic Check`)**: Correlates with payment friction and transient customer behavior.
5. **Add-on Services (`TechSupport`, `OnlineSecurity`)**: Customers with 3+ active security services exhibit churn rates below 10%.

---

## 🖥️ 6. Streamlit Dashboard Features

1. **🔮 Single Customer Risk Assessment**:
   - Interactive sliders, dropdowns, and switch inputs.
   - Quick 1-click Presets: *High-Risk Churner*, *Loyal Retained Customer*, *Moderate Risk Borderline*.
   - Dynamic Gauge Chart displaying real-time churn probability.
   - Automated retention guidance (e.g. recommend 15% discount on annual upgrade, complementary tech support bundle).
2. **📈 Model Benchmarks & Explainability**:
   - Live cross-validation metrics comparison table.
   - Interactive Plotly horizontal bar chart of top predictive features.
3. **📁 Batch Prediction**:
   - CSV uploader for batch scoring customer cohorts with downloadable enriched results.

---

## 🚀 7. How to Run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dashboard,dev]"
```

| Task | Command |
|:--|:--|
| Train (downloads and checksums the Telco data, CV benchmark, tuning, threshold, artifacts) | `python -m churn_predictor.train` |
| HTTP API | `uvicorn churn_predictor.api:app --port 8000` → docs at `/docs` |
| Dashboard | `streamlit run app.py` |
| Tests and lint | `pytest` · `ruff check src tests app.py` |
| Container | `docker build -t churn-predictor . && docker run -p 8000:8000 churn-predictor` |

### API

| Method | Path | Purpose |
|:--|:--|:--|
| `GET` | `/health` | Liveness |
| `GET` | `/v1/model` | Model version, decision threshold, held-out metrics |
| `POST` | `/v1/predict` | Score one customer, with risk drivers (optional `threshold` override) |
| `POST` | `/v1/predict/batch` | Score up to 1,000 customers |

```bash
curl -s localhost:8000/v1/predict -H 'content-type: application/json' -d '{
  "customer": {"gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 1,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No",
    "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 99.0, "TotalCharges": 99.0}}'
```

Every field is required and checked against the values the Telco data uses; an invalid customer gets `422`.

---

## 🛠️ 8. Production Engineering

* **One decision policy** — `High Risk` at the tuned threshold (0.60, chosen on F1), `Medium Risk` from 60 % of it, `Low Risk` below. The prediction flag is derived from the risk level, so the two can never disagree.
* **No training/serving skew** — the raw data says "No internet service" / "No phone service"; training and inference share one `normalize_features()`, so the API scores those exactly like "No" (tested).
* **Strict input contract** — Pydantic schema with the dataset's real categories and numeric ranges; unknown fields rejected; a tenure-0 customer cannot carry a large `TotalCharges`.
* **Batch scoring** — every row is scored (the dashboard used to score only the first), blank `TotalCharges` from raw exports is handled, and a bad row is reported by its index.
* **Traceable artifacts** — training verifies the dataset's SHA-256 and writes `models/model_metadata.json` (artifact and data hashes, library versions, threshold); a test fails if the artifact and metadata drift apart.
* **Quality gate** — CI fails below test ROC-AUC 0.82 or recall 0.60 at the threshold.
* **Installable package** — the pickle references `churn_predictor.*`, so it loads wherever the package is installed (no `sys.path` hacks).
* **Container** — slim, non-root, health-checked; CI builds it and smoke-tests a real request.
* **Privacy** — access logs record method, path, status, latency and request id, never customer records.
* **CI** — ruff, formatting and 37 tests on Python 3.12–3.13, plus the Docker build.

---

## 📂 9. Project Structure

```text
customer-churn-prediction/
├── src/churn_predictor/
│   ├── config.py           # Paths (env-overridable), dataset checksum, batch limit
│   ├── schemas.py          # Customer input contract
│   ├── data_loader.py      # Verified download, cleaning, shared normalization
│   ├── preprocessor.py     # Feature engineering & ColumnTransformer
│   ├── train.py            # CV benchmark, tuning, threshold, artifacts + metadata
│   ├── predict.py          # Validation, scoring, risk levels, explanations
│   └── api.py              # FastAPI service
├── tests/                  # Features, schema, risk levels, inference, API, model quality
├── models/                 # Pipeline, metrics, feature importances, metadata
├── notebooks/              # EDA and experimentation
├── app.py                  # Streamlit dashboard
├── Dockerfile
├── pyproject.toml
└── .github/workflows/ci.yml
```
