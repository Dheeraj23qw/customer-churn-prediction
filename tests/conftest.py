import pytest

from churn_predictor import config


@pytest.fixture
def customer():
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.5,
        "TotalCharges": 191.0,
    }


@pytest.fixture
def loyal_customer(customer):
    return {
        **customer,
        "tenure": 60,
        "Contract": "Two year",
        "PaymentMethod": "Credit card (automatic)",
        "InternetService": "DSL",
        "TechSupport": "Yes",
        "OnlineSecurity": "Yes",
        "MonthlyCharges": 55.0,
        "TotalCharges": 3300.0,
    }


requires_model = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="trained model not present")
