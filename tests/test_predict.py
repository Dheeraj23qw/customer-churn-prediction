import pandas as pd
import pytest

from churn_predictor import config
from churn_predictor.predict import InvalidCustomerError, predict_batch, predict_churn
from tests.conftest import requires_model

pytestmark = requires_model


def test_single_prediction_shape(customer):
    r = predict_churn(customer)
    assert 0 <= r["churn_probability"] <= 1
    assert r["risk_level"] in {"High Risk", "Medium Risk", "Low Risk"}
    assert r["churn_prediction"] == int(r["risk_level"] == "High Risk")
    assert r["key_factors"]


def test_risky_profile_scores_above_loyal(customer, loyal_customer):
    assert predict_churn(customer)["churn_probability"] > predict_churn(loyal_customer)["churn_probability"]


def test_no_internet_placeholder_matches_plain_no(customer):
    # Regression: the raw data says "No internet service"; the model must score it like "No".
    base = {**customer, "InternetService": "No", "MonthlyCharges": 20.0, "TotalCharges": 40.0}
    services = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    a = predict_churn({**base, **{s: "No" for s in services}})
    b = predict_churn({**base, **{s: "No internet service" for s in services}})
    assert a["churn_probability"] == pytest.approx(b["churn_probability"])


def test_batch_scores_every_row(customer, loyal_customer):
    # Regression: the dashboard used to score only the first row.
    df = pd.DataFrame([customer, loyal_customer, customer])
    out = predict_batch(df)
    assert len(out) == 3
    assert out["Churn_Probability"].iloc[0] != out["Churn_Probability"].iloc[1]
    assert out["Churn_Probability"].iloc[0] == out["Churn_Probability"].iloc[2]


def test_batch_blank_total_charges_accepted(customer):
    df = pd.DataFrame([{**customer, "tenure": 0, "TotalCharges": " "}])
    assert len(predict_batch(df)) == 1


def test_batch_keeps_extra_columns(customer):
    out = predict_batch(pd.DataFrame([{**customer, "customerID": "X-1"}]))
    assert out["customerID"].tolist() == ["X-1"]


def test_batch_names_bad_row(customer):
    with pytest.raises(InvalidCustomerError, match="row 1"):
        predict_batch(pd.DataFrame([customer, {**customer, "Contract": "Weekly"}]))


def test_batch_missing_column(customer):
    with pytest.raises(InvalidCustomerError, match="missing columns"):
        predict_batch(pd.DataFrame([customer]).drop(columns=["Contract"]))


def test_batch_limit(customer, monkeypatch):
    monkeypatch.setattr(config, "MAX_BATCH_ROWS", 2)
    with pytest.raises(InvalidCustomerError, match="limit"):
        predict_batch(pd.DataFrame([customer] * 3))
