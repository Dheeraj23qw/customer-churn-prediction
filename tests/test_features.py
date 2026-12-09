import pandas as pd

from churn_predictor.data_loader import clean_data, normalize_features


def test_blank_total_charges_filled_from_tenure():
    df = pd.DataFrame({"tenure": [0, 3], "MonthlyCharges": [50.0, 20.0], "TotalCharges": [" ", "60"]})
    out = normalize_features(df)
    assert out["TotalCharges"].tolist() == [0.0, 60.0]


def test_service_placeholders_fold_to_no():
    df = pd.DataFrame({"OnlineSecurity": ["No internet service", "Yes"], "MultipleLines": ["No phone service", "No"]})
    out = normalize_features(df)
    assert out["OnlineSecurity"].tolist() == ["No", "Yes"]
    assert out["MultipleLines"].tolist() == ["No", "No"]


def test_clean_data_maps_target_and_drops_id():
    df = pd.DataFrame(
        {"customerID": ["a", "b"], "tenure": [1, 2], "MonthlyCharges": [1.0, 1.0], "TotalCharges": ["1", "2"], "Churn": ["Yes", "No"]}
    )
    out = clean_data(df)
    assert "customerID" not in out.columns
    assert out["Churn"].tolist() == [1, 0]
