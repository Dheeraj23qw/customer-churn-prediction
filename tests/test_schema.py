import pytest

from churn_predictor.predict import InvalidCustomerError, validate_customer


def test_valid_customer_passes(customer):
    assert validate_customer(customer)["tenure"] == 2


@pytest.mark.parametrize(
    "field,value",
    [
        ("tenure", -1),
        ("MonthlyCharges", 0),
        ("Contract", "Weekly"),
        ("InternetService", "Cable"),
        ("SeniorCitizen", 2),
    ],
)
def test_out_of_domain_rejected(customer, field, value):
    with pytest.raises(InvalidCustomerError):
        validate_customer({**customer, field: value})


def test_unknown_field_rejected(customer):
    with pytest.raises(InvalidCustomerError):
        validate_customer({**customer, "Churn": "Yes"})


def test_missing_field_rejected(customer):
    customer.pop("Contract")
    with pytest.raises(InvalidCustomerError):
        validate_customer(customer)


def test_new_customer_cannot_have_large_total(customer):
    with pytest.raises(InvalidCustomerError):
        validate_customer({**customer, "tenure": 0, "TotalCharges": 5000.0})
