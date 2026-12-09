import pytest

from churn_predictor.predict import get_risk_level, tuned_threshold
from tests.conftest import requires_model


def test_bands_follow_threshold():
    assert get_risk_level(0.60, 0.6) == "High Risk"
    assert get_risk_level(0.59, 0.6) == "Medium Risk"
    assert get_risk_level(0.36, 0.6) == "Medium Risk"
    assert get_risk_level(0.35, 0.6) == "Low Risk"


def test_bands_move_with_custom_threshold():
    assert get_risk_level(0.3, 0.3) == "High Risk"
    assert get_risk_level(0.3, 0.9) == "Low Risk"


@pytest.mark.parametrize("t", [0, -0.1, 1.5])
def test_invalid_threshold_rejected(t):
    with pytest.raises(ValueError):
        get_risk_level(0.5, t)


@requires_model
def test_tuned_threshold_is_read_from_metrics():
    assert 0 < tuned_threshold() <= 1
