"""Quality gate: a retrained model that regresses below these floors fails CI."""

import json

from churn_predictor import config
from tests.conftest import requires_model

pytestmark = requires_model


def _metrics():
    return json.loads(config.METRICS_PATH.read_text())


def test_roc_auc_floor():
    assert _metrics()["test_roc_auc"] >= 0.82


def test_recall_at_threshold_floor():
    assert _metrics()["optimal_threshold"]["recall"] >= 0.60


def test_metadata_matches_artifact():
    from churn_predictor.data_loader import sha256_file

    meta = json.loads(config.MODEL_METADATA_PATH.read_text())
    assert meta["artifact_sha256"] == sha256_file(config.MODEL_PATH)
