"""Client tests that run offline, using a fake SageMaker runtime."""
import io
import json

import numpy as np
import pytest

from src import config
from src.client import FailureClient, format_csv_rows, parse_scores

pytestmark = pytest.mark.skipif(
    not (config.MODEL_DIR / "model_metadata.json").exists(),
    reason="run `python -m src.train_select` first",
)

VALID = json.loads((config.ROOT / "examples" / "valid_inputs.json").read_text())
INVALID = json.loads((config.ROOT / "examples" / "invalid_inputs.json").read_text())


class FakeRuntime:
    """Records requests and answers like the XGBoost container (one score per line)."""

    def __init__(self, score=0.9):
        self.calls = []
        self.score = score

    def invoke_endpoint(self, **kwargs):
        self.calls.append(kwargs)
        n = len(kwargs["Body"].decode().splitlines())
        return {"Body": io.BytesIO("\n".join([str(self.score)] * n).encode())}


def test_parse_scores_handles_newlines_and_commas():
    assert parse_scores("0.1\n0.2\n") == [0.1, 0.2]
    assert parse_scores("0.1,0.2") == [0.1, 0.2]


def test_csv_rows_keep_order_and_precision():
    text = format_csv_rows(np.array([[1.0, 298.123456789, 2.5]]))
    assert text == "1.0,298.123456789,2.5"


def test_valid_record_sends_features_in_saved_order():
    fake = FakeRuntime()
    client = FailureClient("test-endpoint", runtime=fake)
    out = client.predict(VALID[0]["record"])
    assert out["status"] == "ok" and out["predicted_class"] == 1
    assert out["model_version"] == client.model_version
    sent = [float(v) for v in fake.calls[0]["Body"].decode().split(",")]
    assert len(sent) == len(client.pre.feature_names)
    assert sent[0] == 0.0  # type L encoded first
    assert fake.calls[0]["ContentType"] == "text/csv"


@pytest.mark.parametrize("case", INVALID, ids=[c["case"] for c in INVALID])
def test_invalid_records_never_reach_aws(case):
    fake = FakeRuntime()
    out = FailureClient("test-endpoint", runtime=fake).predict(case["record"])
    assert out["status"] == "rejected"
    assert fake.calls == []


def test_local_client_matches_true_labels_on_examples():
    client = FailureClient(local=True)
    for case in VALID:
        assert client.predict(case["record"])["predicted_class"] == case["true_label"]
