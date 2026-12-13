"""The packaged model must reload without retraining and reproduce validation results."""
import json
import tarfile

import pandas as pd
import pytest
import xgboost as xgb

from src import config
from src.metrics import classification_metrics
from src.preprocessing import Preprocessor

pytestmark = pytest.mark.skipif(
    not (config.MODEL_DIR / "model_metadata.json").exists(),
    reason="run `python -m src.train_select` first",
)


@pytest.fixture(scope="module")
def bundle():
    meta = json.loads((config.MODEL_DIR / "model_metadata.json").read_text())
    booster = xgb.Booster()
    booster.load_model(str(config.MODEL_DIR / "xgboost-model"))
    return meta, booster, Preprocessor.from_dict(meta["preprocessing"])


def test_tarball_contains_model_file():
    with tarfile.open(config.MODEL_DIR / "model.tar.gz") as tar:
        assert tar.getnames() == ["xgboost-model"]


def test_reloaded_model_reproduces_validation_metrics(bundle):
    meta, booster, pre = bundle
    val = pd.read_csv(config.DATA_PROCESSED / "validation.csv")
    scores = booster.predict(xgb.DMatrix(pre.transform(val).to_numpy()))
    preds = (scores >= meta["decision_threshold"]).astype(int)
    assert classification_metrics(val[config.TARGET], preds) == meta["validation_metrics"]


def test_deployed_model_matches_recorded_job():
    # The model used for local scoring must be the one the SageMaker job produced.
    from src.model_io import deployed_model_path

    assert deployed_model_path().exists()


def test_outdated_model_is_refused(tmp_path):
    from src.model_io import StaleModelError, deployed_model_path

    (tmp_path / "xgboost-model").write_bytes(b"an older model")
    (tmp_path / "model_metadata.json").write_text('{"model_version": "1.0.0"}')
    with pytest.raises(StaleModelError):
        deployed_model_path(tmp_path, {"sha256": "0" * 64, "version": "1.0.0"})
    with pytest.raises(StaleModelError):
        deployed_model_path(tmp_path, {"version": "2.0.0"})


def test_sagemaker_test_features_match_schema(bundle):
    _, _, pre = bundle
    features = pd.read_csv(config.SAGEMAKER_DATA / "test_features.csv", header=None)
    labels = pd.read_csv(config.SAGEMAKER_DATA / "test_labels.csv")
    assert features.shape == (len(labels), len(pre.feature_names))
