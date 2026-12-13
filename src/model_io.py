"""Load the packaged model bundle (booster + metadata + preprocessing) for local scoring."""
from __future__ import annotations

import hashlib
import json
import pickle
import tarfile
from pathlib import Path

import numpy as np
import xgboost as xgb

from src import config
from src.preprocessing import Preprocessor


def load_booster(path: Path) -> xgb.Booster:
    """Load an XGBoost model file we created (locally or by our SageMaker job).

    The built-in container may save either XGBoost's native format or a pickle,
    so both are tried. Only ever call this on files produced by this project.
    """
    booster = xgb.Booster()
    try:
        booster.load_model(str(path))
    except xgb.core.XGBoostError:
        with open(path, "rb") as fh:
            booster = pickle.load(fh)  # noqa: S301 - own artifact only
    return booster


def extract_tarball(tar_path: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tar:
        member = tar.getmember("xgboost-model")
        try:
            tar.extract(member, dest, filter="data")
        except TypeError:  # Python without tarfile extraction filters
            tar.extract(member, dest)
    return dest / "xgboost-model"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_metadata() -> dict:
    return json.loads((config.MODEL_DIR / "model_metadata.json").read_text())


def load_preprocessor(meta: dict | None = None) -> Preprocessor:
    return Preprocessor.from_dict((meta or load_metadata())["preprocessing"])


def predict_scores(booster: xgb.Booster, features: np.ndarray) -> np.ndarray:
    return booster.predict(xgb.DMatrix(np.asarray(features, dtype=float)))


class StaleModelError(RuntimeError):
    """The model file on disk is not the one the last SageMaker job produced."""


def _expected_job_model() -> dict:
    """SHA-256 and version of the model the last training job produced, if recorded."""
    record = config.RESULTS / "sagemaker_training.json"
    if not record.exists():
        return {}
    data = json.loads(record.read_text())
    return {"sha256": data.get("model_file_sha256"), "version": data.get("model_version")}


def deployed_model_path(model_dir: Path | None = None, expected: dict | None = None) -> Path:
    """The model file that is actually deployed: the SageMaker job's artifact if
    it has been downloaded, otherwise the locally packaged model.

    Guards against scoring with an outdated file in a later run: if a training
    job has been recorded (reports/results/sagemaker_training.json), the chosen
    file must have that job's SHA-256 and the metadata the same model version.
    """
    model_dir = model_dir or config.MODEL_DIR
    expected = _expected_job_model() if expected is None else expected
    job_model = model_dir / "sagemaker_job" / "xgboost-model"
    path = job_model if job_model.exists() else model_dir / "xgboost-model"
    if expected.get("sha256") and file_sha256(path) != expected["sha256"]:
        raise StaleModelError(
            f"{path} does not match the model recorded for the last SageMaker job "
            f"(sha256 {expected['sha256'][:12]}...). Re-run src.sagemaker_train, or "
            "download that job's model.tar.gz into model/sagemaker_job/."
        )
    meta_file = model_dir / "model_metadata.json"
    if expected.get("version") and meta_file.exists():
        version = json.loads(meta_file.read_text()).get("model_version")
        if version != expected["version"]:
            raise StaleModelError(f"model_metadata.json is version {version}, "
                                  f"but the last job recorded {expected['version']}.")
    return path
