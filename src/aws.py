"""Small boto3 helpers shared by the SageMaker scripts.

Account-specific values (bucket, role ARN, S3 URIs) are kept in
private/aws_state.json, which is git-ignored. Public result files under
reports/results contain only resource names, timings and metrics.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

from src import config

PRIVATE_DIR = config.ROOT / "private"
STATE_FILE = PRIVATE_DIR / "aws_state.json"

TRAIN_INSTANCE = os.environ.get("TRAIN_INSTANCE_TYPE", "ml.m5.large")
ENDPOINT_INSTANCE = os.environ.get("ENDPOINT_INSTANCE_TYPE", "ml.m5.large")
BATCH_INSTANCE = os.environ.get("BATCH_INSTANCE_TYPE", "ml.m5.large")

# Registry accounts for the SageMaker XGBoost image. Used only if the
# `sagemaker` SDK is unavailable; override with XGB_IMAGE_URI if needed.
_XGB_REGISTRY = {
    "us-east-1": "683313688378",
    "us-west-2": "246618743249",
}


def boto_session() -> boto3.Session:
    return boto3.Session(region_name=config.AWS_REGION)


def sm_client():
    return boto_session().client("sagemaker")


def runtime_client():
    return boto_session().client("sagemaker-runtime")


def s3_client():
    return boto_session().client("s3")


def bucket() -> str:
    if config.S3_BUCKET.startswith("<"):
        raise SystemExit("Set CAPSTONE_S3_BUCKET to your permitted bucket name first.")
    return config.S3_BUCKET


def role_arn() -> str:
    if not config.SAGEMAKER_ROLE.startswith("<"):
        return config.SAGEMAKER_ROLE
    try:  # inside SageMaker Studio / notebook instances
        import sagemaker

        return sagemaker.get_execution_role()
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("Set SAGEMAKER_ROLE_ARN to the supplied execution role.") from exc


def xgb_image_uri() -> str:
    if os.environ.get("XGB_IMAGE_URI"):
        return os.environ["XGB_IMAGE_URI"]
    try:
        from sagemaker import image_uris

        return image_uris.retrieve("xgboost", config.AWS_REGION, config.XGB_CONTAINER_VERSION)
    except Exception:  # noqa: BLE001
        account = _XGB_REGISTRY.get(config.AWS_REGION)
        if not account:
            raise SystemExit(f"Unknown XGBoost image for {config.AWS_REGION}; set XGB_IMAGE_URI.")
        return (f"{account}.dkr.ecr.{config.AWS_REGION}.amazonaws.com/"
                f"sagemaker-xgboost:{config.XGB_CONTAINER_VERSION}")


def s3_uri(*parts: str) -> str:
    return f"s3://{bucket()}/" + "/".join([config.S3_PREFIX, *parts])


def split_s3_uri(uri: str) -> tuple[str, str]:
    match = re.match(r"s3://([^/]+)/(.+)", uri)
    if not match:
        raise ValueError(f"not an S3 URI: {uri}")
    return match.group(1), match.group(2)


def upload(local: Path, *key_parts: str) -> str:
    uri = s3_uri(*key_parts)
    b, key = split_s3_uri(uri)
    s3_client().upload_file(str(local), b, key)
    return uri


def download(uri: str, local: Path) -> Path:
    b, key = split_s3_uri(uri)
    local.parent.mkdir(parents=True, exist_ok=True)
    s3_client().download_file(b, key, str(local))
    return local


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def version_slug() -> str:
    return "v" + config.MODEL_VERSION.replace(".", "-")


def tags() -> dict:
    """Resource tags as keyword arguments.

    Off by default: the AWS Academy execution role is not allowed
    sagemaker:AddTags, so passing Tags makes every Create* call fail. The model
    version is still visible because it is part of every resource name.
    Set CAPSTONE_USE_TAGS=1 where tagging is permitted.
    """
    if os.environ.get("CAPSTONE_USE_TAGS") != "1":
        return {}
    return {"Tags": [
        {"Key": "project", "Value": "it7207-capstone"},
        {"Key": "model_version", "Value": config.MODEL_VERSION},
    ]}


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"models": [], "endpoint_configs": [], "endpoints": [], "transform_jobs": [], "training_jobs": []}


def save_state(state: dict) -> None:
    PRIVATE_DIR.mkdir(exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2, default=str))


def write_result(name: str, data: dict) -> Path:
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS / name
    path.write_text(json.dumps(data, indent=2, default=str))
    return path


def ignore_missing(call, *args, **kwargs) -> bool:
    """Run a delete call; return False if the resource was already gone."""
    try:
        call(*args, **kwargs)
        return True
    except ClientError as err:
        msg = err.response.get("Error", {}).get("Message", "")
        if "Could not find" in msg or "does not exist" in msg or err.response["Error"]["Code"] == "ValidationException":
            return False
        raise
