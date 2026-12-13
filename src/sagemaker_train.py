"""Step 3: run a small SageMaker training job with the selected settings.

Run (after src.train_select, with AWS credentials and env vars set):
    python -m src.sagemaker_train

What it does
1. Uploads the prepared headerless CSVs (label first) to the permitted S3 prefix.
2. Starts a built-in XGBoost 1.7-1 training job with the same hyperparameters
   that were selected locally.
3. Waits for completion and records status, duration, instance and model size.
4. Downloads the job's model.tar.gz to model/sagemaker_job/ and checks that it
   gives the same validation predictions as the locally selected model.
   This job artifact is the model that gets deployed.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src import aws, config
from src.metrics import classification_metrics
from src.model_io import (
    extract_tarball,
    file_sha256,
    load_booster,
    load_metadata,
    load_preprocessor,
    predict_scores,
)


def main() -> None:
    meta = load_metadata()
    sm = aws.sm_client()
    image = aws.xgb_image_uri()
    role = aws.role_arn()

    train_uri = aws.upload(config.SAGEMAKER_DATA / "train.csv", "data", "train", "train.csv")
    val_uri = aws.upload(config.SAGEMAKER_DATA / "validation.csv", "data", "validation", "validation.csv")
    train_prefix = train_uri.rsplit("/", 1)[0]
    val_prefix = val_uri.rsplit("/", 1)[0]
    print("Uploaded training and validation data")

    job_name = f"{config.MODEL_NAME}-{aws.stamp()}"
    hyperparameters = {k: str(v) for k, v in meta["hyperparameters"].items()}

    def channel(name: str, uri: str) -> dict:
        return {
            "ChannelName": name,
            "DataSource": {"S3DataSource": {
                "S3DataType": "S3Prefix", "S3Uri": uri, "S3DataDistributionType": "FullyReplicated",
            }},
            "ContentType": "text/csv",
        }

    started = time.time()
    sm.create_training_job(
        TrainingJobName=job_name,
        AlgorithmSpecification={"TrainingImage": image, "TrainingInputMode": "File"},
        RoleArn=role,
        InputDataConfig=[channel("train", train_prefix), channel("validation", val_prefix)],
        OutputDataConfig={"S3OutputPath": aws.s3_uri("training-output")},
        ResourceConfig={"InstanceType": aws.TRAIN_INSTANCE, "InstanceCount": 1, "VolumeSizeInGB": 5},
        StoppingCondition={"MaxRuntimeInSeconds": 1200},
        HyperParameters=hyperparameters,
        **aws.tags(),
    )
    state = aws.load_state()
    state["training_jobs"].append(job_name)
    aws.save_state(state)
    print(f"Started training job {job_name} on {aws.TRAIN_INSTANCE}; waiting...")

    sm.get_waiter("training_job_completed_or_stopped").wait(
        TrainingJobName=job_name, WaiterConfig={"Delay": 30, "MaxAttempts": 60}
    )
    desc = sm.describe_training_job(TrainingJobName=job_name)
    wall_seconds = round(time.time() - started, 1)
    status = desc["TrainingJobStatus"]
    print(f"Status: {status} ({desc.get('SecondaryStatus')})")
    if status != "Completed":
        aws.write_result("sagemaker_training.json", {
            "job_name": job_name, "status": status, "failure_reason": desc.get("FailureReason"),
        })
        raise SystemExit(f"Training job did not complete: {desc.get('FailureReason')}")

    artifact_uri = desc["ModelArtifacts"]["S3ModelArtifacts"]
    job_dir = config.MODEL_DIR / "sagemaker_job"
    tar_path = aws.download(artifact_uri, job_dir / "model.tar.gz")
    model_file = extract_tarball(tar_path, job_dir)

    # Consistency: SageMaker-trained model vs locally selected model on validation.
    pre = load_preprocessor(meta)
    val = pd.read_csv(config.DATA_PROCESSED / "validation.csv")
    x_val = pre.transform(val).to_numpy()
    job_scores = predict_scores(load_booster(model_file), x_val)
    local_scores = predict_scores(load_booster(config.MODEL_DIR / "xgboost-model"), x_val)
    threshold = meta["decision_threshold"]
    job_pred = (job_scores >= threshold).astype(int)
    local_pred = (local_scores >= threshold).astype(int)

    final_metrics = [m for m in desc.get("FinalMetricDataList", [])]
    result = {
        "job_name": job_name,
        "status": status,
        "instance_type": desc["ResourceConfig"]["InstanceType"],
        "instance_count": desc["ResourceConfig"]["InstanceCount"],
        "container": image.split("/")[-1],
        "hyperparameters": hyperparameters,
        "training_time_seconds": desc.get("TrainingTimeInSeconds"),
        "billable_time_seconds": desc.get("BillableTimeInSeconds"),
        "wall_clock_seconds_incl_startup": wall_seconds,
        "start_time": desc.get("TrainingStartTime"),
        "end_time": desc.get("TrainingEndTime"),
        "final_metrics": [{"name": m["MetricName"], "value": m["Value"]} for m in final_metrics],
        "model_tar_bytes": tar_path.stat().st_size,
        "model_file_bytes": model_file.stat().st_size,
        "model_file_sha256": file_sha256(model_file),
        "model_version": meta["model_version"],
        "validation_metrics_job_model": classification_metrics(val[config.TARGET], job_pred),
        "consistency_vs_local_model": {
            "rows_compared": int(len(val)),
            "class_agreement": float(np.mean(job_pred == local_pred)),
            "max_abs_score_difference": float(np.max(np.abs(job_scores - local_scores))),
        },
    }
    aws.write_result("sagemaker_training.json", result)

    state = aws.load_state()
    state.update({"training_job": job_name, "model_data_uri": artifact_uri, "image_uri": image})
    aws.save_state(state)

    print(f"Training {result['training_time_seconds']}s (billable {result['billable_time_seconds']}s), "
          f"wall clock {wall_seconds}s")
    print(f"Job model validation: {result['validation_metrics_job_model']}")
    print(f"Agreement with local model: {result['consistency_vs_local_model']}")


if __name__ == "__main__":
    main()
