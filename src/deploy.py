"""Step 4: host the saved model in SageMaker, as a real-time endpoint or a batch job.

Usage (from the repository root):
    python -m src.deploy endpoint                 # create model + endpoint, wait until InService
    python -m src.deploy batch                    # Batch Transform over the held-out test inputs
    python -m src.deploy endpoint --model-source local   # host model/model.tar.gz instead

--model-source job   (default) the artifact produced by src.sagemaker_train
--model-source local the locally packaged model/model.tar.gz (fallback if
                     training jobs are not permitted; needs tutor approval)

Running `endpoint` again after cleanup recreates the deployment from the same
saved artifact; that is the recreation step required by the brief.
No training happens here: SageMaker only loads the saved model file.
"""
from __future__ import annotations

import argparse
import json
import time

from src import aws, config


def model_data_uri(source: str) -> str:
    state = aws.load_state()
    if source == "job":
        if "model_data_uri" not in state:
            raise SystemExit("No training-job artifact recorded. Run src.sagemaker_train or use --model-source local.")
        return state["model_data_uri"]
    uri = aws.upload(config.MODEL_DIR / "model.tar.gz", "model", "local", "model.tar.gz")
    state["local_model_data_uri"] = uri
    aws.save_state(state)
    return uri


def create_model(source: str) -> str:
    sm = aws.sm_client()
    name = f"{config.MODEL_NAME}-{aws.version_slug()}-{aws.stamp()}"
    sm.create_model(
        ModelName=name,
        PrimaryContainer={"Image": aws.xgb_image_uri(), "ModelDataUrl": model_data_uri(source)},
        ExecutionRoleArn=aws.role_arn(),
        **aws.tags(),
    )
    state = aws.load_state()
    state["models"].append(name)
    aws.save_state(state)
    print(f"Created SageMaker model {name} (source: {source})")
    return name


def deploy_endpoint(source: str) -> None:
    sm = aws.sm_client()
    model_name = create_model(source)
    suffix = aws.stamp()
    config_name = f"{config.MODEL_NAME}-cfg-{suffix}"
    endpoint_name = f"{config.MODEL_NAME}-ep-{suffix}"

    sm.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[{
            "VariantName": "AllTraffic",
            "ModelName": model_name,
            "InstanceType": aws.ENDPOINT_INSTANCE,
            "InitialInstanceCount": 1,
        }],
        **aws.tags(),
    )
    started = time.time()
    sm.create_endpoint(EndpointName=endpoint_name, EndpointConfigName=config_name, **aws.tags())

    state = aws.load_state()
    state["endpoint_configs"].append(config_name)
    state["endpoints"].append(endpoint_name)
    state["current_endpoint"] = endpoint_name
    aws.save_state(state)
    print(f"Creating endpoint {endpoint_name} on {aws.ENDPOINT_INSTANCE}; waiting for InService...")

    sm.get_waiter("endpoint_in_service").wait(
        EndpointName=endpoint_name, WaiterConfig={"Delay": 30, "MaxAttempts": 40}
    )
    desc = sm.describe_endpoint(EndpointName=endpoint_name)
    seconds = round(time.time() - started, 1)
    print(f"Endpoint status: {desc['EndpointStatus']} after {seconds}s")

    history_file = config.RESULTS / "endpoint_deployments.json"
    history = json.loads(history_file.read_text()) if history_file.exists() else []
    history.append({
        "endpoint_name": endpoint_name,
        "endpoint_config": config_name,
        "model_name": model_name,
        "model_source": source,
        "model_version": config.MODEL_VERSION,
        "instance_type": aws.ENDPOINT_INSTANCE,
        "status": desc["EndpointStatus"],
        "seconds_to_in_service": seconds,
        "created": desc["CreationTime"],
        "deployment_number": len(history) + 1,
    })
    aws.write_result("endpoint_deployments.json", history)  # type: ignore[arg-type]
    print(f"Use it with:  python -m src.client --endpoint {endpoint_name} --run-test-cases")


def run_batch(source: str) -> None:
    sm = aws.sm_client()
    model_name = create_model(source)
    job_name = f"{config.MODEL_NAME}-batch-{aws.stamp()}"
    input_uri = aws.upload(config.SAGEMAKER_DATA / "test_features.csv", "batch-input", "test_features.csv")
    output_prefix = aws.s3_uri("batch-output", job_name)

    started = time.time()
    sm.create_transform_job(
        TransformJobName=job_name,
        ModelName=model_name,
        BatchStrategy="MultiRecord",
        MaxPayloadInMB=1,
        TransformInput={
            "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": input_uri}},
            "ContentType": "text/csv",
            "SplitType": "Line",
        },
        TransformOutput={"S3OutputPath": output_prefix, "Accept": "text/csv", "AssembleWith": "Line"},
        TransformResources={"InstanceType": aws.BATCH_INSTANCE, "InstanceCount": 1},
        **aws.tags(),
    )
    state = aws.load_state()
    state["transform_jobs"].append(job_name)
    aws.save_state(state)
    print(f"Started batch transform {job_name} on {aws.BATCH_INSTANCE}; waiting...")

    sm.get_waiter("transform_job_completed_or_stopped").wait(
        TransformJobName=job_name, WaiterConfig={"Delay": 30, "MaxAttempts": 60}
    )
    desc = sm.describe_transform_job(TransformJobName=job_name)
    wall = round(time.time() - started, 1)
    if desc["TransformJobStatus"] != "Completed":
        raise SystemExit(f"Batch job failed: {desc.get('FailureReason')}")

    local_out = aws.download(f"{output_prefix}/test_features.csv.out",
                             config.RESULTS / "batch_raw_output.csv")
    records = sum(1 for _ in open(config.SAGEMAKER_DATA / "test_features.csv"))
    result = {
        "job_name": job_name,
        "model_name": model_name,
        "model_source": source,
        "model_version": config.MODEL_VERSION,
        "instance_type": aws.BATCH_INSTANCE,
        "status": desc["TransformJobStatus"],
        "records": records,
        "processing_seconds": (desc["TransformEndTime"] - desc["TransformStartTime"]).total_seconds(),
        "total_seconds_incl_startup": (desc["TransformEndTime"] - desc["CreationTime"]).total_seconds(),
        "wall_clock_seconds": wall,
        "output_file": local_out.name,
    }
    aws.write_result("batch_transform.json", result)
    print(f"Batch job completed: {records} records, total {result['total_seconds_incl_startup']}s "
          f"(processing {result['processing_seconds']}s). Output saved to {local_out}")
    print("Evaluate with:  python -m src.evaluate --source batch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["endpoint", "batch"])
    parser.add_argument("--model-source", choices=["job", "local"], default="job")
    args = parser.parse_args()
    if args.mode == "endpoint":
        deploy_endpoint(args.model_source)
    else:
        run_batch(args.model_source)


if __name__ == "__main__":
    main()
