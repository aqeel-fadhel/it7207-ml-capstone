"""Step 6: delete the SageMaker resources this project created.

Usage (from the repository root):
    python -m src.cleanup              # endpoints, endpoint configs, models
    python -m src.cleanup --s3         # ...and the project's S3 objects too

Training and batch-transform jobs cannot be deleted. They stop on their own and
cost nothing afterwards. By default the S3 objects are kept: the training data,
model artifact and batch output are what is needed to recreate the deployment
and to check the evidence. Export them first, then use --s3 before End Lab if
your tutor wants storage emptied.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

from botocore.exceptions import ClientError

from src import aws, config


def project_endpoint_names(state: dict) -> set[str]:
    """Every endpoint this project created: current state plus deployment history."""
    names = set(state.get("endpoints", []))
    history = config.RESULTS / "endpoint_deployments.json"
    if history.exists():
        names |= {d["endpoint_name"] for d in json.loads(history.read_text())}
    return names


def endpoint_status(sm, name: str) -> str | None:
    """Endpoint status, or None once AWS reports it does not exist."""
    try:
        return sm.describe_endpoint(EndpointName=name)["EndpointStatus"]
    except ClientError as err:
        if "Could not find" in err.response["Error"].get("Message", ""):
            return None
        raise


def verify_endpoints_gone(sm, wait_seconds: int, names: set[str] | None = None) -> list[dict]:
    """Poll until no project endpoint exists. Uses DescribeEndpoint by name because
    the Academy role does not allow ListEndpoints. Returns what is still present."""
    names = names if names is not None else project_endpoint_names(aws.load_state())
    deadline = time.time() + wait_seconds
    while True:
        remaining = [{"name": n, "status": s} for n in sorted(names)
                     if (s := endpoint_status(sm, n)) is not None]
        if not remaining or time.time() >= deadline:
            return remaining
        print(f"  waiting for {len(remaining)} endpoint(s) to finish deleting...")
        time.sleep(15)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--s3", action="store_true", help="also delete objects under the project S3 prefix")
    parser.add_argument("--wait", type=int, default=300,
                        help="seconds to wait for endpoints to disappear (default 300)")
    args = parser.parse_args()

    sm = aws.sm_client()
    state = aws.load_state()
    log = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "deleted": {}, "kept": []}

    for kind, call, key in (
        ("endpoints", sm.delete_endpoint, "EndpointName"),
        ("endpoint_configs", sm.delete_endpoint_config, "EndpointConfigName"),
        ("models", sm.delete_model, "ModelName"),
    ):
        done, kept = [], []
        for name in state.get(kind, []):
            try:
                result = "deleted" if aws.ignore_missing(call, **{key: name}) else "already gone"
            except ClientError as err:
                if err.response["Error"]["Code"] != "AccessDeniedException":
                    raise
                # AWS Academy role may not allow this delete. A model definition
                # is metadata only (no compute, no charge); End Lab removes it.
                result = "not permitted for this role (AccessDenied); no running cost"
                kept.append(name)
            done.append({"name": name, "result": result})
            print(f"{kind[:-1]:<16} {name}: {result}")
        log["deleted"][kind] = done
        state[kind] = kept
    state.pop("current_endpoint", None)

    # Verify nothing from this project is still running: wait until every
    # endpoint this project ever created is reported as not found.
    remaining = verify_endpoints_gone(sm, args.wait)
    log["endpoints_remaining"] = remaining
    log["verified_gone"] = not remaining
    if remaining:
        print(f"WARNING endpoints still present after {args.wait}s: {remaining}. "
              "Check the console before End Lab.")
    else:
        print("Verified: no endpoint from this project exists.")

    if args.s3:
        s3 = aws.s3_client()
        bucket = aws.bucket()
        paginator = s3.get_paginator("list_objects_v2")
        count = 0
        for page in paginator.paginate(Bucket=bucket, Prefix=config.S3_PREFIX + "/"):
            keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if keys:
                s3.delete_objects(Bucket=bucket, Delete={"Objects": keys})
                count += len(keys)
        log["s3_objects_deleted"] = count
        state.pop("model_data_uri", None)
        print(f"Deleted {count} S3 objects under the project prefix")
    else:
        log["kept"] = [
            "S3: data/ (prepared train/validation CSVs, needed to re-run training)",
            "S3: training-output/ (model.tar.gz, needed to recreate the deployment)",
            "S3: batch-input/ and batch-output/ (evidence for the batch evaluation)",
        ]
        print("S3 objects kept (see --s3).")

    log["training_jobs_not_deletable"] = state.get("training_jobs", [])
    log["transform_jobs_not_deletable"] = state.get("transform_jobs", [])
    aws.save_state(state)
    aws.write_result("cleanup_log.json", log)  # latest run
    history_file = config.RESULTS / "cleanup_history.json"
    history = json.loads(history_file.read_text()) if history_file.exists() else []
    history.append(log)
    aws.write_result("cleanup_history.json", history)  # type: ignore[arg-type]
    print(f"Cleanup log saved to {config.RESULTS / 'cleanup_log.json'} "
          f"(run {len(history)} in cleanup_history.json). Now export files and End Lab.")


if __name__ == "__main__":
    main()
