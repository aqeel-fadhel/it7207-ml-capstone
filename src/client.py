"""Technician client: validate raw readings, apply saved preprocessing, call SageMaker.

Examples (from the repository root):
    python -m src.client --json "{\"type\": \"L\", \"air_temperature_k\": 298.0, \"process_temperature_k\": 308.2, \"rotational_speed_rpm\": 1348, \"torque_nm\": 58.8, \"tool_wear_min\": 202}"
    python -m src.client --file examples/valid_inputs.json
    python -m src.client --run-test-cases            # 6 valid + invalid cases, saves evidence
    python -m src.client --run-test-cases --local    # same, scored by the saved model file

Where checks happen: every input is validated *in this client* before any AWS
call (required fields, Type in L/M/H, numeric, finite, physically plausible).
Invalid inputs therefore never reach the endpoint. Inputs outside the training
range are accepted with a warning.

The endpoint name comes from --endpoint, the ENDPOINT_NAME environment
variable, or the last endpoint created by src.deploy.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from src import config
from src.model_io import deployed_model_path, load_booster, load_metadata, predict_scores
from src.preprocessing import InputValidationError, Preprocessor

LABELS = {0: "no failure", 1: "failure"}


def format_csv_rows(rows: np.ndarray) -> str:
    """Headerless CSV in the saved feature order, full float precision."""
    return "\n".join(",".join(repr(float(v)) for v in row) for row in np.atleast_2d(rows))


def parse_scores(body: str) -> list[float]:
    """The XGBoost container returns scores separated by newlines or commas."""
    return [float(tok) for tok in re.split(r"[,\n\r]+", body.strip()) if tok]


class FailureClient:
    def __init__(self, endpoint_name: str | None = None, *, local: bool = False, runtime=None):
        self.meta = load_metadata()
        self.pre = Preprocessor.from_dict(self.meta["preprocessing"])
        self.threshold = float(self.meta["decision_threshold"])
        self.model_version = self.meta["model_version"]
        self.local = local
        if local:
            self.booster = load_booster(deployed_model_path())
            self.served_by = f"local saved model ({deployed_model_path().relative_to(config.ROOT)})"
        else:
            self.endpoint = endpoint_name or os.environ.get("ENDPOINT_NAME") or self._last_endpoint()
            if not self.endpoint:
                raise SystemExit("No endpoint name. Pass --endpoint, set ENDPOINT_NAME or run src.deploy.")
            if runtime is None:
                from src.aws import runtime_client

                runtime = runtime_client()
            self.runtime = runtime
            self.served_by = f"SageMaker endpoint {self.endpoint}"

    @staticmethod
    def _last_endpoint() -> str | None:
        state_file = config.ROOT / "private" / "aws_state.json"
        if state_file.exists():
            return json.loads(state_file.read_text()).get("current_endpoint")
        return None

    def score_features(self, rows: np.ndarray) -> list[float]:
        """Send already-prepared feature rows (saved order) and return scores."""
        if self.local:
            return [float(s) for s in predict_scores(self.booster, rows)]
        response = self.runtime.invoke_endpoint(
            EndpointName=self.endpoint,
            ContentType="text/csv",
            Accept="text/csv",
            Body=format_csv_rows(rows).encode("utf-8"),
        )
        scores = parse_scores(response["Body"].read().decode("utf-8"))
        if len(scores) != len(np.atleast_2d(rows)):
            raise RuntimeError(f"expected {len(np.atleast_2d(rows))} scores, got {len(scores)}")
        return scores

    def predict(self, record: dict[str, Any]) -> dict[str, Any]:
        try:
            row, clean, warnings = self.pre.transform_record(record)
        except InputValidationError as err:
            return {
                "status": "rejected",
                "errors": err.errors,
                "checked_at": "client, before any AWS call",
                "model_version": self.model_version,
            }
        start = time.perf_counter()
        score = self.score_features(row.reshape(1, -1))[0]
        latency_ms = round(1000 * (time.perf_counter() - start), 1)
        predicted = int(score >= self.threshold)
        return {
            "status": "ok",
            "predicted_class": predicted,
            "predicted_label": LABELS[predicted],
            "score": round(score, 6),
            "score_note": "XGBoost logistic output used for ranking; not a calibrated probability",
            "threshold": self.threshold,
            "model_version": self.model_version,
            "served_by": self.served_by,
            "latency_ms": latency_ms,
            "warnings": warnings,
            "inputs": clean,
        }


def run_test_cases(client: FailureClient) -> dict:
    valid = json.loads((config.ROOT / "examples" / "valid_inputs.json").read_text())
    invalid = json.loads((config.ROOT / "examples" / "invalid_inputs.json").read_text())
    results = {"served_by": client.served_by, "model_version": client.model_version,
               "validation_location": "client-side, before any AWS call", "valid": [], "invalid": []}

    for case in valid:
        out = client.predict(case["record"])
        results["valid"].append({
            "record_id": case["record_id"],
            "true_label": case["true_label"],
            "expected": "status ok with a predicted class and model version",
            "status": out["status"],
            "predicted_class": out.get("predicted_class"),
            "score": out.get("score"),
            "correct": out.get("predicted_class") == case["true_label"],
            "latency_ms": out.get("latency_ms"),
            "passed": out["status"] == "ok",
        })
    for case in invalid:
        out = client.predict(case["record"])
        results["invalid"].append({
            "case": case["case"],
            "expected": case["expected"],
            "status": out["status"],
            "errors": out.get("errors"),
            "passed": out["status"] == "rejected",
        })

    suffix = "local" if client.local else "endpoint"
    path = config.RESULTS / f"client_test_cases_{suffix}.json"
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2))

    print(f"Served by: {client.served_by} | model version {client.model_version}")
    print("\nVALID CASES")
    for r in results["valid"]:
        print(f"  record {r['record_id']:>5}  true={r['true_label']}  predicted={r['predicted_class']}  "
              f"score={r['score']}  {'correct' if r['correct'] else 'WRONG'}  {r['latency_ms']} ms")
    print("\nINVALID CASES")
    for r in results["invalid"]:
        print(f"  {r['case']:<40} -> {r['status']}: {'; '.join(r['errors'] or [])}")
    passed = sum(r["passed"] for r in results["valid"] + results["invalid"])
    total = len(results["valid"]) + len(results["invalid"])
    print(f"\n{passed}/{total} cases behaved as expected. Saved to {path.relative_to(config.ROOT)}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--json", help="one record as a JSON object")
    source.add_argument("--file", type=Path, help="JSON file with a record or a list of records")
    source.add_argument("--run-test-cases", action="store_true")
    parser.add_argument("--endpoint", help="SageMaker endpoint name")
    parser.add_argument("--local", action="store_true", help="score with the saved model file instead")
    args = parser.parse_args()

    client = FailureClient(args.endpoint, local=args.local)
    if args.run_test_cases:
        run_test_cases(client)
        return
    data = json.loads(args.json) if args.json else json.loads(args.file.read_text())
    records = data if isinstance(data, list) else [data]
    for item in records:
        record = item.get("record", item) if isinstance(item, dict) else item
        print(json.dumps(client.predict(record), indent=2))


if __name__ == "__main__":
    main()
