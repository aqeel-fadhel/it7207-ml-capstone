"""Step 5: send the whole held-out test set through the deployed model and evaluate it.

Usage (from the repository root):
    python -m src.evaluate --source endpoint     # real-time endpoint (current or --endpoint NAME)
    python -m src.evaluate --source batch        # parse output saved by `src.deploy batch`
    python -m src.evaluate --source local        # dry run with the saved model (NOT cloud evidence)

Inputs sent to AWS contain no labels. Test features are rebuilt from the raw
test readings using the *saved* preprocessing settings, and row order is kept,
so each prediction is matched to its record through row_index and record_id.
Labels are joined only afterwards, for scoring.

Outputs (suffix = source)
    reports/results/test_predictions_<source>.csv
    reports/results/deployed_evaluation_<source>.json / .md
    reports/results/errors_<source>.csv            false positives and negatives
    reports/figures/fig3_confusion_matrix_<source>.png
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.client import FailureClient, parse_scores  # noqa: E402
from src.metrics import classification_metrics  # noqa: E402
from src.model_io import deployed_model_path, load_booster, load_metadata, predict_scores  # noqa: E402
from src.preprocessing import Preprocessor  # noqa: E402


def build_test_features(meta: dict) -> tuple[np.ndarray, pd.DataFrame]:
    raw = pd.read_csv(config.SAGEMAKER_DATA / "test_raw_inputs.csv")
    pre = Preprocessor.from_dict(meta["preprocessing"])
    features = pre.transform(raw).to_numpy(dtype=float)
    saved = pd.read_csv(config.SAGEMAKER_DATA / "test_features.csv", header=None).to_numpy(dtype=float)
    if not np.allclose(features, saved, rtol=0, atol=1e-9):
        raise SystemExit("Rebuilt test features differ from test_features.csv - check preprocessing.")
    return features, raw


def endpoint_scores(client: FailureClient, features: np.ndarray, chunk: int) -> tuple[list[float], dict]:
    scores, timings = [], []
    for start in range(0, len(features), chunk):
        t0 = time.perf_counter()
        scores.extend(client.score_features(features[start:start + chunk]))
        timings.append(time.perf_counter() - t0)
    return scores, {
        "requests": len(timings),
        "rows_per_request": chunk,
        "total_seconds": round(sum(timings), 3),
    }


def single_request_latency(client: FailureClient, features: np.ndarray, n: int) -> dict:
    times = []
    for i in range(n):
        t0 = time.perf_counter()
        client.score_features(features[i:i + 1])
        times.append(1000 * (time.perf_counter() - t0))
    times.sort()
    return {
        "requests": n,
        "min_ms": round(times[0], 1),
        "median_ms": round(statistics.median(times), 1),
        "p95_ms": round(times[int(0.95 * (n - 1))], 1),
        "max_ms": round(times[-1], 1),
        "note": "client-side round trip from this machine, one record per request",
    }


def plot_confusion(m: dict, source: str) -> None:
    matrix = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(matrix, cmap="Blues")
    for (i, j), v in np.ndenumerate(matrix):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=14,
                color="white" if v > matrix.max() / 2 else "black")
    ax.set_xticks([0, 1], ["0 - No failure", "1 - Failure"])
    ax.set_yticks([0, 1], ["0 - No failure", "1 - Failure"])
    ax.set_xlabel("Predicted class (deployed model)")
    ax.set_ylabel("Actual class")
    ax.set_title(f"Confusion matrix, held-out test set\n({source}, n = {m['n']:,})", fontsize=11)
    fig.tight_layout()
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"fig3_confusion_matrix_{source}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["endpoint", "batch", "local"], required=True)
    parser.add_argument("--endpoint")
    parser.add_argument("--chunk", type=int, default=100, help="rows per endpoint request")
    parser.add_argument("--latency-requests", type=int, default=20)
    args = parser.parse_args()

    meta = load_metadata()
    threshold = float(meta["decision_threshold"])
    features, raw = build_test_features(meta)
    labels = pd.read_csv(config.SAGEMAKER_DATA / "test_labels.csv")
    assert (labels[config.RECORD_ID].to_numpy() == raw[config.RECORD_ID].to_numpy()).all()

    inference: dict = {"source": args.source, "records_sent": int(len(features)),
                       "labels_sent": False, "model_version": meta["model_version"]}
    if args.source == "endpoint":
        client = FailureClient(args.endpoint)
        inference["endpoint"] = client.endpoint
        scores, inference["bulk"] = endpoint_scores(client, features, args.chunk)
        inference["single_request_latency"] = single_request_latency(client, features, args.latency_requests)
    elif args.source == "batch":
        out_file = config.RESULTS / "batch_raw_output.csv"
        scores = parse_scores(out_file.read_text())
        batch_info = config.RESULTS / "batch_transform.json"
        if batch_info.exists():
            inference["batch_job"] = json.loads(batch_info.read_text())
    else:
        print("WARNING: local source is a dry run with the saved model, not cloud inference.")
        scores = [float(s) for s in predict_scores(load_booster(deployed_model_path()), features)]

    if len(scores) != len(features):
        raise SystemExit(f"Got {len(scores)} predictions for {len(features)} records - order cannot be trusted.")

    scores = np.asarray(scores, dtype=float)
    preds = (scores >= threshold).astype(int)
    out = pd.DataFrame({
        "row_index": labels["row_index"],
        config.RECORD_ID: labels[config.RECORD_ID],
        "score": scores,
        "predicted_class": preds,
        "actual": labels[config.TARGET],  # joined after inference, never sent
    })
    out.to_csv(config.RESULTS / f"test_predictions_{args.source}.csv", index=False)

    y_true = labels[config.TARGET].to_numpy()
    deployed = classification_metrics(y_true, preds)
    baseline = classification_metrics(y_true, np.zeros_like(y_true))  # majority class = 0

    # Consistency: deployed outputs vs the same saved model scored locally.
    local_scores = predict_scores(load_booster(deployed_model_path()), features)
    local_preds = (local_scores >= threshold).astype(int)
    diff = np.abs(scores - local_scores)
    pos_idx = np.where(y_true == 1)[0][:3].tolist()
    neg_idx = np.where(y_true == 0)[0][:3].tolist()
    disagree_idx = np.where(preds != local_preds)[0][:5].tolist()
    sample = sorted(set(pos_idx + neg_idx + disagree_idx))
    consistency = {
        "compared_with": str(deployed_model_path().relative_to(config.ROOT)),
        "rows_compared": int(len(scores)),
        "class_agreement": float(np.mean(preds == local_preds)),
        "max_abs_score_difference": float(diff.max()),
        "cases": [
            {"row_index": int(i), "record_id": int(labels[config.RECORD_ID][i]),
             "deployed_score": round(float(scores[i]), 7), "local_score": round(float(local_scores[i]), 7),
             "deployed_class": int(preds[i]), "local_class": int(local_preds[i])}
            for i in sample
        ],
    }

    errors = raw.assign(score=scores, predicted_class=preds, actual=y_true)
    errors = errors[errors.predicted_class != errors.actual].copy()
    errors["error_type"] = np.where(errors.actual == 1, "false negative (missed failure)", "false positive (false alarm)")
    errors.to_csv(config.RESULTS / f"errors_{args.source}.csv", index=False)

    report = {
        "inference": inference,
        "threshold": threshold,
        "test_class_counts": {"0": int((y_true == 0).sum()), "1": int((y_true == 1).sum())},
        "deployed_model": deployed,
        "majority_baseline": baseline,
        "consistency_check": consistency,
    }
    (config.RESULTS / f"deployed_evaluation_{args.source}.json").write_text(json.dumps(report, indent=2))
    plot_confusion(deployed, args.source)

    md = [
        f"# Held-out test evaluation ({args.source}, n = {deployed['n']}, {report['test_class_counts']['1']} failures)",
        "",
        "| Model | Accuracy | Precision (1) | Recall (1) | F1 (1) | TP | FP | FN | TN |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in (("Deployed XGBoost", deployed), ("Majority baseline", baseline)):
        md.append(f"| {name} | {m['accuracy']} | {m['precision_1']} | {m['recall_1']} | {m['f1_1']} | "
                  f"{m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} |")
    md += ["", f"Consistency with saved model: class agreement {consistency['class_agreement']:.4f}, "
               f"max score difference {consistency['max_abs_score_difference']:.2e}."]
    (config.RESULTS / f"deployed_evaluation_{args.source}.md").write_text("\n".join(md) + "\n")

    print("\n".join(md))
    if "single_request_latency" in inference:
        print(f"\nSingle-request latency: {inference['single_request_latency']}")
        print(f"Bulk: {inference['bulk']}")


if __name__ == "__main__":
    main()
