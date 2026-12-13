"""Step 2: baseline, main XGBoost classifier, one controlled change, model selection.

Run from the repository root (after src.data_prep):
    python -m src.train_select

Only the training and validation splits are used here. The test split is not
read for any decision; it is only converted to SageMaker's headerless CSV
format (inputs without labels) once the final model has been chosen.

Controlled change: add two physically motivated features derived from the six
inputs (mechanical power and process-air temperature gap). Everything else -
data, split, hyperparameters, seed, threshold - is held constant.

Outputs
    reports/results/model_selection.json / .md
    model/xgboost-model, model/model.tar.gz, model/model_metadata.json
    data/processed/sagemaker/{train,validation,test_features,test_labels}.csv
"""
from __future__ import annotations

import json
import platform
import sys
import tarfile
import time
from datetime import datetime, timezone
from importlib import metadata

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score

from src import config
from src.metrics import classification_metrics
from src.preprocessing import Preprocessor

CANDIDATES = {
    "xgb_base": {
        "use_derived_features": False,
        "reason": "Main classifier: XGBoost on the six encoded inputs.",
    },
    "xgb_derived": {
        "use_derived_features": True,
        "reason": (
            "Controlled change: add power_w = torque x angular speed and "
            "temp_diff_k = process - air temperature. Power and heat dissipation "
            "are known failure mechanisms in this dataset's documentation, and "
            "giving them explicitly may let shallow trees separate them with fewer splits."
        ),
    },
}

PACKAGES = ["xgboost", "scikit-learn", "pandas", "numpy", "matplotlib", "boto3"]


def environment_info() -> dict:
    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "not installed"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
    }


def load_split(name: str) -> pd.DataFrame:
    return pd.read_csv(config.DATA_PROCESSED / f"{name}.csv")


def train_candidate(name: str, spec: dict, train: pd.DataFrame, val: pd.DataFrame) -> dict:
    pre = Preprocessor(use_derived_features=spec["use_derived_features"]).fit(train)
    x_train, x_val = pre.transform(train), pre.transform(val)
    y_train, y_val = train[config.TARGET].to_numpy(), val[config.TARGET].to_numpy()

    # No feature names on the DMatrix: the SageMaker container receives headerless
    # CSV, so the saved booster must not expect names. Order is fixed by `pre`.
    dtrain = xgb.DMatrix(x_train.to_numpy(), label=y_train)
    dval = xgb.DMatrix(x_val.to_numpy(), label=y_val)

    start = time.perf_counter()
    booster = xgb.train(config.XGB_PARAMS, dtrain, num_boost_round=config.NUM_ROUND)
    runtime = time.perf_counter() - start

    scores = booster.predict(dval)
    preds = (scores >= config.DECISION_THRESHOLD).astype(int)
    result = {
        "settings": {
            **config.XGB_PARAMS,
            "num_round": config.NUM_ROUND,
            "threshold": config.DECISION_THRESHOLD,
            "use_derived_features": spec["use_derived_features"],
            "features": pre.feature_names,
        },
        "reason": spec["reason"],
        "train_runtime_seconds": round(runtime, 3),
        "validation": classification_metrics(y_val, preds),
        "validation_average_precision": round(float(average_precision_score(y_val, scores)), 4),
    }
    print(f"{name:<12} {result['validation']}  AP={result['validation_average_precision']}  "
          f"time={result['train_runtime_seconds']}s")
    return {"result": result, "booster": booster, "preprocessor": pre}


def write_markdown(results: dict, selected: str) -> None:
    lines = [
        "| Model | Accuracy | Precision (1) | Recall (1) | F1 (1) | TP | FP | FN | TN | Train time (s) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        m = r["validation"]
        lines.append(
            f"| {name}{' (selected)' if name == selected else ''} | {m['accuracy']} | "
            f"{m['precision_1']} | {m['recall_1']} | {m['f1_1']} | {m['tp']} | {m['fp']} | "
            f"{m['fn']} | {m['tn']} | {r.get('train_runtime_seconds', '-')} |"
        )
    text = "# Validation results (n = 1,500)\n\n" + "\n".join(lines) + (
        f"\n\nSelection rule: highest validation F1 for class 1; ties keep the simpler model.\n"
        f"Selected: **{selected}**. The test set was not used.\n"
    )
    (config.RESULTS / "model_selection.md").write_text(text)


def export_sagemaker_csvs(pre: Preprocessor, splits: dict[str, pd.DataFrame]) -> None:
    """Built-in XGBoost expects headerless CSV with the label in the first column."""
    config.SAGEMAKER_DATA.mkdir(parents=True, exist_ok=True)
    for name in ("train", "validation"):
        part = splits[name]
        frame = pre.transform(part)
        frame.insert(0, config.TARGET, part[config.TARGET].to_numpy())
        frame.to_csv(config.SAGEMAKER_DATA / f"{name}.csv", header=False, index=False)

    test = splits["test"]
    # Inference inputs: features only, no label, row order preserved.
    pre.transform(test).to_csv(config.SAGEMAKER_DATA / "test_features.csv", header=False, index=False)
    # Separate index so each prediction can be matched back to its record and label.
    pd.DataFrame({
        "row_index": np.arange(len(test)),
        config.RECORD_ID: test[config.RECORD_ID].to_numpy(),
        config.TARGET: test[config.TARGET].to_numpy(),
    }).to_csv(config.SAGEMAKER_DATA / "test_labels.csv", index=False)
    # Raw (unprocessed) test inputs for the client, which applies preprocessing itself.
    test[[config.RECORD_ID] + config.INPUT_FIELDS].to_csv(
        config.SAGEMAKER_DATA / "test_raw_inputs.csv", index=False
    )


def package_model(name: str, chosen: dict, results: dict, env: dict) -> None:
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_file = config.MODEL_DIR / "xgboost-model"  # file name the SageMaker container loads
    chosen["booster"].save_model(str(model_file))
    with tarfile.open(config.MODEL_DIR / "model.tar.gz", "w:gz") as tar:
        tar.add(model_file, arcname="xgboost-model")

    from src.data_prep import sha256_of

    meta = {
        "model_name": config.MODEL_NAME,
        "model_version": config.MODEL_VERSION,
        "selected_candidate": name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "algorithm": "XGBoost gradient-boosted trees (binary:logistic)",
        "hyperparameters": {**config.XGB_PARAMS, "num_round": config.NUM_ROUND},
        "decision_threshold": config.DECISION_THRESHOLD,
        "output": {
            "score": "XGBoost binary:logistic output in [0, 1]; a ranking score, NOT a calibrated probability",
            "predicted_class": "1 (failure) if score >= decision_threshold else 0 (no failure)",
        },
        "preprocessing": chosen["preprocessor"].to_dict(),
        "units": {
            "type": "product quality variant L / M / H",
            "air_temperature_k": "kelvin",
            "process_temperature_k": "kelvin",
            "rotational_speed_rpm": "revolutions per minute",
            "torque_nm": "newton metres",
            "tool_wear_min": "minutes",
        },
        "validation_metrics": results[name]["validation"],
        "dataset": {
            "citation": config.DATASET_CITATION,
            "file": config.DATA_RAW.name,
            "sha256": sha256_of(config.DATA_RAW),
            "split": "stratified 70/15/15, seed 42",
        },
        "environment": env,
        "sagemaker_container": f"sagemaker-xgboost:{config.XGB_CONTAINER_VERSION}",
        "model_file_bytes": model_file.stat().st_size,
    }
    (config.MODEL_DIR / "model_metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {model_file.name} ({meta['model_file_bytes']:,} bytes), model.tar.gz, model_metadata.json")


def main() -> None:
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    splits = {n: load_split(n) for n in ("train", "validation", "test")}
    train, val = splits["train"], splits["validation"]

    results: dict[str, dict] = {}

    baseline = DummyClassifier(strategy="most_frequent").fit(
        train[config.INPUT_FIELDS[1:]], train[config.TARGET]
    )
    base_preds = baseline.predict(val[config.INPUT_FIELDS[1:]])
    results["majority_baseline"] = {
        "settings": {"strategy": "most_frequent", "predicts": int(baseline.classes_[np.argmax(baseline.class_prior_)])},
        "validation": classification_metrics(val[config.TARGET], base_preds),
    }
    print(f"{'baseline':<12} {results['majority_baseline']['validation']}")

    trained = {}
    for name, spec in CANDIDATES.items():
        trained[name] = train_candidate(name, spec, train, val)
        results[name] = trained[name]["result"]

    base_f1 = results["xgb_base"]["validation"]["f1_1"]
    derived_f1 = results["xgb_derived"]["validation"]["f1_1"]
    selected = "xgb_derived" if derived_f1 > base_f1 else "xgb_base"
    print(f"Selected: {selected} (validation F1 base={base_f1}, derived={derived_f1})")

    env = environment_info()
    output = {
        "selection_rule": "highest validation F1 for class 1; ties keep the simpler xgb_base",
        "selected": selected,
        "test_set_used": False,
        "environment": env,
        "results": results,
    }
    (config.RESULTS / "model_selection.json").write_text(json.dumps(output, indent=2))
    write_markdown(results, selected)

    chosen = trained[selected]
    export_sagemaker_csvs(chosen["preprocessor"], splits)
    package_model(selected, chosen, results, env)


if __name__ == "__main__":
    main()
