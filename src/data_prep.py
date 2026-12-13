"""Step 1: verify, inspect, plot and split the AI4I 2020 dataset.

Run from the repository root:
    python -m src.data_prep

Outputs
    reports/results/data_inspection.json   types, missing values, duplicates, classes
    reports/figures/fig1_class_distribution.png
    reports/figures/fig2_torque_vs_speed.png
    data/processed/{train,validation,test}.csv
    reports/results/split_summary.json
"""
from __future__ import annotations

import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src import config  # noqa: E402


def sha256_of(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def inspect(df: pd.DataFrame, checksum: str) -> dict:
    model_cols = list(config.RAW_TO_KEY) + [config.TARGET_COLUMN]
    counts = df[config.TARGET_COLUMN].value_counts().sort_index()
    report = {
        "file": config.DATA_RAW.name,
        "sha256": checksum,
        "checksum_matches_expected": checksum == config.EXPECTED_SHA256,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values_per_column": {c: int(v) for c, v in df.isna().sum().items()},
        "total_missing_values": int(df.isna().sum().sum()),
        "duplicate_rows_full": int(df.duplicated().sum()),
        "duplicate_rows_on_model_columns": int(df.duplicated(subset=model_cols).sum()),
        "duplicate_ids": int(df[config.ID_COLUMN].duplicated().sum()),
        "class_counts": {str(k): int(v) for k, v in counts.items()},
        "class_percent": {str(k): round(100 * v / len(df), 2) for k, v in counts.items()},
        "type_counts": {k: int(v) for k, v in df["Type"].value_counts().items()},
        "failure_rate_by_type_percent": {
            k: round(100 * v, 2)
            for k, v in df.groupby("Type")[config.TARGET_COLUMN].mean().items()
        },
        "numeric_summary": df[list(config.RAW_TO_KEY)[1:]].describe().round(2).to_dict(),
        # Failure-mode flags vs target: shows why they must be excluded (leakage).
        "rows_with_any_failure_mode_flag": int(df[["TWF", "HDF", "PWF", "OSF", "RNF"]].any(axis=1).sum()),
        "failures_without_mode_flag": int(
            ((df[config.TARGET_COLUMN] == 1) & ~df[["TWF", "HDF", "PWF", "OSF", "RNF"]].any(axis=1)).sum()
        ),
    }
    return report


def plot_class_distribution(df: pd.DataFrame) -> None:
    counts = df[config.TARGET_COLUMN].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["0 - No failure", "1 - Failure"], counts.values, color=["#4C78A8", "#E45756"])
    for bar, value in zip(bars, counts.values):
        ax.annotate(
            f"{value:,} ({100 * value / len(df):.1f}%)",
            (bar.get_x() + bar.get_width() / 2, value),
            ha="center", va="bottom", fontsize=10,
        )
    ax.set_title("Class distribution of Machine failure (n = 10,000)")
    ax.set_xlabel("Machine failure (target)")
    ax.set_ylabel("Number of records")
    ax.set_ylim(0, counts.max() * 1.12)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "fig1_class_distribution.png", dpi=150)
    plt.close(fig)


def plot_torque_vs_speed(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ok = df[df[config.TARGET_COLUMN] == 0]
    bad = df[df[config.TARGET_COLUMN] == 1]
    ax.scatter(ok["Rotational speed [rpm]"], ok["Torque [Nm]"], s=4, alpha=0.25,
               color="#4C78A8", label=f"No failure (n={len(ok):,})")
    ax.scatter(bad["Rotational speed [rpm]"], bad["Torque [Nm]"], s=12, alpha=0.85,
               color="#E45756", label=f"Failure (n={len(bad):,})")
    ax.set_title("Torque vs rotational speed, coloured by Machine failure")
    ax.set_xlabel("Rotational speed [rpm]")
    ax.set_ylabel("Torque [Nm]")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "fig2_torque_vs_speed.png", dpi=150)
    plt.close(fig)


def make_splits(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    tidy = df.rename(columns=config.RAW_TO_KEY).rename(
        columns={config.ID_COLUMN: config.RECORD_ID, config.TARGET_COLUMN: config.TARGET}
    )
    # Keep only the record id (for traceability, never a feature), six inputs, target.
    tidy = tidy[[config.RECORD_ID] + config.INPUT_FIELDS + [config.TARGET]]

    train, temp = train_test_split(
        tidy, train_size=config.TRAIN_FRACTION, stratify=tidy[config.TARGET],
        random_state=config.SEED,
    )
    validation, test = train_test_split(
        temp, test_size=0.5, stratify=temp[config.TARGET], random_state=config.SEED,
    )
    return {"train": train, "validation": validation, "test": test}


def main() -> None:
    for folder in (config.FIGURES, config.RESULTS, config.DATA_PROCESSED):
        folder.mkdir(parents=True, exist_ok=True)

    if not config.DATA_RAW.exists():
        raise SystemExit(f"Dataset not found at {config.DATA_RAW}. Download it from {config.DATASET_URL}")

    checksum = sha256_of(config.DATA_RAW)
    df = pd.read_csv(config.DATA_RAW)

    report = inspect(df, checksum)
    (config.RESULTS / "data_inspection.json").write_text(json.dumps(report, indent=2))
    print(f"SHA-256: {checksum}  (matches expected: {report['checksum_matches_expected']})")
    print(f"Shape: {df.shape}; missing values: {report['total_missing_values']}; "
          f"duplicate rows: {report['duplicate_rows_full']} "
          f"(on model columns: {report['duplicate_rows_on_model_columns']})")
    print(f"Class counts: {report['class_counts']}  ({report['class_percent']} %)")

    plot_class_distribution(df)
    plot_torque_vs_speed(df)

    splits = make_splits(df)
    summary = {"seed": config.SEED, "method": "stratified 70/15/15 (train_test_split twice)"}
    for name, part in splits.items():
        part.to_csv(config.DATA_PROCESSED / f"{name}.csv", index=False)
        counts = part[config.TARGET].value_counts().sort_index()
        summary[name] = {
            "rows": int(len(part)),
            "class_0": int(counts.get(0, 0)),
            "class_1": int(counts.get(1, 0)),
            "failure_percent": round(100 * counts.get(1, 0) / len(part), 2),
        }
        print(f"{name:<10} rows={len(part):>5}  class0={summary[name]['class_0']:>5}  "
              f"class1={summary[name]['class_1']:>3}")

    ids = [set(p[config.RECORD_ID]) for p in splits.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "splits overlap"
    (config.RESULTS / "split_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
