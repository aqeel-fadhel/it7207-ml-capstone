"""Redraw the report figures from saved results, without re-running data prep or AWS.

Run:  python tools/redraw_figures.py
Uses data/ai4i2020.csv and reports/results/deployed_evaluation_<source>.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.data_prep import plot_class_distribution, plot_torque_vs_speed  # noqa: E402
from src.evaluate import plot_confusion  # noqa: E402


def main() -> None:
    df = pd.read_csv(config.DATA_RAW)
    plot_class_distribution(df)
    plot_torque_vs_speed(df)
    for source in ("endpoint", "batch", "local"):
        result = config.RESULTS / f"deployed_evaluation_{source}.json"
        if result.exists():
            plot_confusion(json.loads(result.read_text())["deployed_model"], source)
    print("Figures redrawn in", config.FIGURES)


if __name__ == "__main__":
    main()
