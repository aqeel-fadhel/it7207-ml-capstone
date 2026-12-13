"""Central settings for the AI4I 2020 predictive-maintenance capstone.

Everything that must stay identical between training, packaging and inference
(paths, seed, feature names, hyperparameters) lives here so it is defined once.
AWS values are read from environment variables so no account details are
hard-coded in the public repository.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "ai4i2020.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
SAGEMAKER_DATA = DATA_PROCESSED / "sagemaker"
FIGURES = ROOT / "reports" / "figures"
RESULTS = ROOT / "reports" / "results"
MODEL_DIR = ROOT / "model"

# ---------------------------------------------------------------- dataset
DATASET_CITATION = (
    "Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset [Dataset]. "
    "UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C (CC BY 4.0)"
)
DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)
# SHA-256 of the ai4i2020.csv file used for this project (checked in data_prep).
EXPECTED_SHA256 = "DC6630CD9B1F0F853922FAD78A1B6436570D3F1EC863F1DD5C4340AC56BC8A8E"

TARGET_COLUMN = "Machine failure"
ID_COLUMN = "UDI"
# Columns deliberately excluded: identifiers and failure-mode flags (leak the target).
EXCLUDED_COLUMNS = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]

# Raw CSV column -> short input key used by the client and processed files.
RAW_TO_KEY = {
    "Type": "type",
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}
INPUT_FIELDS = list(RAW_TO_KEY.values())  # the six inputs, in this order
NUMERIC_FIELDS = INPUT_FIELDS[1:]
TARGET = "machine_failure"
RECORD_ID = "record_id"

# ---------------------------------------------------------------- split
SEED = 42
TRAIN_FRACTION = 0.70  # remaining 30 % is split 50/50 into validation and test

# ---------------------------------------------------------------- model
MODEL_NAME = "ai4i-failure-xgb"
MODEL_VERSION = "1.0.0"
DECISION_THRESHOLD = 0.5  # fixed; the controlled change is a feature change

# Same hyperparameters are used locally and in the SageMaker built-in
# XGBoost 1.7-1 container so the two can be compared directly.
XGB_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "max_depth": 4,
    "eta": 0.1,
    "subsample": 0.8,
    "min_child_weight": 1,
    "tree_method": "hist",
    "seed": SEED,
}
NUM_ROUND = 200

# ---------------------------------------------------------------- AWS (placeholders)
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
S3_BUCKET = os.environ.get("CAPSTONE_S3_BUCKET", "<your-bucket>")
S3_PREFIX = os.environ.get("CAPSTONE_S3_PREFIX", "it7207-capstone")
SAGEMAKER_ROLE = os.environ.get("SAGEMAKER_ROLE_ARN", "<your-execution-role-arn>")
XGB_CONTAINER_VERSION = "1.7-1"
