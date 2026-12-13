"""Input validation and feature preparation shared by training and inference.

The same code path is used when building the training matrix and when the
client prepares a technician's readings, so feature order and encoding cannot
drift apart. Settings are saved to JSON with the model and reloaded at
inference time.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from src import config

# Quality variant Low / Medium / High is genuinely ordered, so an ordinal code
# is a fair encoding for a tree model. This mapping is fixed, not learned.
TYPE_MAP = {"L": 0, "M": 1, "H": 2}

# Hard limits: values outside these are physically implausible for this
# workshop and are rejected before anything is sent to AWS.
PHYSICAL_LIMITS = {
    "air_temperature_k": (250.0, 400.0),
    "process_temperature_k": (250.0, 400.0),
    "rotational_speed_rpm": (0.0, 5000.0),
    "torque_nm": (0.0, 150.0),
    "tool_wear_min": (0.0, 500.0),
}

BASE_FEATURES = [
    "type_code",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]
DERIVED_FEATURES = ["power_w", "temp_diff_k"]


class InputValidationError(ValueError):
    """Raised when a record fails validation; `errors` lists every problem."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def _to_number(name: str, value: Any, errors: list[str]) -> float | None:
    if isinstance(value, bool):  # bool is a subclass of int; reject explicitly
        errors.append(f"{name}: expected a number, got a boolean")
        return None
    if isinstance(value, Real):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            errors.append(f"{name}: '{value}' is not numeric")
            return None
    else:
        errors.append(f"{name}: expected a number, got {type(value).__name__}")
        return None
    if not math.isfinite(number):
        errors.append(f"{name}: value must be finite (got {value!r})")
        return None
    return number


def validate_record(record: dict[str, Any]) -> dict[str, Any]:
    """Check one raw reading and return a cleaned copy.

    Raises InputValidationError listing all problems found, so the technician
    can fix everything in one go.
    """
    if not isinstance(record, dict):
        raise InputValidationError(["record must be a JSON object / dict"])

    errors: list[str] = []
    clean: dict[str, Any] = {}

    missing = [f for f in config.INPUT_FIELDS if f not in record or record[f] is None]
    errors.extend(f"{f}: missing required field" for f in missing)

    if "type" not in missing:
        raw_type = record["type"]
        code = raw_type.strip().upper() if isinstance(raw_type, str) else raw_type
        if code not in TYPE_MAP:
            errors.append(f"type: unsupported value {raw_type!r}; expected one of L, M, H")
        else:
            clean["type"] = code

    for name in config.NUMERIC_FIELDS:
        if name in missing:
            continue
        number = _to_number(name, record[name], errors)
        if number is None:
            continue
        low, high = PHYSICAL_LIMITS[name]
        if not low <= number <= high:
            errors.append(f"{name}: {number} is outside the plausible range [{low}, {high}]")
            continue
        clean[name] = number

    if errors:
        raise InputValidationError(errors)
    return clean


@dataclass
class Preprocessor:
    """Turns validated raw inputs into the ordered numeric model matrix."""

    use_derived_features: bool = False
    training_ranges: dict[str, list[float]] = field(default_factory=dict)

    @property
    def feature_names(self) -> list[str]:
        return BASE_FEATURES + (DERIVED_FEATURES if self.use_derived_features else [])

    def fit(self, train_df: pd.DataFrame) -> "Preprocessor":
        """Learn the observed range of each numeric input from TRAINING data only.

        These ranges are used to warn when an inference input lies outside
        what the model has seen; nothing is fitted on validation or test data.
        """
        self.training_ranges = {
            name: [float(train_df[name].min()), float(train_df[name].max())]
            for name in config.NUMERIC_FIELDS
        }
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        out["type_code"] = df["type"].map(TYPE_MAP).astype(float)
        if out["type_code"].isna().any():
            raise InputValidationError(["type: unsupported value in input data"])
        for name in config.NUMERIC_FIELDS:
            out[name] = df[name].astype(float)
        if self.use_derived_features:
            # Mechanical power P = torque * angular speed (rad/s)
            out["power_w"] = out["torque_nm"] * out["rotational_speed_rpm"] * 2 * math.pi / 60
            # Heat-dissipation proxy: gap between process and air temperature
            out["temp_diff_k"] = out["process_temperature_k"] - out["air_temperature_k"]
        return out[self.feature_names]

    def range_warnings(self, clean: dict[str, Any]) -> list[str]:
        warnings = []
        for name, (low, high) in self.training_ranges.items():
            if not low <= clean[name] <= high:
                warnings.append(
                    f"{name}={clean[name]} is outside the training range [{low}, {high}]; "
                    "the prediction is less reliable"
                )
        return warnings

    def transform_record(self, record: dict[str, Any]) -> tuple[np.ndarray, dict, list[str]]:
        """Validate one raw record and return (feature row, cleaned record, warnings)."""
        clean = validate_record(record)
        row = self.transform(pd.DataFrame([clean])).to_numpy(dtype=float)[0]
        return row, clean, self.range_warnings(clean)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_fields": config.INPUT_FIELDS,
            "feature_order": self.feature_names,
            "type_encoding": TYPE_MAP,
            "use_derived_features": self.use_derived_features,
            "derived_feature_formulas": {
                "power_w": "torque_nm * rotational_speed_rpm * 2 * pi / 60",
                "temp_diff_k": "process_temperature_k - air_temperature_k",
            }
            if self.use_derived_features
            else {},
            "physical_limits": PHYSICAL_LIMITS,
            "training_ranges": self.training_ranges,
            "scaling": "none (tree model is insensitive to monotonic scaling)",
        }

    @classmethod
    def from_dict(cls, settings: dict[str, Any]) -> "Preprocessor":
        if settings.get("type_encoding", TYPE_MAP) != TYPE_MAP:
            raise ValueError("Saved type encoding does not match this code version")
        pre = cls(
            use_derived_features=bool(settings["use_derived_features"]),
            training_ranges={k: list(v) for k, v in settings["training_ranges"].items()},
        )
        if pre.feature_names != settings["feature_order"]:
            raise ValueError("Saved feature order does not match this code version")
        return pre
