import math

import pandas as pd
import pytest

from src.preprocessing import (
    BASE_FEATURES,
    DERIVED_FEATURES,
    InputValidationError,
    Preprocessor,
    validate_record,
)

VALID = {
    "type": "M",
    "air_temperature_k": 298.1,
    "process_temperature_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 0,
}


def test_valid_record_passes():
    clean = validate_record(VALID)
    assert clean["type"] == "M"
    assert clean["rotational_speed_rpm"] == 1551.0


def test_lowercase_type_and_numeric_string_accepted():
    clean = validate_record({**VALID, "type": " l ", "torque_nm": "40.5"})
    assert clean["type"] == "L" and clean["torque_nm"] == 40.5


def test_missing_field_rejected():
    rec = dict(VALID)
    del rec["torque_nm"]
    with pytest.raises(InputValidationError, match="torque_nm: missing"):
        validate_record(rec)


def test_unsupported_type_rejected():
    with pytest.raises(InputValidationError, match="unsupported value 'X'"):
        validate_record({**VALID, "type": "X"})


def test_non_numeric_rejected():
    with pytest.raises(InputValidationError, match="'abc' is not numeric"):
        validate_record({**VALID, "air_temperature_k": "abc"})


@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan, "inf", "NaN"])
def test_non_finite_rejected(bad):
    with pytest.raises(InputValidationError, match="finite"):
        validate_record({**VALID, "tool_wear_min": bad})


def test_boolean_rejected():
    with pytest.raises(InputValidationError, match="boolean"):
        validate_record({**VALID, "torque_nm": True})


def test_out_of_physical_range_rejected():
    with pytest.raises(InputValidationError, match="plausible range"):
        validate_record({**VALID, "rotational_speed_rpm": -10})


def test_all_errors_reported_together():
    with pytest.raises(InputValidationError) as exc:
        validate_record({"type": "Z", "air_temperature_k": "hot"})
    assert len(exc.value.errors) >= 5  # bad type, bad number, 4 missing


def test_feature_order_and_derived_values():
    pre = Preprocessor(use_derived_features=True)
    pre.fit(pd.DataFrame([validate_record(VALID)]))
    row, _, _ = pre.transform_record(VALID)
    assert pre.feature_names == BASE_FEATURES + DERIVED_FEATURES
    assert row[0] == 1.0  # M -> 1
    assert row[6] == pytest.approx(42.8 * 1551 * 2 * math.pi / 60)
    assert row[7] == pytest.approx(308.6 - 298.1)


def test_settings_round_trip():
    pre = Preprocessor(use_derived_features=True)
    pre.fit(pd.DataFrame([validate_record(VALID)]))
    again = Preprocessor.from_dict(pre.to_dict())
    assert again.feature_names == pre.feature_names
    assert again.training_ranges == pre.training_ranges


def test_range_warning_outside_training_data():
    pre = Preprocessor().fit(pd.DataFrame([validate_record(VALID)]))
    _, _, warnings = pre.transform_record({**VALID, "torque_nm": 70})
    assert any("torque_nm" in w for w in warnings)
