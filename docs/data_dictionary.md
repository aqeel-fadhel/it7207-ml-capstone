# Data dictionary

Source: Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine Learning
Repository. https://doi.org/10.24432/C5HS5C. Licence: CC BY 4.0.
File `ai4i2020.csv`, 10,000 rows × 14 columns, SHA-256
`DC6630CD9B1F0F853922FAD78A1B6436570D3F1EC863F1DD5C4340AC56BC8A8E`.

## Model inputs (the six raw readings)

| Client key | Original column | Type | Unit | Valid input | Observed range (full data) |
|---|---|---|---|---|---|
| `type` | Type | categorical | – | `L`, `M` or `H` (case-insensitive) | L 6,000 / M 2,997 / H 1,003 |
| `air_temperature_k` | Air temperature [K] | float | kelvin | finite, 250–400 | 295.3 – 304.5 |
| `process_temperature_k` | Process temperature [K] | float | kelvin | finite, 250–400 | 305.7 – 313.8 |
| `rotational_speed_rpm` | Rotational speed [rpm] | float | rpm | finite, 0–5000 | 1,168 – 2,886 |
| `torque_nm` | Torque [Nm] | float | N·m | finite, 0–150 | 3.8 – 76.6 |
| `tool_wear_min` | Tool wear [min] | float | minutes | finite, 0–500 | 0 – 253 |

Inputs outside the *training* range are accepted but return a warning.

## Model features (after preprocessing, in this order)

| # | Feature | Derivation |
|---|---|---|
| 0 | `type_code` | L→0, M→1, H→2 (ordinal: low/medium/high quality variant) |
| 1 | `air_temperature_k` | unchanged |
| 2 | `process_temperature_k` | unchanged |
| 3 | `rotational_speed_rpm` | unchanged |
| 4 | `torque_nm` | unchanged |
| 5 | `tool_wear_min` | unchanged |
| 6 | `power_w` | `torque_nm × rotational_speed_rpm × 2π / 60` |
| 7 | `temp_diff_k` | `process_temperature_k − air_temperature_k` |

Features 6–7 come from the controlled change and are used because that model was selected.
The authoritative order is `preprocessing.feature_order` in `model/model_metadata.json`.

## Target

| Key | Original column | Values |
|---|---|---|
| `machine_failure` | Machine failure | 1 = failure recorded for this reading, 0 = no failure (3.39 % positive) |

## Excluded columns

| Column | Reason |
|---|---|
| `UDI` | Row identifier. Kept only as `record_id` to trace predictions, never a feature |
| `Product ID` | Identifier; encodes the Type letter plus a serial number |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | Failure-mode flags. Recorded *with* the failure, so they leak the answer |
