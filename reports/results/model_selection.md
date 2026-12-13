# Validation results (n = 1,500)

| Model | Accuracy | Precision (1) | Recall (1) | F1 (1) | TP | FP | FN | TN | Train time (s) |
|---|---|---|---|---|---|---|---|---|---|
| majority_baseline | 0.966 | 0.0 | 0.0 | 0.0 | 0 | 0 | 51 | 1449 | - |
| xgb_base | 0.9827 | 0.8205 | 0.6275 | 0.7111 | 32 | 7 | 19 | 1442 | 0.125 |
| xgb_derived (selected) | 0.986 | 0.8261 | 0.7451 | 0.7835 | 38 | 8 | 13 | 1441 | 0.132 |

Selection rule: highest validation F1 for class 1; ties keep the simpler model.
Selected: **xgb_derived**. The test set was not used.
