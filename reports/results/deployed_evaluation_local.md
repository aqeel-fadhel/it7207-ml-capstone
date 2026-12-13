# Held-out test evaluation (local, n = 1500, 51 failures)

| Model | Accuracy | Precision (1) | Recall (1) | F1 (1) | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|
| Deployed XGBoost | 0.9893 | 0.8889 | 0.7843 | 0.8333 | 40 | 5 | 11 | 1444 |
| Majority baseline | 0.966 | 0.0 | 0.0 | 0.0 | 0 | 0 | 51 | 1449 |

Consistency with saved model: class agreement 1.0000, max score difference 0.00e+00.
