"""Classification metrics for the failure class (label 1)."""
from __future__ import annotations

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def classification_metrics(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_1": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_1": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n": int(len(y_true)),
    }
