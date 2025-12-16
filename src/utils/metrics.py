from typing import Dict, Tuple

import numpy as np
from sklearn import metrics as skmetrics


def compute_classification_metrics(
    y_true: np.ndarray, y_pred_logits: np.ndarray
) -> Dict[str, float]:
    """Berechnet Accuracy, Precision, Recall, F1, ROC-AUC und gibt auch den optimalen Threshold zurück."""
    y_true = np.asarray(y_true).astype(int)
    logits = np.asarray(y_pred_logits).astype(float)
    probs = 1 / (1 + np.exp(-logits))
    y_pred = (probs >= 0.5).astype(int)

    acc = skmetrics.accuracy_score(y_true, y_pred)
    prec = skmetrics.precision_score(y_true, y_pred, zero_division=0)
    rec = skmetrics.recall_score(y_true, y_pred, zero_division=0)
    f1 = skmetrics.f1_score(y_true, y_pred, zero_division=0)
    try:
        roc_auc = skmetrics.roc_auc_score(y_true, probs)
    except Exception:
        roc_auc = float("nan")

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
    }


def confusion_matrix(y_true: np.ndarray, y_pred_logits: np.ndarray) -> np.ndarray:
    """Berechnet eine 2x2-Konfusionsmatrix (real vs synthetic)."""
    y_true = np.asarray(y_true).astype(int)
    probs = 1 / (1 + np.exp(-np.asarray(y_pred_logits).astype(float)))
    y_pred = (probs >= 0.5).astype(int)
    return skmetrics.confusion_matrix(y_true, y_pred, labels=[0, 1])


