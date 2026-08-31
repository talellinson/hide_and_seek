"""Scoring for masks and for predictions.

``mask_metrics`` needs a per-instance ground truth ``g`` (same shape as the mask, 1 where a
feature genuinely drives that instance's label). Its rates are reported on a percent scale.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

__all__ = ["mask_metrics", "classification_metrics", "regression_metrics"]

# Divide-by-zero guards for rows where nothing is relevant or nothing was selected. The two
# magnitudes differ only because the reference implementation used them that way; they are
# kept as-is so scores stay comparable with previously published numbers.
_RATE_EPS = 1e-8
_F1_EPS = 1e-10


def mask_metrics(binary_mask: np.ndarray, g_truth: np.ndarray) -> dict:
    """Per-instance true-positive rate, false-discovery rate and F1, averaged over rows."""
    binary_mask = np.asarray(binary_mask, dtype=float)
    g_truth = np.asarray(g_truth, dtype=float)
    if binary_mask.shape != g_truth.shape:
        raise ValueError(
            f"binary_mask shape {binary_mask.shape} does not match g_truth shape {g_truth.shape}"
        )

    tp = (binary_mask * g_truth).sum(axis=1)
    fp = (binary_mask * (1.0 - g_truth)).sum(axis=1)
    fn = ((1.0 - binary_mask) * g_truth).sum(axis=1)

    tpr = 100.0 * tp / (g_truth.sum(axis=1) + _RATE_EPS)
    fdr = 100.0 * fp / (binary_mask.sum(axis=1) + _RATE_EPS)
    f1 = 2.0 * tp / (2.0 * tp + fp + fn + _F1_EPS)

    return {
        "tpr_mean": float(tpr.mean()),
        "fdr_mean": float(fdr.mean()),
        "tpr_std": float(tpr.std()),
        "fdr_std": float(fdr.std()),
        "f1": float(f1.mean() * 100.0),
    }


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Accuracy plus ROC-AUC and PR-AUC. ``y_true`` may be labels or one-hot.

    A one-vs-rest AUC is undefined for a class with no positive examples, so if any class is
    missing from ``y_true`` -- including when scoring a single instance -- both AUCs come
    back as ``nan`` with a warning. Accuracy is still computed.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if y_true.ndim == 2:
        y_true = y_true.argmax(axis=1)

    acc = accuracy_score(y_true, y_prob.argmax(axis=1))
    n_classes = y_prob.shape[1]
    present = np.unique(y_true)

    if len(present) < n_classes:
        missing = sorted(set(range(n_classes)) - set(present.tolist()))
        warnings.warn(
            f"Classes {missing} have no examples in y_true, so their one-vs-rest scores are "
            "undefined; roc_auc and pr_auc are nan. Accuracy is unaffected.",
            RuntimeWarning,
            stacklevel=2,
        )
        return {"accuracy": float(acc), "roc_auc": float("nan"), "pr_auc": float("nan")}

    if n_classes == 2:
        positive = y_prob[:, 1]
        roc_auc = roc_auc_score(y_true, positive)
        pr_auc = average_precision_score(y_true, positive)
    else:
        labels = np.arange(n_classes)
        roc_auc = roc_auc_score(y_true, y_prob, multi_class="ovr", labels=labels)
        pr_auc = average_precision_score(label_binarize(y_true, classes=labels), y_prob)

    return {"accuracy": float(acc), "roc_auc": float(roc_auc), "pr_auc": float(pr_auc)}


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Root mean squared error, mean absolute error and R^2."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }
