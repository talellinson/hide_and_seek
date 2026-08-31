import numpy as np
import pytest

from hide_and_seek.metrics import (
    classification_metrics,
    mask_metrics,
    regression_metrics,
)


def test_perfect_mask_scores_perfectly():
    g = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=float)
    scores = mask_metrics(g.copy(), g)
    assert scores["tpr_mean"] == pytest.approx(100.0)
    assert scores["fdr_mean"] == pytest.approx(0.0)
    assert scores["f1"] == pytest.approx(100.0)


def test_mask_metrics_match_hand_computation():
    # Row 0: 1 of 2 relevant found, 1 of 2 selected is wrong -> TPR 50, FDR 50, F1 0.5
    # Row 1: both relevant found, nothing spurious          -> TPR 100, FDR 0,  F1 1.0
    binary = np.array([[1, 0, 1, 0], [0, 0, 1, 1]], dtype=float)
    g = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=float)

    scores = mask_metrics(binary, g)
    assert scores["tpr_mean"] == pytest.approx(75.0, abs=1e-4)
    assert scores["fdr_mean"] == pytest.approx(25.0, abs=1e-4)
    assert scores["f1"] == pytest.approx(75.0, abs=1e-4)
    assert scores["tpr_std"] == pytest.approx(25.0, abs=1e-4)


def test_empty_mask_gives_zero_rates_without_dividing_by_zero():
    g = np.ones((3, 4))
    scores = mask_metrics(np.zeros((3, 4)), g)
    assert scores["tpr_mean"] == pytest.approx(0.0)
    assert scores["fdr_mean"] == pytest.approx(0.0)


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError, match="does not match"):
        mask_metrics(np.zeros((2, 3)), np.zeros((2, 4)))


def test_binary_classification_metrics():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.2, 0.8]])
    scores = classification_metrics(y_true, y_prob)
    assert scores["accuracy"] == pytest.approx(1.0)
    assert scores["roc_auc"] == pytest.approx(1.0)


def test_classification_accepts_one_hot_targets():
    y_prob = np.array([[0.9, 0.1], [0.2, 0.8]])
    labels = classification_metrics(np.array([0, 1]), y_prob)
    one_hot = classification_metrics(np.array([[1, 0], [0, 1]]), y_prob)
    assert labels == one_hot


def test_missing_class_warns_and_gives_nan_aucs():
    """A one-vs-rest AUC is undefined without positives; say so rather than return a silent nan."""
    y_true = np.array([0, 0, 1, 1])  # class 2 never appears
    y_prob = np.array(
        [[0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.1, 0.8, 0.1]]
    )

    with pytest.warns(RuntimeWarning, match=r"Classes \[2\] have no examples"):
        scores = classification_metrics(y_true, y_prob)

    assert np.isnan(scores["roc_auc"]) and np.isnan(scores["pr_auc"])
    assert scores["accuracy"] == pytest.approx(1.0)


def test_single_sample_scores_accuracy_without_aucs():
    """Scoring one instance is legitimate; it just cannot support an AUC."""
    with pytest.warns(RuntimeWarning):
        scores = classification_metrics(np.array([0]), np.array([[0.9, 0.1]]))

    assert scores["accuracy"] == pytest.approx(1.0)
    assert np.isnan(scores["roc_auc"]) and np.isnan(scores["pr_auc"])


def test_all_classes_present_scores_normally():
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_prob = np.eye(3)[y_true] * 0.7 + 0.1  # rows sum to 1, as sklearn requires
    scores = classification_metrics(y_true, y_prob)
    assert scores["roc_auc"] == pytest.approx(1.0)
    assert not np.isnan(scores["pr_auc"])


def test_regression_metrics():
    y_true = np.array([1.0, 2.0, 3.0])
    assert regression_metrics(y_true, y_true)["rmse"] == pytest.approx(0.0)
    assert regression_metrics(y_true, y_true)["r2"] == pytest.approx(1.0)

    scores = regression_metrics(y_true, np.array([2.0, 3.0, 4.0]))
    assert scores["rmse"] == pytest.approx(1.0)
    assert scores["mae"] == pytest.approx(1.0)
