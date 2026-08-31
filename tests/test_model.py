import warnings

import numpy as np
import pytest
import torch

from hide_and_seek import HideAndSeek, MaskCollapseWarning

RELEVANT = [0, 1]
N_FEATURES = 6


def make_classification(n=600, seed=0):
    """y depends only on features 0 and 1; the rest are pure noise."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, N_FEATURES))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y


def make_regression(n=600, seed=0):
    """Target on a large offset scale, so y-standardisation has to be undone correctly."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, N_FEATURES))
    y = 500.0 + 100.0 * (3.0 * X[:, 0] - 2.0 * X[:, 1]) + rng.normal(size=n)
    return X, y


def fit_classifier(device, **overrides):
    X, y = make_classification()
    params = dict(
        task="classification", n_epochs=250, lmbda=0.5, seed=0, device=device, verbose=False
    )
    params.update(overrides)
    return HideAndSeek(**params).fit(X, y), X, y


# ------------------------------------------------------------------ fitting


def test_recovers_the_relevant_features(device):
    model, _, _ = fit_classifier(device)
    importances = model.feature_importances_
    assert importances[RELEVANT].min() > importances[2:].max()


def test_fit_sets_the_documented_attributes(device):
    model, X, _ = fit_classifier(device)

    assert model.fitted_ is True
    assert model.n_features_in_ == N_FEATURES
    assert model.num_classes_ == 2
    assert np.array_equal(model.classes_, [0, 1])
    assert model.mask_train_.shape == X.shape
    assert model.binary_mask_train_.shape == X.shape
    assert set(np.unique(model.binary_mask_train_)) <= {0.0, 1.0}
    assert len(model.history_["loss"]) == 250
    assert model.perturber_.is_fitted
    assert model.x_train_.shape == X.shape


def test_model_lives_on_the_requested_device(device):
    model, _, _ = fit_classifier(device, n_epochs=5)
    assert model.x_train_.device.type == torch.device(device).type
    assert next(model.net_.parameters()).device.type == torch.device(device).type


def test_standardisation_parameters_are_kept_on_the_model(device):
    model, X, _ = fit_classifier(device, n_epochs=5)
    assert model.x_mean_ == pytest.approx(X.mean(axis=0))
    assert model.x_scale_ == pytest.approx(X.std(axis=0))
    # and the perturber's bank is in that same scaled space
    scaled = model.x_train_.cpu().numpy()
    assert scaled.mean(axis=0) == pytest.approx(np.zeros(N_FEATURES), abs=1e-5)


def test_scaling_can_be_turned_off(device):
    model, _, _ = fit_classifier(device, scale_x=False, n_epochs=20)
    assert model.x_mean_ is None and model.x_scale_ is None


def test_history_records_the_lambda_ramp(device):
    model, _, _ = fit_classifier(device, n_epochs=100, lmbda=0.5)
    ramp = model.history_["lmbda_eff"]
    assert ramp[0] < 0.001
    assert ramp[-1] == pytest.approx(0.5)


def test_seed_makes_training_reproducible(device):
    a, _, _ = fit_classifier(device, n_epochs=30)
    b, _, _ = fit_classifier(device, n_epochs=30)
    assert np.allclose(a.mask_train_, b.mask_train_)


def test_one_hot_targets_match_label_targets(device):
    X, y = make_classification()
    one_hot = np.eye(2)[y]
    labels = HideAndSeek(n_epochs=30, seed=0, device=device, verbose=False).fit(X, y)
    onehot = HideAndSeek(n_epochs=30, seed=0, device=device, verbose=False).fit(X, one_hot)
    assert np.allclose(labels.mask_train_, onehot.mask_train_)


def test_non_contiguous_class_labels_are_mapped_and_restored(device):
    X, y = make_classification()
    model = HideAndSeek(n_epochs=30, seed=0, device=device, verbose=False).fit(X, y * 4 + 3)
    assert np.array_equal(model.classes_, [3, 7])
    assert set(np.unique(model.predict(X))) <= {3, 7}


def test_evaluate_handles_non_contiguous_class_labels(device):
    """Scoring must translate user labels onto the probability columns before comparing."""
    X, y = make_classification()
    contiguous = HideAndSeek(n_epochs=30, seed=0, device=device, verbose=False).fit(X, y)
    relabelled = HideAndSeek(n_epochs=30, seed=0, device=device, verbose=False).fit(X, y * 4 + 3)

    scores = relabelled.evaluate(X, y * 4 + 3)
    assert scores["accuracy"] == pytest.approx(contiguous.evaluate(X, y)["accuracy"])
    assert not np.isnan(scores["roc_auc"])


def test_evaluate_rejects_unseen_labels(device):
    model, X, y = fit_classifier(device, n_epochs=5)
    with pytest.raises(ValueError, match="labels not seen during fit"):
        model.evaluate(X, np.full(len(X), 9))


# ------------------------------------------------------------------ inference


def test_explain_is_deterministic(device):
    model, X, _ = fit_classifier(device, n_epochs=30)
    assert np.array_equal(model.explain(X[:50]), model.explain(X[:50]))


def test_explain_is_row_wise_independent(device):
    """A single-instance explanation must match that row's mask inside a batch."""
    model, X, _ = fit_classifier(device, n_epochs=30)
    batch = model.explain(X[:20])
    alone = model.explain(X[3:4])
    assert np.allclose(alone[0], batch[3], atol=1e-5)


def test_explain_sets_mask_attributes(device):
    model, X, _ = fit_classifier(device, n_epochs=30)
    mask = model.explain(X[:40])

    assert mask.shape == (40, N_FEATURES)
    assert ((mask > 0) & (mask < 1)).all()
    assert np.array_equal(model.mask_, mask)
    assert np.array_equal(model.binary_mask_, (mask > 0.5).astype(float))
    assert model.pct_selected_ == pytest.approx(model.binary_mask_.mean())


def test_explain_binary_flag(device):
    model, X, _ = fit_classifier(device, n_epochs=30)
    binary = model.explain(X[:10], binary=True)
    assert set(np.unique(binary)) <= {0.0, 1.0}


def test_predict_proba_and_predict(device):
    model, X, y = fit_classifier(device)
    probs = model.predict_proba(X[:100])

    assert probs.shape == (100, 2)
    assert probs.sum(axis=1) == pytest.approx(np.ones(100), abs=1e-5)
    assert (model.predict(X[:100]) == probs.argmax(axis=1)).all()
    assert (model.predict(X) == y).mean() > 0.75


def test_prediction_is_reproducible_across_calls(device):
    """The seeker sees a random null, so the draw is fixed per call rather than left free."""
    model, X, _ = fit_classifier(device, n_epochs=30)
    assert np.array_equal(model.predict_proba(X[:50]), model.predict_proba(X[:50]))
    assert np.array_equal(model.predict(X[:50]), model.predict(X[:50]))


def test_single_instance_round_trip(device):
    """Explaining and predicting one row must work -- the perturber draws from train."""
    model, X, _ = fit_classifier(device, n_epochs=30)
    assert model.explain(X[:1]).shape == (1, N_FEATURES)
    assert model.predict_proba(X[:1]).shape == (1, 2)
    assert model.predict(X[:1]).shape == (1,)


def test_regression_predicts_in_original_units(device):
    X, y = make_regression()
    model = HideAndSeek(
        task="regression", n_epochs=400, lmbda=0.1, seed=0, device=device, verbose=False
    ).fit(X, y)

    assert model.y_mean_ == pytest.approx(y.mean())
    assert model.y_scale_ == pytest.approx(y.std())

    y_pred = model.predict(X)
    assert y_pred.shape == (len(X),)
    # Predictions must come back on the ~500 scale, not the standardised one.
    assert y_pred.mean() == pytest.approx(y.mean(), rel=0.05)
    assert model.evaluate(X, y)["r2"] > 0.8


def test_regression_scaling_can_be_turned_off(device):
    X, y = make_regression()
    model = HideAndSeek(
        task="regression", n_epochs=10, scale_y=False, seed=0, device=device, verbose=False
    ).fit(X, y)
    assert model.y_mean_ is None and model.y_scale_ is None


def test_evaluate_reports_prediction_and_mask_scores(device):
    model, X, y = fit_classifier(device)
    g = np.zeros((len(X), N_FEATURES))
    g[:, RELEVANT] = 1.0

    scores = model.evaluate(X, y, g=g)
    assert {"accuracy", "roc_auc", "pr_auc", "pct_selected"} <= set(scores)
    assert {"tpr_mean", "fdr_mean", "f1"} <= set(scores)
    assert scores["tpr_mean"] > 80.0

    assert "tpr_mean" not in model.evaluate(X, y)


def test_evaluate_on_one_class_warns_and_returns_nan_aucs(device):
    """A slice with only one class present cannot support an AUC; say so, do not crash."""
    model, X, y = fit_classifier(device, n_epochs=30)
    only_zeros = X[y == 0][:20]

    with pytest.warns(RuntimeWarning, match="no examples in y_true"):
        scores = model.evaluate(only_zeros, np.zeros(20, dtype=int))

    assert np.isnan(scores["roc_auc"]) and np.isnan(scores["pr_auc"])
    assert 0.0 <= scores["accuracy"] <= 1.0  # still computable, unlike the AUCs
    assert not np.isnan(scores["pct_selected"])


def test_conditional_rf_end_to_end(device):
    X, y = make_classification()
    model = HideAndSeek(
        n_epochs=30,
        perturbation="conditional_rf",
        perturbation_kwargs={"n_estimators": 20, "min_samples_leaf": 20},
        seed=0,
        device=device,
        verbose=False,
    ).fit(X, y)
    assert model.explain(X[:5]).shape == (5, N_FEATURES)
    assert model.predict_proba(X[:1]).shape == (1, 2)


# ------------------------------------------------------------------ persistence


def test_save_load_round_trip(tmp_path, device):
    model, X, _ = fit_classifier(device, n_epochs=30)
    path = tmp_path / "model.pt"
    model.save(path)

    loaded = HideAndSeek.load(path, device=device)

    assert np.allclose(loaded.explain(X[:20]), model.explain(X[:20]))
    assert np.allclose(loaded.predict_proba(X[:20]), model.predict_proba(X[:20]))
    assert loaded.x_mean_ == pytest.approx(model.x_mean_)
    assert np.array_equal(loaded.classes_, model.classes_)
    assert loaded.n_features_in_ == model.n_features_in_
    assert np.allclose(loaded.mask_train_, model.mask_train_)
    assert loaded.perturber_.is_fitted


# ------------------------------------------------------------------ errors


def test_methods_require_fitting_first():
    model = HideAndSeek(verbose=False)
    for call in (model.explain, model.predict, model.predict_proba):
        with pytest.raises(RuntimeError, match="not fitted"):
            call(np.zeros((2, N_FEATURES)))


def test_predict_proba_rejected_for_regression(device):
    X, y = make_regression()
    model = HideAndSeek(
        task="regression", n_epochs=5, seed=0, device=device, verbose=False
    ).fit(X, y)
    with pytest.raises(AttributeError, match="classification"):
        model.predict_proba(X)


def test_feature_count_mismatch_is_rejected(device):
    model, X, _ = fit_classifier(device, n_epochs=5)
    with pytest.raises(ValueError, match="features"):
        model.explain(X[:, :3])


def test_invalid_constructor_arguments():
    with pytest.raises(ValueError, match="task"):
        HideAndSeek(task="multilabel")
    with pytest.raises(ValueError, match="n_epochs"):
        HideAndSeek(n_epochs=0)
    with pytest.raises(ValueError, match="lmbda"):
        HideAndSeek(lmbda=-1)


def test_non_finite_input_is_rejected(device):
    model = HideAndSeek(device=device, verbose=False)
    X = np.zeros((10, N_FEATURES))
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        model.fit(X, np.zeros(10, dtype=int))


def test_summary_and_repr(device):
    model, _, _ = fit_classifier(device, n_epochs=5)
    assert "not fitted" in HideAndSeek().summary()
    text = model.summary()
    assert "perturbation" in text and "scale_x" in text
    assert "fitted" in repr(model)


# ------------------------------------------------------------- collapse check


def test_collapse_check_is_off_by_default(device):
    """It roughly doubles training time, so it must be opt-in."""
    model, X, y = fit_classifier(device, n_epochs=30)
    assert model.baseline_net_ is None
    assert model.mask_collapsed_ is None
    assert "baseline_gap" not in model.evaluate(X, y)


def test_fit_does_not_warn_the_verdict_needs_held_out_data(device):
    """fit only has training data; the calibrated margin is on held-out data."""
    X, y = make_classification()
    with warnings.catch_warnings():
        warnings.simplefilter("error", MaskCollapseWarning)
        model = HideAndSeek(
            lmbda=20.0, n_epochs=200, seed=0, collapse_check=True,
            device=device, verbose=False,
        ).fit(X, y)
    assert model.baseline_net_ is not None
    assert model.mask_collapsed_ is None  # pending until evaluate


def test_collapsed_run_is_flagged_by_evaluate(device):
    """A penalty heavy enough to destroy the mask must cost predictive power, and be said so."""
    X, y = make_classification()
    model = HideAndSeek(
        lmbda=20.0, n_epochs=200, seed=0, collapse_check=True, device=device, verbose=False
    ).fit(X, y)

    with pytest.warns(MaskCollapseWarning, match="unmasked model scores"):
        scores = model.evaluate(X, y)

    assert scores["collapsed"] is True
    assert scores["baseline_gap"] > model.collapse_gap_threshold
    assert model.binary_mask_train_.mean() == 0.0


def test_healthy_run_is_not_flagged(device):
    """Masking usually beats the unmasked reference, so a healthy gap is at or below zero."""
    X, y = make_classification()
    model = HideAndSeek(
        lmbda=0.3, n_epochs=500, seed=0, collapse_check=True, device=device, verbose=False
    ).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MaskCollapseWarning)
        scores = model.evaluate(X, y)

    assert scores["collapsed"] is False
    assert scores["baseline_gap"] < model.collapse_gap_threshold
    importances = model.feature_importances_
    assert importances[RELEVANT].min() > importances[2:].max()


def test_a_correctly_shrinking_mask_is_not_flagged(device):
    """The honest answer here is 2 of 6 features, so the mask shrinks from its 0.5 start.

    Rules based on mask size or mask growth flagged exactly this pattern; a gap relative to
    what the data supports does not, because the selection still predicts well.
    """
    X, y = make_classification()
    model = HideAndSeek(
        lmbda=0.3, n_epochs=500, seed=5, collapse_check=True, device=device, verbose=False
    ).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MaskCollapseWarning)
        model.evaluate(X, y)

    assert model.mask_shrinkage_ < 0.75   # the mask really did shrink a long way
    assert model.mask_collapsed_ is False  # and that is not a collapse


def test_warning_names_the_configuration(device):
    """The message must identify the run, so collapses can be traced across a sweep."""
    X, y = make_classification()
    model = HideAndSeek(
        lmbda=20.0, n_epochs=200, seed=7, collapse_check=True, device=device, verbose=False
    ).fit(X, y)
    with pytest.warns(MaskCollapseWarning) as caught:
        model.evaluate(X, y)
    message = str(caught[0].message)
    assert "seed=7" in message and "lmbda=20.0" in message


def test_collapse_check_works_for_regression(device):
    X, y = make_regression()
    model = HideAndSeek(
        task="regression", n_epochs=400, lmbda=0.1, seed=0, collapse_check=True,
        device=device, verbose=False,
    ).fit(X, y)
    scores = model.evaluate(X, y)
    assert "baseline_gap" in scores and scores["collapsed"] is False


def test_collapse_report_contents(device):
    X, y = make_classification()
    model = HideAndSeek(
        lmbda=0.3, n_epochs=500, seed=0, collapse_check=True, device=device, verbose=False
    ).fit(X, y)
    model.evaluate(X, y)
    report = model.collapse_report()
    assert set(report) == {
        "collapsed", "baseline_gap", "threshold", "check_enabled", "shrinkage",
        "growth_ratio", "expansion", "mask_mean_initial", "mask_mean_peak",
        "mask_mean_final", "peak_epoch", "free_epochs", "seed", "lmbda", "n_epochs",
    }
    assert report["check_enabled"] is True
    assert report["baseline_gap"] == pytest.approx(model.baseline_gap_)


def test_baseline_survives_save_load(tmp_path, device):
    X, y = make_classification()
    model = HideAndSeek(
        lmbda=0.3, n_epochs=200, seed=0, collapse_check=True, device=device, verbose=False
    ).fit(X, y)
    expected = model.evaluate(X, y)["baseline_gap"]

    path = tmp_path / "m.pt"
    model.save(path)
    loaded = HideAndSeek.load(path, device=device)

    assert loaded.baseline_net_ is not None
    assert loaded.evaluate(X, y)["baseline_gap"] == pytest.approx(expected, abs=1e-6)
