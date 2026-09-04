"""Global feature selection: one mask vector for the whole dataset, not one per row.

The mask is ``sigmoid(theta / T)`` for a single learnable ``theta``, so these tests pin what
that changes -- identical rows, one parameter per feature, and a mask that actually reaches
0/1 within the default epoch budget -- while everything downstream keeps its instance-wise
shapes and semantics.
"""

import numpy as np
import pytest
import torch

from hide_and_seek import GlobalHideNet, HideAndSeek, HideNet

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


def fit_global(device, **overrides):
    X, y = make_classification()
    params = dict(
        task="classification", feature_selection="global", n_epochs=250, lmbda=0.5,
        seed=0, device=device, verbose=False,
    )
    params.update(overrides)
    return HideAndSeek(**params).fit(X, y), X, y


# ------------------------------------------------------------------- the mask


def test_every_instance_gets_the_same_mask(device):
    model, X, _ = fit_global(device)
    mask = model.explain(X)

    assert mask.shape == X.shape
    assert np.array_equal(mask, np.broadcast_to(mask[0], mask.shape))
    assert np.array_equal(mask[0], model.global_mask_)


def test_the_hider_is_one_logit_per_feature(device):
    model, _, _ = fit_global(device)

    assert isinstance(model.net_.hide, GlobalHideNet)
    assert model.net_.hide.logits.shape == (N_FEATURES,)
    assert sum(p.numel() for p in model.net_.hide.parameters()) == N_FEATURES


def test_rows_of_the_mask_do_not_share_memory(device):
    """The hider expands one row n times; mask_train_ must be a real copy, not that view."""
    model, _, _ = fit_global(device)
    before = model.mask_train_[1].copy()
    model.mask_train_[0] = 0.0

    assert np.array_equal(model.mask_train_[1], before)


def test_the_mask_saturates_within_the_default_epoch_budget(device):
    """Adam moves one parameter by ~lr per step, so the global default temperature has to
    buy the effective logit enough travel to leave the middle of the sigmoid."""
    model, _, _ = fit_global(device, n_epochs=500, lmbda=0.3)
    mask = model.global_mask_

    assert mask[RELEVANT].min() > 0.9
    assert mask[2:].max() < 0.1


def test_the_mask_stays_near_a_half_at_temperature_one(device):
    """The counterpart: without the sharper temperature the mask cannot separate."""
    model, _, _ = fit_global(device, n_epochs=500, lmbda=0.3, mask_temperature=1.0)
    mask = model.global_mask_

    assert mask.min() > 0.2 and mask.max() < 0.8
    # The ordering survives even though the values do not saturate.
    assert mask[RELEVANT].min() > mask[2:].max()


def test_the_penalty_sees_the_mean_of_the_mask_vector(device):
    """Logits start at zero, so the first epoch's penalty is sigmoid(0) exactly."""
    model, _, _ = fit_global(device, n_epochs=10)

    assert model.history_["mask_mean"][0] == pytest.approx(0.5, abs=1e-6)


# -------------------------------------------------------------------- fitting


def test_recovers_the_globally_relevant_features(device):
    model, X, _ = fit_global(device)
    importances = model.feature_importances_

    assert importances[RELEVANT].min() > importances[2:].max()
    assert np.array_equal(model.explain(X, binary=True)[0], [1, 1, 0, 0, 0, 0])


def test_feature_importances_are_the_mask_itself(device):
    model, _, _ = fit_global(device)

    assert np.allclose(model.feature_importances_, model.global_mask_)


def test_a_heavier_penalty_keeps_fewer_features(device):
    light, _, _ = fit_global(device, lmbda=0.05)
    heavy, _, _ = fit_global(device, lmbda=8.0)

    assert heavy.global_mask_.sum() < light.global_mask_.sum()


def test_it_works_for_regression(device):
    X, y = make_regression()
    model = HideAndSeek(
        task="regression", feature_selection="global", n_epochs=250, lmbda=0.1,
        seed=0, device=device, verbose=False,
    ).fit(X, y)

    assert model.evaluate(X, y)["r2"] > 0.8
    assert model.global_mask_[RELEVANT].min() > model.global_mask_[2:].max()


def test_evaluate_scores_the_shared_mask_against_per_row_truth(device):
    model, X, y = fit_global(device)
    g = np.zeros_like(X)
    g[:, RELEVANT] = 1.0
    scores = model.evaluate(X, y, g=g)

    assert scores["tpr_mean"] == pytest.approx(100.0)
    assert scores["fdr_mean"] == pytest.approx(0.0)
    assert scores["pct_selected"] == pytest.approx(len(RELEVANT) / N_FEATURES)


# ------------------------------------------------------------------- plumbing


def test_instancewise_is_still_the_default(device):
    assert HideAndSeek().feature_selection == "instancewise"
    model, _, _ = fit_global(device, feature_selection="instancewise", n_epochs=5)
    assert isinstance(model.net_.hide, HideNet)


def test_the_temperature_default_follows_the_mode():
    assert HideAndSeek().mask_temperature_ == 1.0
    assert HideAndSeek(feature_selection="global").mask_temperature_ == 0.1
    # An explicit temperature wins in either mode.
    assert HideAndSeek(feature_selection="global", mask_temperature=0.4).mask_temperature_ == 0.4


def test_global_mask_is_refused_for_instancewise_selection(device):
    model, _, _ = fit_global(device, feature_selection="instancewise", n_epochs=5)
    with pytest.raises(AttributeError, match="global"):
        model.global_mask_


def test_feature_selection_must_be_one_of_the_known_modes():
    with pytest.raises(ValueError, match="feature_selection"):
        HideAndSeek(feature_selection="per_instance")


def test_save_and_load_round_trip_keeps_the_mask(tmp_path, device):
    model, X, _ = fit_global(device, n_epochs=20)
    path = tmp_path / "global.pt"
    model.save(path)
    loaded = HideAndSeek.load(path, device=device)

    assert loaded.feature_selection == "global"
    assert loaded.mask_temperature_ == 0.1
    assert np.allclose(loaded.global_mask_, model.global_mask_)
    assert np.allclose(loaded.explain(X), model.explain(X))


def test_summary_and_repr_name_the_mode(device):
    model, _, _ = fit_global(device, n_epochs=5)
    text = model.summary()

    assert "feature_selection='global'" in repr(model)
    assert "hide global (6 logits)" in text and "T=0.1" in text


def test_the_net_rejects_an_unknown_mode():
    from hide_and_seek import HideAndSeekNet

    with pytest.raises(ValueError, match="feature_selection"):
        HideAndSeekNet(input_dim=4, output_dim=2, feature_selection="worldwide")


def test_the_hider_ignores_its_input(device):
    """The mask is a function of theta alone, so any batch of any content gives the mask."""
    hider = GlobalHideNet(input_dim=3, temperature=0.5).to(device)
    x = torch.randn(7, 3, device=device)

    out = hider(x)
    assert out.shape == (7, 3)
    assert torch.equal(out[0], hider.mask())
    assert torch.equal(hider(torch.zeros_like(x))[0], out[0])
