import numpy as np
import pytest
import torch

from hide_and_seek.losses import lambda_schedule, mask_penalty, task_loss, total_loss


def test_reaches_full_lambda_on_the_final_epoch():
    """The frozen code annealed with (epoch/n_epochs)**2 and never actually reached lmbda."""
    n_epochs = 500
    assert lambda_schedule(n_epochs - 1, n_epochs, 0.3) == pytest.approx(0.3)


def test_ramp_starts_near_zero_and_increases():
    values = [lambda_schedule(e, 100, 0.3) for e in range(100)]
    assert values[0] < 0.001
    assert all(b >= a for a, b in zip(values, values[1:]))


def test_warmup_fraction_reaches_full_strength_early_then_holds():
    n_epochs = 100
    assert lambda_schedule(49, n_epochs, 0.3, warmup_frac=0.5) == pytest.approx(0.3)
    assert lambda_schedule(99, n_epochs, 0.3, warmup_frac=0.5) == pytest.approx(0.3)


def test_exponent_shapes_the_ramp():
    linear = lambda_schedule(49, 100, 1.0, exponent=1.0)
    quadratic = lambda_schedule(49, 100, 1.0, exponent=2.0)
    assert linear == pytest.approx(0.5)
    assert quadratic == pytest.approx(0.25)


def test_zero_lambda_stays_zero():
    assert lambda_schedule(10, 100, 0.0) == 0.0


@pytest.mark.parametrize("warmup", [0.0, -0.5, 1.5])
def test_invalid_warmup_rejected(warmup):
    with pytest.raises(ValueError, match="warmup_frac"):
        lambda_schedule(0, 100, 0.3, warmup_frac=warmup)


def test_mask_penalty_is_the_mean_kept_fraction():
    mask = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    assert mask_penalty(mask).item() == pytest.approx(0.75)


def test_task_loss_dispatch():
    logits = torch.tensor([[10.0, -10.0], [-10.0, 10.0]])
    labels = torch.tensor([0, 1])
    assert task_loss(logits, labels, "classification").item() < 1e-4

    pred = torch.tensor([[1.0], [2.0]])
    target = torch.tensor([[1.0], [2.0]])
    assert task_loss(pred, target, "regression").item() == pytest.approx(0.0)

    with pytest.raises(ValueError, match="Unsupported task"):
        task_loss(pred, target, "multilabel")


def test_total_loss_adds_the_weighted_penalty():
    logits = torch.tensor([[10.0, -10.0]])
    labels = torch.tensor([0])
    mask = torch.full((1, 4), 0.5)

    loss, task_term, mask_term = total_loss(logits, labels, mask, "classification", 2.0)

    assert mask_term.item() == pytest.approx(0.5)
    assert loss.item() == pytest.approx(task_term.item() + 2.0 * 0.5)
    assert not task_term.requires_grad and not mask_term.requires_grad
