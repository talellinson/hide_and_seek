"""Loss terms: a task loss plus a penalty on how much of the input the mask keeps."""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["lambda_schedule", "task_loss", "mask_penalty", "total_loss"]


def lambda_schedule(
    epoch: int,
    n_epochs: int,
    lmbda: float,
    warmup_frac: float = 1.0,
    exponent: float = 2.0,
) -> float:
    """Sparsity weight for this epoch, ramped from 0 up to ``lmbda``.

    The mask is left unpenalised early on so the seeker can first learn something worth
    masking, then the penalty is phased in over the first ``warmup_frac`` of training and
    held at full strength afterwards. With the defaults (``warmup_frac=1.0``,
    ``exponent=2.0``) the ramp is quadratic and reaches exactly ``lmbda`` on the final epoch.
    """
    if not 0.0 < warmup_frac <= 1.0:
        raise ValueError(f"warmup_frac must be in (0, 1], got {warmup_frac}")
    if n_epochs < 1:
        raise ValueError(f"n_epochs must be >= 1, got {n_epochs}")

    warmup_epochs = max(1, int(round(warmup_frac * n_epochs)))
    progress = min(1.0, (epoch + 1) / warmup_epochs)
    return float(lmbda) * progress**exponent


def task_loss(output: torch.Tensor, target: torch.Tensor, task: str) -> torch.Tensor:
    """Mean squared error for regression, cross-entropy (from logits) for classification."""
    if task == "regression":
        return F.mse_loss(output, target)
    if task == "classification":
        return F.cross_entropy(output, target)
    raise ValueError(f"Unsupported task {task!r}. Use 'classification' or 'regression'.")


def mask_penalty(mask: torch.Tensor) -> torch.Tensor:
    """Mean fraction of features the mask keeps -- the quantity we push down."""
    return mask.mean()


def total_loss(
    output: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    task: str,
    lmbda_eff: float,
):
    """Returns ``(loss, task_loss, mask_mean)``, the latter two detached for logging."""
    task_term = task_loss(output, target, task)
    mask_term = mask_penalty(mask)
    loss = task_term + lmbda_eff * mask_term
    return loss, task_term.detach(), mask_term.detach()
