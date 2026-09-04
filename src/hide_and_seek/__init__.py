"""Feature selection with a hide-and-seek mask network, per instance or per dataset.

The method was first described in "Hide&Seek: Learning to Explain in an End-to-End
Differentiable Network".
"""

from hide_and_seek.losses import lambda_schedule, mask_penalty, task_loss, total_loss
from hide_and_seek.metrics import (
    classification_metrics,
    mask_metrics,
    regression_metrics,
)
from hide_and_seek.model import HideAndSeek, MaskCollapseWarning
from hide_and_seek.nets import GlobalHideNet, HideAndSeekNet, HideNet, SeekNet
from hide_and_seek.perturbations import (
    PERTURBATION_METHODS,
    ConditionalRFPerturber,
    MarginalPerturber,
    Perturber,
    make_perturber,
)

__version__ = "0.1.0"

__all__ = [
    "HideAndSeek",
    "MaskCollapseWarning",
    "HideAndSeekNet",
    "HideNet",
    "GlobalHideNet",
    "SeekNet",
    "Perturber",
    "MarginalPerturber",
    "ConditionalRFPerturber",
    "make_perturber",
    "PERTURBATION_METHODS",
    "lambda_schedule",
    "task_loss",
    "mask_penalty",
    "total_loss",
    "mask_metrics",
    "classification_metrics",
    "regression_metrics",
]
