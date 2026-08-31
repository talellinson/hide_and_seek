"""The two networks that make up the hide-and-seek model.

``HideNet`` proposes a soft per-feature mask; ``SeekNet`` predicts the target from a
mixture of the true features (where the mask is on) and perturbed features (where it is
off). ``HideAndSeekNet`` wires the two together.
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["HideNet", "SeekNet", "HideAndSeekNet"]


def _mlp(in_dim: int, hidden_dim: int, num_hidden_layers: int, out_dim: int) -> nn.Sequential:
    """A plain ReLU MLP with ``num_hidden_layers`` hidden layers of width ``hidden_dim``."""
    if num_hidden_layers < 1:
        raise ValueError(f"num_hidden_layers must be >= 1, got {num_hidden_layers}")

    layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
    for _ in range(num_hidden_layers - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


class HideNet(nn.Module):
    """The hider: maps ``x`` to a soft mask in (0, 1), one value per feature.

    A mask value near 1 keeps the true feature; near 0 replaces it with a perturbed draw.
    ``temperature`` below 1 sharpens the sigmoid toward hard 0/1 decisions.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_hidden_layers: int = 2,
        temperature: float = 1.0,
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.input_dim = input_dim
        self.temperature = float(temperature)
        self.net = _mlp(input_dim, hidden_dim, num_hidden_layers, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x) / self.temperature)


class SeekNet(nn.Module):
    """The seeker: predicts the target from the masked/perturbed feature mixture.

    Returns raw outputs -- logits for classification, values for regression. The loss
    functions expect logits, so no softmax is applied here.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_hidden_layers: int = 2,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.net = _mlp(input_dim, hidden_dim, num_hidden_layers, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HideAndSeekNet(nn.Module):
    """The composite model: hide a subset of features, then seek the target from the rest."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hide_hidden_dim: int = 32,
        seek_hidden_dim: int = 32,
        hide_num_hidden_layers: int = 2,
        seek_num_hidden_layers: int = 2,
        mask_temperature: float = 1.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hide = HideNet(
            input_dim=input_dim,
            hidden_dim=hide_hidden_dim,
            num_hidden_layers=hide_num_hidden_layers,
            temperature=mask_temperature,
        )
        self.seek = SeekNet(
            input_dim=input_dim,
            hidden_dim=seek_hidden_dim,
            output_dim=output_dim,
            num_hidden_layers=seek_num_hidden_layers,
        )

    @staticmethod
    def mix(x: torch.Tensor, x_perturbed: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Keep the true value where the mask is on, the perturbed value where it is off."""
        return mask * x + (1.0 - mask) * x_perturbed

    def forward(self, x: torch.Tensor, x_perturbed: torch.Tensor):
        """Returns ``(output, mask)``."""
        mask = self.hide(x)
        output = self.seek(self.mix(x, x_perturbed, mask))
        return output, mask
