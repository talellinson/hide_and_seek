"""The networks that make up the hide-and-seek model.

A hider proposes a soft per-feature mask; ``SeekNet`` predicts the target from a mixture of
the true features (where the mask is on) and perturbed features (where it is off).
``HideAndSeekNet`` wires the two together.

There are two hiders, and they differ only in where the mask comes from. ``HideNet`` reads it
off the instance, so every row gets its own mask. ``GlobalHideNet`` holds one learnable vector
and hands the same mask to every row. Both return a mask of shape ``(n, d)``, so nothing
downstream has to know which one it is holding.
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["HideNet", "GlobalHideNet", "SeekNet", "HideAndSeekNet"]

FEATURE_SELECTIONS = ("instancewise", "global")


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


class GlobalHideNet(nn.Module):
    """The global hider: one learnable logit per feature, shared by every instance.

    The mask is ``sigmoid(logits / temperature)`` and does not depend on ``x`` at all, so a
    run of this hider selects one feature subset for the whole dataset.

    ``temperature`` matters far more here than it does for ``HideNet``, because a mask value
    is now a single parameter rather than the output of an MLP. Adam moves any one parameter
    by at most about ``lr`` per step whatever its gradient, so over ``n_epochs`` steps a logit
    travels roughly ``n_epochs * lr`` -- at the defaults that measured out as a mask stuck in
    [0.30, 0.65], never separating. Dividing by a temperature below 1 rescales the gradient by
    ``1 / temperature``, and Adam is invariant to a constant gradient rescale, so the step in
    ``logits`` is unchanged while the effective logit ``logits / temperature`` moves
    ``1 / temperature`` times as far. That is what buys saturation; ``HideAndSeek``'s
    ``mask_temperature`` carries the default this resolves to and the measurements behind it.
    """

    def __init__(self, input_dim: int, temperature: float = 1.0):
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.input_dim = input_dim
        self.temperature = float(temperature)
        # Zeros put the mask at 0.5, where a freshly initialised HideNet also starts.
        self.logits = nn.Parameter(torch.zeros(input_dim))

    def mask(self) -> torch.Tensor:
        """The global mask itself, shape ``(input_dim,)``."""
        return torch.sigmoid(self.logits / self.temperature)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # expand is a stride-0 view, so the per-row shape costs nothing: the mixture and the
        # mask penalty read the same d values n times over rather than a copied (n, d) block.
        return self.mask().expand(x.shape[0], -1)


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
    """The composite model: hide a subset of features, then seek the target from the rest.

    ``feature_selection`` picks the hider: ``'instancewise'`` gives every row its own mask,
    ``'global'`` learns one mask for the whole dataset. The hider's MLP arguments are unused
    in the global case, where the hider is a single vector of logits.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hide_hidden_dim: int = 32,
        seek_hidden_dim: int = 32,
        hide_num_hidden_layers: int = 2,
        seek_num_hidden_layers: int = 2,
        mask_temperature: float = 1.0,
        feature_selection: str = "instancewise",
    ):
        super().__init__()
        if feature_selection not in FEATURE_SELECTIONS:
            raise ValueError(
                f"feature_selection must be one of {FEATURE_SELECTIONS}, "
                f"got {feature_selection!r}"
            )
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.feature_selection = feature_selection
        if feature_selection == "global":
            self.hide = GlobalHideNet(input_dim=input_dim, temperature=mask_temperature)
        else:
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
