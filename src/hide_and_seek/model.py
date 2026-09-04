"""``HideAndSeek`` -- the model you instantiate, fit, and read masks off.

Two networks are trained jointly against one objective. The hider proposes a soft mask over
the input features; the seeker sees a mixture of the true features (where the mask is on)
and null draws from a perturber (where it is off), and has to predict the target from it.
A penalty on how much the mask keeps forces the hider to give up every feature the seeker
does not genuinely need, so the mask it settles on is a feature selection.

``feature_selection`` decides whose selection it is. The default, ``'instancewise'``, reads a
mask off each instance, so which features matter may change from row to row. ``'global'``
learns a single mask vector shared by the whole dataset, which is the right question to ask
when the answer is meant to be one feature subset rather than one per row.
"""

from __future__ import annotations

import warnings
from typing import Optional, Union

import numpy as np
import torch

from hide_and_seek.losses import lambda_schedule, task_loss, total_loss
from hide_and_seek.metrics import classification_metrics, mask_metrics, regression_metrics
from hide_and_seek.nets import FEATURE_SELECTIONS, HideAndSeekNet, SeekNet
from hide_and_seek.perturbations import Perturber, make_perturber

__all__ = ["HideAndSeek", "MaskCollapseWarning"]

_TASKS = ("classification", "regression")

# Temperature the two hiders default to when none is given. The instance-wise hider is an MLP
# whose output logit is a composition of many parameters, so it moves fast enough at 1.0. A
# global mask value is a single parameter, and Adam moves one parameter by at most about ``lr``
# per step whatever its gradient, so its logit can travel only ~n_epochs * lr over a run --
# 0.5 at the defaults. Dividing by a smaller temperature leaves that step in ``logits``
# unchanged (Adam is invariant to a constant gradient rescale) while multiplying the effective
# logit's travel by 1/T, which is what lets the mask reach 0/1.
#
# Measured over Syn1-Syn3 x 3 seeds at the defaults (500 epochs, lr=1e-3, lmbda=0.3):
#
#     T      mask range        roc_auc (Syn1/Syn2/Syn3)
#     1.0    [0.30, 0.65]      0.643 / 0.798 / 0.839
#     0.2    [0.04, 0.89]      0.685 / 0.885 / 0.899
#     0.1    [0.01, 0.93]      0.688 / 0.890 / 0.903
#     0.05   [0.00, 0.94]      0.687 / 0.890 / 0.904
#
# 0.1 is where saturation and accuracy both plateau. Which features get selected was in fact
# correct at every temperature -- the ordering survives even when the mask sits near 0.5 -- but
# a mask stuck in [0.30, 0.65] means the seeker never sees a clean feature, which is what costs
# the AUC, and it makes the mask unreadable as a selection until it is thresholded. Raising
# ``lr`` for the hider alone would buy the same travel; it was not taken, because it needs a
# second knob to say what temperature already says.
_DEFAULT_MASK_TEMPERATURE = {"instancewise": 1.0, "global": 0.1}

# A collapsed run is one where the hider gave up the informative features instead of pruning
# the useless ones, leaving a selection that means nothing. It is detected by asking what the
# masking cost in predictive power: train a seeker on the raw features as a reference, and
# compare it against the masked model on held-out data.
#
#     gap = score(unmasked reference) - score(hide-and-seek)
#
# Calibrated over 240 runs (6 synthetic benchmarks x 20 seeds x 2 data generators). Exactly
# one was a severe collapse: gap +0.2087, against +0.0212 for the worst of the other 239.
#
# Rules based on the mask alone were tried and rejected, because whether a healthy mask grows
# or shrinks is a property of the dataset's target sparsity rather than of the run's health:
# a problem needing 2 features in 11 correctly shrinks and never grows, and one needing 2 in
# 100 correctly shrinks to near nothing. Both would be flagged. See
# `experiments/collapse/README.md` for the measurements.


class MaskCollapseWarning(UserWarning):
    """Masking cost predictive power, so this run's selection is probably meaningless."""


_PARAM_NAMES = (
    "task",
    "feature_selection",
    "lmbda",
    "n_epochs",
    "hide_hidden_dim",
    "seek_hidden_dim",
    "hide_num_hidden_layers",
    "seek_num_hidden_layers",
    "perturbation",
    "perturbation_kwargs",
    "lr",
    "weight_decay",
    "lmbda_warmup",
    "lmbda_exponent",
    "mask_temperature",
    "mask_threshold",
    "collapse_check",
    "collapse_gap_threshold",
    "scale_x",
    "scale_y",
    "seed",
    "device",
    "verbose",
    "log_every",
)


class HideAndSeek:
    """Feature selection by masking against a null, per instance or once for the dataset.

    Parameters
    ----------
    task : {'classification', 'regression'}
    feature_selection : {'instancewise', 'global'}
        Whether the hider reads a mask off each instance, or learns one mask vector shared by
        every instance. Global selection replaces the hider MLP with a single logit per
        feature, so ``hide_hidden_dim`` and ``hide_num_hidden_layers`` are unused, and
        ``explain`` returns the same row for every instance.
    lmbda : float
        Weight on the mask-size penalty. The main knob: higher means sparser masks. Retune
        it per dataset -- 0.3 suits the 11-feature synthetic benchmark in ``examples/``,
        while the same model needed 2.8 at 100 features.
    n_epochs : int
        Full-batch gradient steps. Training is full-batch; there is no mini-batching.
    hide_hidden_dim, seek_hidden_dim, hide_num_hidden_layers, seek_num_hidden_layers : int
        Architecture of the two MLPs.
    perturbation : str or Perturber
        ``'draw_marginal'`` (independent draws from each training marginal) or
        ``'conditional_rf'`` (draws from the training conditional given the other features).
        An already-built ``Perturber`` instance is also accepted.
    perturbation_kwargs : dict, optional
        Extra arguments for the perturber constructor.
    lr, weight_decay : float
        Adam settings.
    lmbda_warmup : float in (0, 1]
        Fraction of training over which the mask penalty ramps from 0 to ``lmbda``. At the
        default of 1.0 it reaches full strength exactly on the final epoch.
    lmbda_exponent : float
        Shape of that ramp; 2.0 is quadratic.
    mask_temperature : float, optional
        Divides the hider's logits before the sigmoid; below 1.0 sharpens toward hard 0/1.
        Defaults to 1.0 for instance-wise selection and 0.1 for global. The global default is
        lower because a global mask value is a single parameter, and Adam moves one parameter
        by at most about ``lr`` per step whatever its gradient: at 1.0 its logit travels only
        ~``n_epochs * lr`` over a default run, and the mask is measured stuck in [0.30, 0.65].
        The temperature divides into the gradient as well, and Adam is invariant to a constant
        gradient rescale, so the step in the logit is unchanged while the effective logit
        travels ten times as far -- enough to reach 0/1. Both settings pick the same features
        on Syn1-Syn3; the saturated one is worth 0.05-0.09 roc_auc, because a mask near 0.5
        never lets the seeker see a clean feature. See the note beside
        ``_DEFAULT_MASK_TEMPERATURE`` for the measurements.
    mask_threshold : float
        Cut used to binarise soft masks.
    collapse_check : bool
        Train an unmasked reference seeker alongside the model so that ``evaluate`` can report
        how much predictive power the masking cost, and warn when that cost indicates the
        hider collapsed. Off by default because it roughly doubles training time. The verdict
        needs held-out data, so it is produced by ``evaluate``, not by ``fit``.
    collapse_gap_threshold : float
        How far the unmasked reference may beat the masked model before ``evaluate`` warns.
        Catches severe collapse; it will not flag a merely degraded run.
    scale_x, scale_y : bool
        Standardise features (and, for regression, the target) using training statistics.
        The fitted statistics are kept on the model, and ``predict`` undoes the y-scaling.
    seed : int
        Seeds weight initialisation and the perturber's private RNG.
    device : str or torch.device, optional
        Defaults to CUDA when available.
    verbose : bool
    log_every : int, optional
        Epochs between progress lines. Defaults to five lines over the run.

    Attributes set by ``fit``
    -------------------------
    net_ : HideAndSeekNet
        The trained module; ``net_.hide`` and ``net_.seek`` are the two halves.
    x_mean_, x_scale_ : ndarray or None
        Feature standardisation actually applied.
    y_mean_, y_scale_ : float or None
        Target standardisation, regression only.
    mask_train_, binary_mask_train_ : ndarray of shape (n_train, n_features)
        Every row is the same under global selection.
    feature_importances_ : ndarray
        Column means of ``mask_train_`` -- how often each feature is kept overall. Under global
        selection this is the mask itself, since the rows it averages are identical.
    global_mask_ : ndarray of shape (n_features,)
        The one soft mask shared by every instance. Global selection only.
    history_ : dict of lists
        Per-epoch ``loss``, ``task_loss``, ``mask_mean`` and ``lmbda_eff``.
    n_features_in_, num_classes_, classes_
    perturber_ : Perturber
        Fitted perturber; its ``reference_`` is the (scaled) training set it draws from.
    mask_shrinkage_ : float
        Final mask size over its size at initialisation. Context only -- it is not the
        verdict, because how far a healthy mask shrinks depends on the dataset's target
        sparsity rather than on the run's health.
    baseline_net_ : SeekNet or None
        The unmasked reference, when ``collapse_check`` is on.
    baseline_gap_ : float or None
        How much predictive score the unmasked reference beat the masked model by, on the
        data last passed to ``evaluate``.
    mask_collapsed_ : bool or None
        ``evaluate``'s verdict. ``None`` until ``evaluate`` runs with ``collapse_check`` on.

    Attributes set by ``explain``
    -----------------------------
    mask_, binary_mask_, pct_selected_
        The most recent explanation, kept for convenience.
    """

    def __init__(
        self,
        task: str = "classification",
        feature_selection: str = "instancewise",
        lmbda: float = 0.3,
        n_epochs: int = 500,
        hide_hidden_dim: int = 32,
        seek_hidden_dim: int = 32,
        hide_num_hidden_layers: int = 2,
        seek_num_hidden_layers: int = 2,
        perturbation: Union[str, Perturber] = "draw_marginal",
        perturbation_kwargs: Optional[dict] = None,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        lmbda_warmup: float = 1.0,
        lmbda_exponent: float = 2.0,
        mask_temperature: Optional[float] = None,
        mask_threshold: float = 0.5,
        collapse_check: bool = False,
        collapse_gap_threshold: float = 0.1,
        scale_x: bool = True,
        scale_y: bool = True,
        seed: int = 0,
        device: Optional[Union[str, torch.device]] = None,
        verbose: bool = True,
        log_every: Optional[int] = None,
    ):
        if task not in _TASKS:
            raise ValueError(f"task must be one of {_TASKS}, got {task!r}")
        if feature_selection not in FEATURE_SELECTIONS:
            raise ValueError(
                f"feature_selection must be one of {FEATURE_SELECTIONS}, "
                f"got {feature_selection!r}"
            )
        if n_epochs < 1:
            raise ValueError(f"n_epochs must be >= 1, got {n_epochs}")
        if lmbda < 0:
            raise ValueError(f"lmbda must be >= 0, got {lmbda}")

        self.task = task
        self.feature_selection = feature_selection
        self.lmbda = lmbda
        self.n_epochs = n_epochs
        self.hide_hidden_dim = hide_hidden_dim
        self.seek_hidden_dim = seek_hidden_dim
        self.hide_num_hidden_layers = hide_num_hidden_layers
        self.seek_num_hidden_layers = seek_num_hidden_layers
        self.perturbation = perturbation
        self.perturbation_kwargs = perturbation_kwargs
        self.lr = lr
        self.weight_decay = weight_decay
        self.lmbda_warmup = lmbda_warmup
        self.lmbda_exponent = lmbda_exponent
        self.mask_temperature = mask_temperature
        self.mask_threshold = mask_threshold
        self.collapse_check = collapse_check
        self.collapse_gap_threshold = collapse_gap_threshold
        self.scale_x = scale_x
        self.scale_y = scale_y
        self.seed = seed
        self.device = device
        self.verbose = verbose
        self.log_every = log_every

        self.fitted_ = False
        self.net_: Optional[HideAndSeekNet] = None
        self.perturber_: Optional[Perturber] = None
        self.x_mean_ = None
        self.x_scale_ = None
        self.y_mean_ = None
        self.y_scale_ = None
        self.classes_ = None
        self.num_classes_ = None
        self.n_features_in_ = None
        self.history_ = None
        self.mask_train_ = None
        self.binary_mask_train_ = None
        self.mask_ = None
        self.binary_mask_ = None
        self.pct_selected_ = None
        self.mask_shrinkage_ = None
        self.baseline_net_ = None
        self.baseline_gap_ = None
        self.mask_collapsed_ = None

    # ------------------------------------------------------------------ helpers

    @property
    def is_classification(self) -> bool:
        return self.task == "classification"

    @property
    def is_global(self) -> bool:
        return self.feature_selection == "global"

    @property
    def mask_temperature_(self) -> float:
        """The temperature actually used, resolving ``None`` to the per-mode default."""
        if self.mask_temperature is not None:
            return float(self.mask_temperature)
        return _DEFAULT_MASK_TEMPERATURE[self.feature_selection]

    @property
    def x_train_(self) -> torch.Tensor:
        """The scaled training features the perturber draws from."""
        self._check_fitted()
        return self.perturber_.reference_

    def get_params(self) -> dict:
        """Every constructor argument, as passed."""
        return {name: getattr(self, name) for name in _PARAM_NAMES}

    def _check_fitted(self) -> None:
        if not self.fitted_:
            raise RuntimeError("This HideAndSeek instance is not fitted yet. Call fit(X, y).")

    def _resolve_device(self) -> torch.device:
        if self.device is not None:
            return torch.device(self.device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _validate_x(self, X, *, fitting: bool = False) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X must be 2D (n_samples, n_features), got shape {X.shape}")
        if X.shape[0] < 1:
            raise ValueError("X has no rows.")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or infinite values.")
        if not fitting and X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features but this model was fit on {self.n_features_in_}."
            )
        return X

    def _validate_y(self, y, n_samples: int) -> np.ndarray:
        y = np.asarray(y)
        if len(y) != n_samples:
            raise ValueError(f"y has {len(y)} rows but X has {n_samples}.")

        if self.is_classification:
            if y.ndim == 2 and y.shape[1] > 1:
                # one-hot / probability rows
                self.classes_ = np.arange(y.shape[1])
                self.num_classes_ = int(y.shape[1])
                return y.argmax(axis=1).astype(np.int64)
            y = y.reshape(-1)
            self.classes_ = np.unique(y)
            self.num_classes_ = int(len(self.classes_))
            if self.num_classes_ < 2:
                raise ValueError("Classification needs at least 2 distinct classes in y.")
            return np.searchsorted(self.classes_, y).astype(np.int64)

        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        if not np.all(np.isfinite(y)):
            raise ValueError("y contains NaN or infinite values.")
        self.classes_ = None
        self.num_classes_ = None
        return y

    def _encode_targets(self, y) -> np.ndarray:
        """Map user-facing labels onto the class indices ``predict_proba``'s columns use.

        ``classes_`` need not be ``0..C-1`` -- fitting on labels like ``{3, 7}`` is fine --
        so scoring has to translate before comparing against predicted probabilities.
        """
        y = np.asarray(y)
        if y.ndim == 2 and y.shape[1] > 1:
            return y.argmax(axis=1)
        y = y.reshape(-1)
        unknown = np.setdiff1d(y, self.classes_)
        if unknown.size:
            raise ValueError(
                f"y contains labels not seen during fit: {unknown.tolist()}. "
                f"Known classes are {self.classes_.tolist()}."
            )
        return np.searchsorted(self.classes_, y)

    def _transform_x(self, X: np.ndarray) -> np.ndarray:
        if not self.scale_x:
            return X
        return (X - self.x_mean_) / self.x_scale_

    def _to_tensor(self, X: np.ndarray, device: torch.device) -> torch.Tensor:
        return torch.as_tensor(X, dtype=torch.float32).to(device)

    # ---------------------------------------------------------------------- fit

    def fit(self, X, y) -> "HideAndSeek":
        """Train the hider and seeker jointly on ``(X, y)``."""
        X = self._validate_x(X, fitting=True)
        y = self._validate_y(y, n_samples=X.shape[0])
        self.n_features_in_ = X.shape[1]
        device = self._resolve_device()

        # --- standardisation, fit on training data and kept on the model ---
        if self.scale_x:
            self.x_mean_ = X.mean(axis=0)
            scale = X.std(axis=0)
            scale[scale < 1e-8] = 1.0  # leave constant columns alone
            self.x_scale_ = scale
        else:
            self.x_mean_ = None
            self.x_scale_ = None
        X_scaled = self._transform_x(X)

        if self.task == "regression" and self.scale_y:
            self.y_mean_ = float(y.mean())
            self.y_scale_ = max(float(y.std()), 1e-8)
            y_scaled = (y - self.y_mean_) / self.y_scale_
        else:
            self.y_mean_ = None
            self.y_scale_ = None
            y_scaled = y

        # --- build ---
        torch.manual_seed(self.seed)  # weight initialisation
        output_dim = self.num_classes_ if self.is_classification else 1
        net = HideAndSeekNet(
            input_dim=self.n_features_in_,
            output_dim=output_dim,
            hide_hidden_dim=self.hide_hidden_dim,
            seek_hidden_dim=self.seek_hidden_dim,
            hide_num_hidden_layers=self.hide_num_hidden_layers,
            seek_num_hidden_layers=self.seek_num_hidden_layers,
            mask_temperature=self.mask_temperature_,
            feature_selection=self.feature_selection,
        ).to(device)

        x_t = self._to_tensor(X_scaled, device)
        if self.is_classification:
            y_t = torch.as_tensor(y_scaled, dtype=torch.long).to(device)
        else:
            y_t = torch.as_tensor(y_scaled, dtype=torch.float32).to(device)

        perturber = make_perturber(
            self.perturbation, seed=self.seed, **(self.perturbation_kwargs or {})
        )
        perturber.fit(x_t)

        optimizer = torch.optim.Adam(
            net.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        # --- train (full batch) ---
        log_every = self.log_every or max(1, self.n_epochs // 5)
        history = {"epoch": [], "loss": [], "task_loss": [], "mask_mean": [], "lmbda_eff": []}

        for epoch in range(self.n_epochs):
            net.train()
            optimizer.zero_grad(set_to_none=True)

            x_perturbed = perturber.sample(x_t)
            output, mask = net(x_t, x_perturbed)

            lmbda_eff = lambda_schedule(
                epoch,
                self.n_epochs,
                self.lmbda,
                warmup_frac=self.lmbda_warmup,
                exponent=self.lmbda_exponent,
            )
            loss, task_term, mask_term = total_loss(
                output, y_t, mask, self.task, lmbda_eff
            )

            loss.backward()
            optimizer.step()

            history["epoch"].append(epoch)
            history["loss"].append(float(loss.detach()))
            history["task_loss"].append(float(task_term))
            history["mask_mean"].append(float(mask_term))
            history["lmbda_eff"].append(lmbda_eff)

            if self.verbose and (epoch % log_every == 0 or epoch == self.n_epochs - 1):
                print(
                    f"epoch {epoch:>5d} | loss {float(loss.detach()):.4f} "
                    f"| task {float(task_term):.4f} | mask {float(mask_term):.4f} "
                    f"| lmbda {lmbda_eff:.4f}"
                )

        self.net_ = net
        self.perturber_ = perturber
        self.history_ = history
        self.fitted_ = True

        self.mask_train_ = self._masks_from_scaled(x_t)
        self.binary_mask_train_ = (self.mask_train_ > self.mask_threshold).astype(float)
        self._record_mask_shrinkage()
        if self.collapse_check:
            self.baseline_net_ = self._fit_baseline(x_t, y_t, output_dim, device)
        return self

    def _fit_baseline(self, x_t, y_t, output_dim, device) -> SeekNet:
        """A seeker trained on the raw features: the reference the mask is judged against."""
        torch.manual_seed(self.seed)
        net = SeekNet(
            input_dim=self.n_features_in_, hidden_dim=self.seek_hidden_dim,
            output_dim=output_dim, num_hidden_layers=self.seek_num_hidden_layers,
        ).to(device)
        optimizer = torch.optim.Adam(
            net.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        for _ in range(self.n_epochs):
            net.train()
            optimizer.zero_grad(set_to_none=True)
            task_loss(net(x_t), y_t, self.task).backward()
            optimizer.step()
        net.eval()
        return net

    # ------------------------------------------------------------- collapse check

    def _record_mask_shrinkage(self) -> None:
        """How far the mask ended up from where it started. Context for a flagged run."""
        mask_mean = self.history_["mask_mean"]
        initial = mask_mean[0]
        self.mask_shrinkage_ = float(mask_mean[-1] / initial) if initial > 0 else float("nan")

    def _baseline_score(self, X, y) -> float:
        """The unmasked reference's score on ``X``, in the same units as the model's own."""
        x_t = self._prepare(X)
        with torch.no_grad():
            output = self.baseline_net_(x_t).cpu()
        if self.is_classification:
            probs = torch.softmax(output, dim=1).numpy()
            return classification_metrics(self._encode_targets(y), probs)["roc_auc"]
        y_pred = output.numpy().reshape(-1)
        if self.y_mean_ is not None:
            y_pred = y_pred * self.y_scale_ + self.y_mean_
        return regression_metrics(y, y_pred)["r2"]

    def _check_for_collapse(self, X, y, model_score: float) -> float:
        """Compare the masked model against the unmasked reference on held-out data."""
        gap = self._baseline_score(X, y) - model_score
        self.baseline_gap_ = float(gap)
        self.mask_collapsed_ = bool(gap > self.collapse_gap_threshold)
        if self.mask_collapsed_:
            warnings.warn(
                f"Mask collapse: an unmasked model scores {gap:.4f} higher than this one "
                f"(threshold {self.collapse_gap_threshold}), so masking cost predictive power "
                "rather than merely removing noise. The hider appears to have given up "
                "informative features, making this run's selection unreliable. Refitting with "
                "a different seed or lower lambda usually resolves it.\n"
                f"  config    : seed={self.seed}, lmbda={self.lmbda}, "
                f"n_epochs={self.n_epochs}, perturbation={self.perturbation!r}\n"
                f"  mask size : ended at {self.mask_shrinkage_:.1%} of its initial size",
                MaskCollapseWarning,
                stacklevel=3,
            )
        return self.baseline_gap_

    def collapse_report(self) -> dict:
        """The collapse check's inputs and verdict, for logging across many runs."""
        self._check_fitted()
        mask_mean = self.history_["mask_mean"]
        return {
            "collapsed": self.mask_collapsed_,
            "baseline_gap": self.baseline_gap_,
            "threshold": self.collapse_gap_threshold,
            "check_enabled": self.collapse_check,
            "shrinkage": self.mask_shrinkage_,
            "mask_mean_initial": mask_mean[0],
            "mask_mean_final": mask_mean[-1],
            "seed": self.seed,
            "lmbda": self.lmbda,
            "n_epochs": self.n_epochs,
        }

    # ------------------------------------------------------------------ inference

    def _masks_from_scaled(self, x_t: torch.Tensor) -> np.ndarray:
        self.net_.eval()
        with torch.no_grad():
            # contiguous(): the global hider hands back one row expanded n times, and without
            # this the array would share that row's memory across every row of the copy.
            return self.net_.hide(x_t).cpu().contiguous().numpy()

    def _prepare(self, X) -> torch.Tensor:
        self._check_fitted()
        X = self._validate_x(X)
        return self._to_tensor(self._transform_x(X), self.x_train_.device)

    def explain(self, X, binary: bool = False) -> np.ndarray:
        """Soft mask for each row of ``X`` -- the feature selection.

        The mask depends only on ``X``, so this is deterministic: no perturbation is drawn.
        Under global selection it does not depend on ``X`` at all, so every row comes back the
        same; the shape is kept per-row so that scoring against a per-row ground truth still
        works and shows what one shared mask can and cannot do.
        Also stores ``mask_``, ``binary_mask_`` and ``pct_selected_``.
        """
        mask = self._masks_from_scaled(self._prepare(X))
        self.mask_ = mask
        self.binary_mask_ = (mask > self.mask_threshold).astype(float)
        self.pct_selected_ = float(self.binary_mask_.mean())
        return self.binary_mask_ if binary else mask

    def _forward(self, X) -> np.ndarray:
        """Raw seeker output, with masked features filled in from the perturber.

        Unlike the mask, the prediction depends on which null values get drawn. The draw is
        therefore taken from a fixed inference stream, so repeated calls agree with each
        other and ``predict`` agrees with ``predict_proba``. That stream is separate from
        the one training consumed, and training's RNG state is left alone.
        """
        x_t = self._prepare(X)
        self.net_.eval()
        with torch.no_grad():
            x_perturbed = self.perturber_.sample(x_t, seed=self.seed + 1)
            output, _ = self.net_(x_t, x_perturbed)
        return output.cpu().numpy()

    def predict_proba(self, X) -> np.ndarray:
        """Class probabilities, shape (n, num_classes_). Classification only."""
        if not self.is_classification:
            raise AttributeError("predict_proba is only available for task='classification'.")
        logits = torch.as_tensor(self._forward(X))
        return torch.softmax(logits, dim=1).numpy()

    def predict(self, X) -> np.ndarray:
        """Predicted labels (classification) or values in original units (regression)."""
        if self.is_classification:
            return self.classes_[self.predict_proba(X).argmax(axis=1)]
        y_pred = self._forward(X).reshape(-1)
        if self.y_mean_ is not None:
            y_pred = y_pred * self.y_scale_ + self.y_mean_
        return y_pred

    def evaluate(self, X, y, g: Optional[np.ndarray] = None) -> dict:
        """Prediction metrics, plus mask metrics when a ground-truth mask ``g`` is given.

        ``g`` has the same shape as the mask, with 1 where a feature genuinely drives that
        instance's target.
        """
        scores: dict = {}
        if self.is_classification:
            scores.update(
                classification_metrics(self._encode_targets(y), self.predict_proba(X))
            )
        else:
            scores.update(regression_metrics(y, self.predict(X)))

        self.explain(X)
        scores["pct_selected"] = self.pct_selected_
        if g is not None:
            scores.update(mask_metrics(self.binary_mask_, g))

        if self.baseline_net_ is not None:
            reference_metric = "roc_auc" if self.is_classification else "r2"
            scores["baseline_gap"] = self._check_for_collapse(
                X, y, scores[reference_metric]
            )
            scores["collapsed"] = self.mask_collapsed_
        return scores

    # ------------------------------------------------------------- persistence

    def save(self, path) -> None:
        """Save the fitted model, including its scalers and perturbation reference bank."""
        self._check_fitted()
        torch.save(
            {
                "params": self.get_params(),
                "state_dict": self.net_.state_dict(),
                "perturber": self.perturber_,
                "fitted": {
                    "n_features_in_": self.n_features_in_,
                    "num_classes_": self.num_classes_,
                    "classes_": self.classes_,
                    "x_mean_": self.x_mean_,
                    "x_scale_": self.x_scale_,
                    "y_mean_": self.y_mean_,
                    "y_scale_": self.y_scale_,
                    "history_": self.history_,
                    "mask_train_": self.mask_train_,
                    "binary_mask_train_": self.binary_mask_train_,
                    "mask_shrinkage_": self.mask_shrinkage_,
                    "baseline_state_dict": (None if self.baseline_net_ is None
                                            else self.baseline_net_.state_dict()),
                    "mask_collapsed_": self.mask_collapsed_,
                },
            },
            path,
        )

    @classmethod
    def load(cls, path, device: Optional[Union[str, torch.device]] = None) -> "HideAndSeek":
        """Load a model saved by ``save``."""
        # weights_only=False: the payload carries the fitted perturber, not just tensors.
        blob = torch.load(path, map_location="cpu", weights_only=False)

        params = dict(blob["params"])
        if device is not None:
            params["device"] = device
        model = cls(**params)
        target = model._resolve_device()

        baseline_state = blob["fitted"].pop("baseline_state_dict", None)
        for key, value in blob["fitted"].items():
            setattr(model, key, value)

        output_dim = model.num_classes_ if model.is_classification else 1
        net = HideAndSeekNet(
            input_dim=model.n_features_in_,
            output_dim=output_dim,
            hide_hidden_dim=model.hide_hidden_dim,
            seek_hidden_dim=model.seek_hidden_dim,
            hide_num_hidden_layers=model.hide_num_hidden_layers,
            seek_num_hidden_layers=model.seek_num_hidden_layers,
            mask_temperature=model.mask_temperature_,
            feature_selection=model.feature_selection,
        )
        net.load_state_dict(blob["state_dict"])
        model.net_ = net.to(target)

        if baseline_state is not None:
            baseline = SeekNet(
                input_dim=model.n_features_in_, hidden_dim=model.seek_hidden_dim,
                output_dim=(model.num_classes_ if model.is_classification else 1),
                num_hidden_layers=model.seek_num_hidden_layers,
            )
            baseline.load_state_dict(baseline_state)
            model.baseline_net_ = baseline.to(target).eval()

        perturber = blob["perturber"]
        perturber.reference_ = perturber.reference_.to(target)
        model.perturber_ = perturber

        model.fitted_ = True
        return model

    # ------------------------------------------------------------------ display

    @property
    def feature_importances_(self) -> np.ndarray:
        """Fraction of training instances for which each feature is kept."""
        self._check_fitted()
        return self.mask_train_.mean(axis=0)

    @property
    def global_mask_(self) -> np.ndarray:
        """The single soft mask shared by every instance. Global selection only."""
        if not self.is_global:
            raise AttributeError(
                "global_mask_ is only available for feature_selection='global'. "
                "Instance-wise masks are per row: use explain(X) or mask_train_."
            )
        self._check_fitted()
        with torch.no_grad():
            return self.net_.hide.mask().cpu().numpy()

    def summary(self) -> str:
        """A readable dump of configuration and fitted state."""
        lines = [
            f"HideAndSeek(task={self.task!r}, feature_selection={self.feature_selection!r})"
        ]
        if not self.fitted_:
            lines.append("  not fitted")
        else:
            lines.append(
                f"  data          : {self.x_train_.shape[0]} x {self.n_features_in_}"
                + (f", {self.num_classes_} classes" if self.is_classification else "")
            )
            hider = (
                f"global ({self.n_features_in_} logits)"
                if self.is_global
                else f"{self.hide_hidden_dim}x{self.hide_num_hidden_layers}"
            )
            lines.append(
                f"  architecture  : hide {hider} (T={self.mask_temperature_})"
                f", seek {self.seek_hidden_dim}x{self.seek_num_hidden_layers}"
            )
            lines.append(
                f"  training      : {self.n_epochs} epochs, lr={self.lr}, "
                f"lmbda={self.lmbda} (warmup {self.lmbda_warmup}, exp {self.lmbda_exponent})"
            )
            lines.append(f"  perturbation  : {self.perturber_!r}")
            lines.append(
                "  scale_x       : "
                + ("off" if not self.scale_x else f"on, mean/scale over {self.n_features_in_} cols")
            )
            lines.append(
                "  scale_y       : "
                + (
                    "n/a"
                    if self.is_classification
                    else ("off" if self.y_mean_ is None else f"mean={self.y_mean_:.4g}, scale={self.y_scale_:.4g}")
                )
            )
            lines.append(f"  final loss    : {self.history_['loss'][-1]:.4f}")
            lines.append(
                f"  mask size     : ended at {self.mask_shrinkage_:.0%} of its initial size"
            )
            if not self.collapse_check:
                verdict = "not checked (collapse_check=False)"
            elif self.mask_collapsed_ is None:
                verdict = "pending -- call evaluate() on held-out data"
            else:
                verdict = (f"COLLAPSED (gap {self.baseline_gap_:+.4f})"
                           if self.mask_collapsed_ else f"ok (gap {self.baseline_gap_:+.4f})")
            lines.append(f"  collapse      : {verdict}")
            lines.append(
                f"  mask kept     : {self.binary_mask_train_.mean():.4f} of features on train"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        state = "fitted" if self.fitted_ else "unfitted"
        return (
            f"HideAndSeek(task={self.task!r}, "
            f"feature_selection={self.feature_selection!r}, lmbda={self.lmbda}, "
            f"n_epochs={self.n_epochs}, perturbation={self.perturbation!r}, {state})"
        )
