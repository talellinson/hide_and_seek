"""Perturbers: sources of "null" feature values used to fill in what the mask hides.

A perturber is fit once on the training features, and that sample becomes its permanent
reference bank -- every value it emits is drawn from there, with replacement. ``sample(X)``
returns one null row per row of ``X`` for any number of rows down to one, using ``X`` only
for its row count and, in the conditional case, for the other columns of each row as
conditioning context.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Union

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor

__all__ = [
    "Perturber",
    "MarginalPerturber",
    "ConditionalRFPerturber",
    "make_perturber",
    "PERTURBATION_METHODS",
]

ArrayLike = Union[np.ndarray, torch.Tensor]


class Perturber(ABC):
    """Base class. Fit on training features, then sample a null counterpart for any batch."""

    def __init__(self, seed: Optional[int] = None):
        self.seed = seed
        self.reference_: Optional[torch.Tensor] = None
        self.reset(seed)

    # ---- RNG -------------------------------------------------------------------

    def reset(self, seed: Optional[int] = None) -> "Perturber":
        """Re-seed this perturber's private RNGs, so a draw sequence can be replayed."""
        if seed is not None:
            self.seed = seed
        self._stream_seed = self.seed
        self._np_rng = np.random.default_rng(self._stream_seed)
        self._torch_gens: dict = {}
        return self

    def _torch_generator(self, device: torch.device) -> torch.Generator:
        key = str(device)
        gen = self._torch_gens.get(key)
        if gen is None:
            gen = torch.Generator(device=device)
            if self._stream_seed is None:
                gen.seed()
            else:
                gen.manual_seed(int(self._stream_seed))
            self._torch_gens[key] = gen
        return gen

    # ---- shape/type plumbing ---------------------------------------------------

    @staticmethod
    def _as_tensor(X: ArrayLike) -> torch.Tensor:
        if isinstance(X, torch.Tensor):
            t = X
        else:
            t = torch.as_tensor(np.asarray(X, dtype=np.float32))
        if t.ndim != 2:
            raise ValueError(f"X must be 2D (n_samples, n_features), got shape {tuple(t.shape)}")
        if not t.is_floating_point():
            t = t.float()
        return t

    @property
    def is_fitted(self) -> bool:
        return self.reference_ is not None

    @property
    def n_reference_(self) -> int:
        """Number of training rows in the reference bank."""
        self._check_fitted()
        return int(self.reference_.shape[0])

    @property
    def n_features_(self) -> int:
        self._check_fitted()
        return int(self.reference_.shape[1])

    def _check_fitted(self) -> None:
        if self.reference_ is None:
            raise RuntimeError(
                f"{type(self).__name__} is not fitted. Call fit(X_train) before sample(X)."
            )

    # ---- public API ------------------------------------------------------------

    def fit(self, X: ArrayLike) -> "Perturber":
        """Pin the reference bank to this training sample."""
        X = self._as_tensor(X)
        if X.shape[0] < 1:
            raise ValueError("Cannot fit a perturber on an empty reference sample.")
        self._fit(X)
        self.reference_ = X
        return self

    def sample(self, X: ArrayLike, seed: Optional[int] = None) -> torch.Tensor:
        """Draw one null row per row of ``X``, from the fitted training bank.

        Successive calls advance this perturber's RNG, as training wants. Pass ``seed`` for
        a one-off draw from an independent stream instead -- the same ``seed`` always gives
        the same draw, and the perturber's own RNG state is left untouched.
        """
        self._check_fitted()
        X = self._as_tensor(X)
        if X.shape[1] != self.n_features_:
            raise ValueError(
                f"X has {X.shape[1]} features but this perturber was fit on {self.n_features_}."
            )
        if seed is None:
            return self._sample(X)

        saved = (self._stream_seed, self._np_rng, self._torch_gens)
        self._stream_seed = seed
        self._np_rng = np.random.default_rng(seed)
        self._torch_gens = {}
        try:
            return self._sample(X)
        finally:
            self._stream_seed, self._np_rng, self._torch_gens = saved

    def _fit(self, X: torch.Tensor) -> None:  # pragma: no cover - default is a no-op
        return None

    @abstractmethod
    def _sample(self, X: torch.Tensor) -> torch.Tensor:
        ...

    def __repr__(self) -> str:
        state = f"fit on {self.n_reference_}x{self.n_features_}" if self.is_fitted else "unfitted"
        return f"{type(self).__name__}(seed={self.seed}, {state})"


class MarginalPerturber(Perturber):
    """Draw each feature independently from its training marginal ("draw_marginal").

    For every output cell an index into the reference bank is drawn uniformly and
    independently, with replacement, so ``out[i, j] = X_train[idx[i, j], j]``. Columns are
    therefore mutually independent: this destroys all dependence between features, which is
    the null the seeker is asked to distinguish real signal from.
    """

    def _sample(self, X: torch.Tensor) -> torch.Tensor:
        ref = self.reference_
        gen = self._torch_generator(ref.device)
        idx = torch.randint(
            low=0,
            high=ref.shape[0],
            size=(X.shape[0], ref.shape[1]),
            generator=gen,
            device=ref.device,
        )
        # gather along dim 0 gives out[i, j] = ref[idx[i, j], j] -- per-cell i.i.d. draws.
        out = torch.gather(ref, 0, idx)
        return out.to(device=X.device, dtype=X.dtype)


class _RFColumnSampler:
    """Conditional sampler for one column, backed by random-forest leaf co-occurrence.

    Fits a forest predicting ``X[:, j]`` from the other columns, then indexes the training
    rows by the leaf they fall into. Sampling a value for a query row means finding the
    leaves that row reaches and returning the column-``j`` value of a random training row
    that shares one -- an approximate draw from ``P(X_j | X_-j)``.

    The leaf index is stored per tree in CSR form (``starts``, ``counts``, ``members``) so
    that sampling is fully vectorized rather than a Python loop over rows.
    """

    def __init__(
        self,
        column: int,
        n_estimators: int = 100,
        min_samples_leaf: int = 30,
        random_state: Optional[int] = None,
        n_jobs: int = -1,
    ):
        self.column = column
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.forest: Optional[RandomForestRegressor] = None

    def fit(self, X: np.ndarray) -> "_RFColumnSampler":
        j = self.column
        y = X[:, j].astype(np.float64, copy=True)
        X_minus = np.delete(X, j, axis=1)

        self.forest = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.forest.fit(X_minus, y)

        leaves = self.forest.apply(X_minus).astype(np.int64)  # (n, n_trees)
        n, n_trees = leaves.shape
        n_nodes = max(est.tree_.node_count for est in self.forest.estimators_)

        starts = np.zeros((n_trees, n_nodes), dtype=np.int32)
        counts = np.zeros((n_trees, n_nodes), dtype=np.int32)
        members = np.empty((n_trees, n), dtype=np.int32)

        for t in range(n_trees):
            col = leaves[:, t]
            order = np.argsort(col, kind="stable")
            members[t] = order
            sorted_col = col[order]
            uniq, first, cnt = np.unique(sorted_col, return_index=True, return_counts=True)
            starts[t, uniq] = first
            counts[t, uniq] = cnt

        self._y = y
        self._starts = starts
        self._counts = counts
        self._members = members
        self.reference_leaves = leaves
        return self

    def apply(self, X: np.ndarray) -> np.ndarray:
        """Leaf ids reached by each row of ``X``, shape (n, n_trees)."""
        return self.forest.apply(np.delete(X, self.column, axis=1)).astype(np.int64)

    def sample(self, leaves: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Draw one training value of column ``j`` per row, given that row's leaves."""
        n, n_trees = leaves.shape
        rows = np.arange(n)
        tree_ids = np.arange(n_trees)

        # Pick a tree with probability proportional to the size of the leaf this row hits,
        # so larger (less confident) leaves are not over-weighted relative to their mass.
        sizes = self._counts[tree_ids[None, :], leaves]
        cdf = np.cumsum(sizes, axis=1, dtype=np.float64)
        totals = cdf[:, -1:]
        if not np.all(totals > 0):
            raise RuntimeError(
                f"Column {self.column}: some rows reached only empty leaves; "
                "the forest index is inconsistent with the reference sample."
            )
        draw = rng.random((n, 1)) * totals
        tree = np.minimum((cdf <= draw).sum(axis=1), n_trees - 1)

        # Then pick a uniform training member of that leaf.
        leaf = leaves[rows, tree]
        count = self._counts[tree, leaf].astype(np.int64)
        offset = (rng.random(n) * count).astype(np.int64)
        np.minimum(offset, count - 1, out=offset)
        pos = self._starts[tree, leaf].astype(np.int64) + offset
        return self._y[self._members[tree, pos]]


class ConditionalRFPerturber(Perturber):
    """Draw each feature from its training conditional given the other features.

    Unlike the marginal perturber this preserves dependence between features: the value it
    substitutes for feature ``j`` is one a training row with similar ``X_-j`` actually had.
    Selecting a feature under this null therefore means it carries information about ``y``
    *beyond* what the remaining features already carry.

    Conditioning uses the rows passed to ``sample`` -- the ones actually being explained --
    while the returned values remain training values.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        min_samples_leaf: int = 30,
        seed: Optional[int] = None,
        n_jobs: int = -1,
    ):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.n_jobs = n_jobs
        self.samplers_: list = []
        super().__init__(seed=seed)

    def _fit(self, X: torch.Tensor) -> None:
        X_np = X.detach().cpu().numpy()
        n, p = X_np.shape
        if p < 2:
            raise ValueError("conditional_rf needs at least 2 features to condition on.")
        if n < 2 * self.min_samples_leaf:
            raise ValueError(
                f"conditional_rf needs at least 2 * min_samples_leaf = "
                f"{2 * self.min_samples_leaf} training rows to give leaves anything to "
                f"resample from, got {n}. Lower min_samples_leaf or use more data."
            )
        self.samplers_ = [
            _RFColumnSampler(
                column=j,
                n_estimators=self.n_estimators,
                min_samples_leaf=self.min_samples_leaf,
                random_state=None if self.seed is None else int(self.seed) + j,
                n_jobs=self.n_jobs,
            ).fit(X_np)
            for j in range(p)
        ]

    def _sample(self, X: torch.Tensor) -> torch.Tensor:
        # Applying the forests is the expensive part, so reuse the leaves computed at fit
        # time whenever we are asked to perturb the reference sample itself -- which is
        # every epoch of training.
        use_cache = X is self.reference_
        X_np = None if use_cache else X.detach().cpu().numpy()

        out = np.empty((X.shape[0], X.shape[1]), dtype=np.float32)
        for j, sampler in enumerate(self.samplers_):
            leaves = sampler.reference_leaves if use_cache else sampler.apply(X_np)
            out[:, j] = sampler.sample(leaves, self._np_rng)
        return torch.as_tensor(out, dtype=X.dtype, device=X.device)


PERTURBATION_METHODS = {
    "draw_marginal": MarginalPerturber,
    "conditional_rf": ConditionalRFPerturber,
}


def make_perturber(
    method: Union[str, Perturber], seed: Optional[int] = None, **kwargs
) -> Perturber:
    """Build a perturber by name, or pass an existing instance straight through."""
    if isinstance(method, Perturber):
        return method
    try:
        cls = PERTURBATION_METHODS[method]
    except KeyError:
        raise ValueError(
            f"Unknown perturbation method {method!r}. "
            f"Choose one of {sorted(PERTURBATION_METHODS)}."
        ) from None
    return cls(seed=seed, **kwargs)
