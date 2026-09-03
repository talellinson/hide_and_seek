"""The Syn1-Syn6 synthetic benchmarks, with per-instance ground truth.

Ported from ``Data_Generation.py`` in the AISTATS_2026 repo, copied rather than imported so
this project owns its generator. Three differences from the original, all deliberate:

* **The mechanisms return log-odds.** The original's ``syn1/syn2/syn3`` return
  ``exp(f(x))`` -- an odds -- under the name ``logit``, and ``Label_Generation`` then forms
  ``prob_0 = logit / (1 + logit)``. Exponentiating once at the end instead makes the name
  accurate and removes two overflow paths: ``exp(z)`` reaches ``inf`` for Syn3 by
  ``x9 <= -6`` (giving ``prob_0 = inf/(1+inf) = nan``), and the original's branch
  combination ``combined += logits[i] * (idx == i)`` turns an overflow in an *unselected*
  branch into ``inf * 0 = nan``, poisoning a row that never used that mechanism. Selecting
  on log-odds with ``np.where`` never exponentiates the discarded branch at all.
* **The RNG is passed in, not seeded globally.** ``np.random.seed(seed)`` mutated global
  state; here ``generate_data`` builds a ``np.random.default_rng(seed)``.
* **Synthetic data only.** The original's ``data_mode_detail`` argument existed solely to
  swap in the credit-default features, along with the unused Syn7/Syn4S-6S/SynQ variants.
  Both are gone.

``g_truth[i, j] == 1`` marks that feature ``j`` genuinely drives row ``i``'s label. For the
switched datasets (Syn4-Syn6) the switch feature itself is always relevant.
"""

import numpy as np

SWITCH_FEATURE = 10
NUM_FEATURES = 11
DATASETS = ("Syn1", "Syn2", "Syn3", "Syn4", "Syn5", "Syn6")

_OUTPUTS = ("Y", "Prob", "Logit")


# ---- X generation ---- #
def generate_X(n=10000, num_features=11, rho=0.0, rng=None):
    """Draw the features.

    ``rho`` is the equicorrelation between every pair of features; 0.0 draws them
    independently. Note that the correlated path calls ``rng.multivariate_normal``, which
    does *not* produce the same stream on a ``Generator`` as on a ``RandomState`` -- unlike
    the ``rho = 0`` path, which does.
    """
    rng = np.random.default_rng() if rng is None else rng

    if rho == 0.0 or rho is None:
        return rng.normal(size=(n, num_features))

    cov_matrix = np.full((num_features, num_features), rho)
    np.fill_diagonal(cov_matrix, 1.0)
    return rng.multivariate_normal(np.zeros(num_features), cov_matrix, size=n)


# ---- Base definitions ---- #
# Each returns the log-odds and the features it depends on, both wrapped in a list because
# create_complex_syn concatenates them across mechanisms.
def syn1(X):
    logit = X[:, 0] * X[:, 1]
    return [logit], [[0, 1]]


def syn2(X):
    logit = np.sum(X[:, 2:6] ** 2, axis=1) - 4.0
    return [logit], [[2, 3, 4, 5]]


def syn3(X):
    # L2X and INVASE both used 0.2 here despite writing otherwise in their papers.
    logit = (
        -10 * np.sin(0.2 * X[:, 6])
        + np.abs(X[:, 7])
        + X[:, 8]
        + np.exp(-X[:, 9])
        - 2.4
    )
    return [logit], [[6, 7, 8, 9]]


# ---- Complex variant factory ---- #
def create_complex_syn(syn_functions, allocation_logic):
    """Combine several mechanisms, one per instance, chosen by ``allocation_logic``."""

    def complex_syn(X):
        all_logits = []
        all_features = []
        for syn_func in syn_functions:
            logits, features = syn_func(X)
            all_logits.extend(logits)
            all_features.extend(features)

        if len(all_logits) < 2:
            raise ValueError("At least two synthetic functions are required for complex synthesis.")

        idx, _ = allocation_logic(X, len(all_logits))
        combined_logit = np.zeros_like(all_logits[0])
        for i, logit in enumerate(all_logits):
            combined_logit = np.where(idx == i, logit, combined_logit)

        return [combined_logit], all_features

    return complex_syn


# ---- Allocation logic ---- #
def one_switch_x11(X, num_logits):
    """First logit for ``X[:, 10] < 0``, second for ``X[:, 10] >= 0``.

    Returns the per-row mechanism index and, keyed by the feature that did the switching,
    the rows whose label depended on it.
    """
    if num_logits != 2:
        raise ValueError("Binary allocation requires exactly 2 logits")
    idx = np.zeros(X.shape[0], dtype=int)
    idx[X[:, SWITCH_FEATURE] >= 0] = 1
    switch_features = {SWITCH_FEATURE: np.arange(len(X))}
    return idx, switch_features


# ---- Registry ---- #
SYN_FUNCTIONS = {
    "Syn1": syn1,
    "Syn2": syn2,
    "Syn3": syn3,
    "Syn4": create_complex_syn([syn1, syn2], one_switch_x11),
    "Syn5": create_complex_syn([syn1, syn3], one_switch_x11),
    "Syn6": create_complex_syn([syn2, syn3], one_switch_x11),
}


def _sigmoid(z):
    """Stable logistic, so an extreme exponent saturates instead of overflowing to nan."""
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


# ---- Unified generator ---- #
def Label_Generation(X, data_type, rng):
    """Returns ``(y, prob_y, g_truth, logit)`` for one benchmark's features."""
    n, d = X.shape

    if data_type not in SYN_FUNCTIONS:
        raise ValueError(f"Unknown data_type: {data_type}. Choose one of {DATASETS}.")
    logit, features = SYN_FUNCTIONS[data_type](X)
    logit = logit[0]  # there is only one

    # ---- Probabilities ---- #
    prob_0 = _sigmoid(logit).reshape(n, 1)
    prob_1 = 1.0 - prob_0
    prob_y = np.concatenate((prob_0, prob_1), axis=1)

    # ---- Ground truth mask ---- #
    if data_type in ("Syn1", "Syn2", "Syn3"):
        # A single mechanism, so every instance depends on the same features.
        idx = np.zeros(n, dtype=int)
        switch_features = {}
    else:
        idx, switch_features = one_switch_x11(X, 2)

    g_truth = np.zeros((n, d))
    for i, allocated_feats in enumerate(features):
        for feat in allocated_feats:
            g_truth[idx == i, feat] = 1
    for feat, switch_indices in switch_features.items():
        g_truth[switch_indices, feat] = 1

    # ---- Sampling ---- #
    y = np.zeros((n, 2))
    y[:, 0] = rng.binomial(1, prob_0.flatten())
    y[:, 1] = 1 - y[:, 0]
    return y, prob_y, g_truth, logit


def generate_data(
    n=10000,
    data_type="Syn1",
    seed=0,
    out="Y",
    num_features=NUM_FEATURES,
    rho=0.0,
    rng=None,
):
    """Returns ``(X, Y_Out, g_truth)`` for one benchmark.

    ``out`` selects the target: ``'Y'`` gives one-hot sampled labels ``(n, 2)``, ``'Prob'``
    the class probabilities ``(n, 2)``, and ``'Logit'`` the log-odds ``(n,)`` -- the
    regression target, and the quantity with ``prob_0 = sigmoid(logit)``.

    ``rng`` defaults to ``np.random.default_rng(seed)``. Passing a
    ``np.random.RandomState(seed)`` instead reproduces the AISTATS_2026 numbers exactly;
    only the fidelity test does that.
    """
    if out not in _OUTPUTS:
        raise ValueError(f"param 'out' must be one of {_OUTPUTS}, got {out!r}")
    if rng is None:
        rng = np.random.default_rng(seed)

    X = generate_X(n, num_features, rho, rng)
    Y, Prob_Y, g_truth, logit = Label_Generation(X, data_type, rng)

    Y_Out = {"Y": Y, "Prob": Prob_Y, "Logit": logit}[out]
    return X, Y_Out, g_truth


def train_test(data_type, n=10000, seed=0, out="Y", num_features=NUM_FEATURES, rho=0.0):
    """Train and test splits drawn independently, on the repo's ``(seed, seed + 1)`` convention."""
    x_train, y_train, _ = generate_data(
        n=n, data_type=data_type, seed=seed, out=out, num_features=num_features, rho=rho
    )
    x_test, y_test, g_test = generate_data(
        n=n, data_type=data_type, seed=seed + 1, out=out, num_features=num_features, rho=rho
    )
    return x_train, y_train, x_test, y_test, g_test
