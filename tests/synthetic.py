"""The Syn1-Syn6 synthetic benchmarks, with per-instance ground truth.

Each dataset draws ``X ~ N(0, I)`` over 11 features and labels it through one or two
mechanisms. Syn1-Syn3 use a single mechanism, so every row depends on the same features.
Syn4-Syn6 switch between two mechanisms on the sign of feature 10, so *which* features
matter changes from row to row -- that is what an instance-wise mask has to recover, and
what a single global feature ranking cannot express.

``g[i, j] == 1`` marks that feature ``j`` genuinely drives row ``i``'s label. For the
switched datasets the switch feature itself is always relevant.
"""

import numpy as np

SWITCH_FEATURE = 10
NUM_FEATURES = 11
DATASETS = ("Syn1", "Syn2", "Syn3", "Syn4", "Syn5", "Syn6")


def _sigmoid(z):
    """Stable logistic, so an extreme exponent saturates instead of overflowing to nan."""
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


# Each mechanism returns the log-odds and the features it depends on. The label draw is
# prob_0 = sigmoid(z), which is exactly logit/(1+logit) for logit = exp(z).
def _syn1(X):
    return X[:, 0] * X[:, 1], [0, 1]


def _syn2(X):
    return np.sum(X[:, 2:6] ** 2, axis=1) - 4.0, [2, 3, 4, 5]


def _syn3(X):
    z = -10.0 * np.sin(0.2 * X[:, 6]) + np.abs(X[:, 7]) + X[:, 8] + np.exp(-X[:, 9]) - 2.4
    return z, [6, 7, 8, 9]


_MECHANISMS = {
    "Syn1": (_syn1,),
    "Syn2": (_syn2,),
    "Syn3": (_syn3,),
    "Syn4": (_syn1, _syn2),
    "Syn5": (_syn1, _syn3),
    "Syn6": (_syn2, _syn3),
}


def generate(name, n=10_000, seed=0, num_features=NUM_FEATURES):
    """Returns ``(X, y_onehot, g)`` for one benchmark."""
    if name not in _MECHANISMS:
        raise ValueError(f"Unknown dataset {name!r}. Choose one of {DATASETS}.")

    mechanisms = _MECHANISMS[name]
    switched = len(mechanisms) > 1

    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, num_features))

    log_odds, feature_sets = zip(*(mechanism(X) for mechanism in mechanisms))
    if switched:
        which = (X[:, SWITCH_FEATURE] >= 0).astype(int)
    else:
        which = np.zeros(n, dtype=int)

    z = np.zeros(n)
    for index, mechanism_z in enumerate(log_odds):
        z = np.where(which == index, mechanism_z, z)

    prob_0 = _sigmoid(z)
    y0 = rng.binomial(1, prob_0)
    y = np.column_stack([y0, 1 - y0]).astype(float)

    g = np.zeros((n, num_features))
    for index, features in enumerate(feature_sets):
        g[np.ix_(which == index, features)] = 1.0
    if switched:
        g[:, SWITCH_FEATURE] = 1.0

    return X, y, g


def train_test(name, n=10_000, seed=0, num_features=NUM_FEATURES):
    """Train and test splits drawn independently, as the benchmarks are used."""
    x_train, y_train, _ = generate(name, n=n, seed=seed, num_features=num_features)
    x_test, y_test, g_test = generate(name, n=n, seed=seed + 1, num_features=num_features)
    return x_train, y_train, x_test, y_test, g_test
