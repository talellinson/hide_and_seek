"""End-to-end run on the Syn4 synthetic benchmark.

Syn4 is deliberately instance-wise: feature 10 switches which mechanism generates the
label. Below the switch the label depends on features 0-1; above it, on features 2-5. A
model that reports one global feature ranking cannot be right for both halves, which is the
point of asking for a mask per instance.

Ground truth ``g`` marks, for each row, exactly which features drive that row's label --
so TPR/FDR/F1 below score the masks themselves, not just predictive accuracy.

Run with:  python examples/toy_example.py
"""

import numpy as np

from hide_and_seek import HideAndSeek


def generate_syn4(n=10_000, num_features=11, seed=0):
    """Returns ``(X, y_onehot, g)``; ``g[i, j] = 1`` if feature j drives row i's label."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, num_features))

    # Two competing mechanisms, selected per instance by the sign of feature 10.
    logit_a = np.exp(X[:, 0] * X[:, 1])                        # uses features 0, 1
    logit_b = np.exp(np.sum(X[:, 2:6] ** 2, axis=1) - 4.0)     # uses features 2, 3, 4, 5
    use_b = X[:, 10] >= 0
    logit = np.where(use_b, logit_b, logit_a)

    prob_0 = logit / (1.0 + logit)
    y0 = rng.binomial(1, prob_0)
    y = np.column_stack([y0, 1 - y0]).astype(float)

    g = np.zeros((n, num_features))
    g[~use_b, 0:2] = 1.0
    g[use_b, 2:6] = 1.0
    g[:, 10] = 1.0  # the switch feature always matters
    return X, y, g


def main():
    x_train, y_train, _ = generate_syn4(n=10_000, seed=0)
    x_test, y_test, g_test = generate_syn4(n=10_000, seed=1)

    model = HideAndSeek(
        task="classification",
        lmbda=0.3,               # tuned for this dataset; retune for your own
        n_epochs=500,
        perturbation="draw_marginal",
        seed=0,
    )
    model.fit(x_train, y_train)

    print()
    print(model.summary())

    scores = model.evaluate(x_test, y_test, g=g_test)
    print()
    print("mask quality      TPR {tpr_mean:.1f}%  FDR {fdr_mean:.1f}%  F1 {f1:.1f}%".format(**scores))
    print("prediction        accuracy {accuracy:.4f}  roc_auc {roc_auc:.4f}  pr_auc {pr_auc:.4f}".format(**scores))
    print(f"features kept     {scores['pct_selected']:.4f} of the input")

    # The masks themselves, and where they live.
    print()
    print(f"soft mask         model.mask_          {model.mask_.shape}")
    print(f"binary mask       model.binary_mask_   {model.binary_mask_.shape}")
    print(f"training masks    model.mask_train_    {model.mask_train_.shape}")
    print("global importance model.feature_importances_")
    for j, importance in enumerate(model.feature_importances_):
        relevant = "*" if j < 6 or j == 10 else " "
        print(f"  {relevant} feature {j:>2d}   {importance:.3f}")

    # The selection is per instance: the two halves should disagree about which
    # features matter, which is the whole reason for an instance-wise mask.
    below = model.binary_mask_[x_test[:, 10] < 0].mean(axis=0)
    above = model.binary_mask_[x_test[:, 10] >= 0].mean(axis=0)
    print()
    print("selection rate by half of the switch feature")
    print("  feature          " + "".join(f"{j:>7d}" for j in range(6)))
    print("  x10 <  0 (0,1)   " + "".join(f"{v:>7.2f}" for v in below[:6]))
    print("  x10 >= 0 (2-5)   " + "".join(f"{v:>7.2f}" for v in above[:6]))


if __name__ == "__main__":
    main()
