"""End-to-end run on any of the Syn1-Syn6 synthetic benchmarks.

Syn4-Syn6 are deliberately instance-wise: feature 10 switches which mechanism generates the
label, so *which* features matter changes from row to row. A model that reports one global
feature ranking cannot be right for both halves, which is the point of asking for a mask
per instance. Syn1-Syn3 use a single mechanism throughout.

Ground truth ``g`` marks, for each row, exactly which features drive that row's label --
so TPR/FDR/F1 below score the masks themselves, not just predictive accuracy.

Run with:  python examples/toy_example.py [--dataset Syn4] [--feature-selection global]
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np

from hide_and_seek import HideAndSeek

# The generator lives under experiments/, which is not an importable package.
_GENERATOR_PATH = (
    Path(__file__).resolve().parent.parent / "experiments" / "synthetic" / "data_generation_hs.py"
)
_spec = importlib.util.spec_from_file_location("data_generation_hs", _GENERATOR_PATH)
data_generation_hs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(data_generation_hs)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Syn4", choices=data_generation_hs.DATASETS)
    parser.add_argument("--n", type=int, default=10_000, help="rows per split")
    parser.add_argument("--seed", type=int, default=0, help="data and model seed")
    parser.add_argument("--lmbda", type=float, default=0.3, help="mask penalty weight")
    parser.add_argument(
        "--feature-selection",
        default="instancewise",
        choices=("instancewise", "global"),
        help="a mask per instance, or one mask for the whole dataset",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    switch = data_generation_hs.SWITCH_FEATURE

    x_train, y_train, x_test, y_test, g_test = data_generation_hs.train_test(
        args.dataset, n=args.n, seed=args.seed, out="Y"
    )

    model = HideAndSeek(
        task="classification",
        feature_selection=args.feature_selection,
        lmbda=args.lmbda,          # tuned for these datasets; retune for your own
        n_epochs=500,
        perturbation="draw_marginal",
        seed=args.seed,
    )
    model.fit(x_train, y_train)

    print()
    print(f"dataset           {args.dataset}")
    print(f"selection         {args.feature_selection}")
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
    ever_relevant = g_test.max(axis=0)  # which features drive *any* row's label
    for j, importance in enumerate(model.feature_importances_):
        relevant = "*" if ever_relevant[j] else " "
        print(f"  {relevant} feature {j:>2d}   {importance:.3f}")

    # For the switched datasets the selection is per instance: the two halves should
    # disagree about which features matter, which is the whole reason for a mask per row.
    # A global run prints the same numbers for both halves -- one mask cannot say two things,
    # which is the ceiling rather than a bug.
    below_rows = x_test[:, switch] < 0
    above_rows = ~below_rows
    switched = not np.array_equal(g_test[below_rows].max(axis=0), g_test[above_rows].max(axis=0))
    if switched:
        columns = [j for j in np.flatnonzero(ever_relevant) if j != switch]
        below = model.binary_mask_[below_rows].mean(axis=0)
        above = model.binary_mask_[above_rows].mean(axis=0)
        below_truth = "".join(f"{int(j in np.flatnonzero(g_test[below_rows].max(axis=0))):>7d}" for j in columns)
        above_truth = "".join(f"{int(j in np.flatnonzero(g_test[above_rows].max(axis=0))):>7d}" for j in columns)
        print()
        print(f"selection rate by half of the switch feature (x{switch})")
        print("  feature          " + "".join(f"{j:>7d}" for j in columns))
        print(f"  x{switch} <  0 selected " + "".join(f"{below[j]:>7.2f}" for j in columns))
        print("     ground truth  " + below_truth)
        print(f"  x{switch} >= 0 selected " + "".join(f"{above[j]:>7.2f}" for j in columns))
        print("     ground truth  " + above_truth)


if __name__ == "__main__":
    main()
