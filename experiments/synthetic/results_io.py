"""Load a sweep's result files and plot metrics against lambda.

``run_regression.py`` writes one JSON per run; ``load_results`` turns a directory of them
into a dataframe with one row per run. ``plot_metric_vs_lambda`` is the tuning figure: a
metric against lambda with the share of features kept annotated under each point, so the
parsimony cost of a lambda is visible next to what it buys.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

__all__ = ["load_results", "aggregate", "plot_metric_vs_lambda"]

# Columns worth averaging across datasets when choosing lambda.
SUMMARY_COLUMNS = [
    "tpr_mean", "fdr_mean", "f1", "pct_selected",
    "rmse", "mae", "nrmse", "nmae", "r2",
    "accuracy", "roc_auc", "pr_auc",
    "baseline_gap", "shrinkage", "seconds",
]


def load_results(directory, task=None):
    """One row per run. ``task`` filters to 'regression' or 'classification'."""
    directory = Path(directory).expanduser()
    if not directory.is_dir():
        raise FileNotFoundError(f"No results directory at {directory}")

    rows = [json.loads(path.read_text()) for path in sorted(directory.glob("*.json"))]
    if not rows:
        raise FileNotFoundError(f"No result files in {directory}")

    frame = pd.DataFrame(rows)
    if task is not None:
        frame = frame[frame["task"] == task]

    # RMSE and MAE are in target units, and the target's spread varies ~3x across Syn1-Syn6
    # (std 0.99 on Syn1 against 3.14 on Syn3). Averaging the raw errors over datasets is
    # therefore dominated by the widest ones; these normalised versions are comparable.
    if "y_test_std" in frame.columns and frame["y_test_std"].notna().any():
        for raw, normalised in (("rmse", "nrmse"), ("mae", "nmae")):
            if raw in frame.columns:
                frame[normalised] = frame[raw] / frame["y_test_std"]

    return frame.sort_values(["dataset", "seed", "lmbda"]).reset_index(drop=True)


def aggregate(frame, by="lmbda", columns=None):
    """Mean over datasets at each lambda -- the table lambda gets chosen from."""
    columns = columns or [c for c in SUMMARY_COLUMNS if c in frame.columns]
    present = [c for c in columns if frame[c].notna().any()]
    return frame.groupby(by)[present].mean().reset_index()


def plot_metric_vs_lambda(
    agg,
    metric_col,
    ax=None,
    annotate_sig=True,
    is_twin=False,
    sig_col="pct_selected",
    x_col="lmbda",
    label=None,
    color=None,
    figsize=(8, 5),
    x_ticks=(0.0, 1.05, 0.1),
):
    """Plot ``metric_col`` against lambda.

    ``annotate_sig`` writes the share of features kept under each marker.
    ``is_twin=True`` draws onto a right-hand axis sharing ``ax``'s x, for a second metric.
    """
    agg = agg.sort_values(x_col)
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    target = ax.twinx() if is_twin else ax
    color = color or ("tab:orange" if is_twin else "tab:blue")

    target.plot(
        agg[x_col], agg[metric_col],
        marker="o", markersize=5, linewidth=1.6,
        color=color, label=label or metric_col,
    )
    target.set_ylabel(metric_col, color=color)
    target.tick_params(axis="y", labelcolor=color)

    if not is_twin:
        target.set_xlabel("lmbda")
        target.grid(alpha=0.3)
        if x_ticks is not None:
            import numpy as np

            target.set_xticks(np.arange(*x_ticks).round(2))

    if annotate_sig and sig_col in agg.columns:
        span = agg[metric_col].max() - agg[metric_col].min()
        offset = (span or 1.0) * 0.06
        for _, row in agg.iterrows():
            target.annotate(
                f"{row[sig_col] * 100:.0f}%",
                (row[x_col], row[metric_col] - offset),
                ha="center", va="top", fontsize=7, color="grey",
            )

    # One legend for both axes when a twin is in play.
    handles, labels = ax.get_legend_handles_labels()
    if is_twin:
        twin_handles, twin_labels = target.get_legend_handles_labels()
        handles, labels = handles + twin_handles, labels + twin_labels
    if labels:
        ax.legend(handles, labels, loc="best", fontsize=9)
    return target
