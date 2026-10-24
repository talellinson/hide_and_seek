"""Characterisation test: Syn1-Syn6 must reproduce recorded TPR/FDR exactly.

This is the safety net for refactoring. A change meant to be behaviour-preserving should
leave every number here untouched; if one moves, the change was not as neutral as it looked.

The masks are thresholded at 0.5, so the metrics are a discrete function of the trained
model: either the binary masks come out identical and the scores match to full float64
precision, or a row flipped and the scores move in the third decimal or sooner. The 1e-8
tolerance sits in the empty gap between those two outcomes.

Baselines are keyed by the GPU model they were recorded on (`torch.cuda.get_device_name`): the
same seed gives the same model on another card of the same model, but not on a different model
(an L4, an L40 and a Blackwell RTX PRO 6000 differ). Record one on each GPU model you test on::

    python tests/record_syn_baseline.py

Intentional behaviour changes mean re-recording on every GPU model, and the diff on the JSON is
the record of what moved. `syn_seed_spread.py` shows how far the numbers move across seeds,
which is the yardstick for a difference between GPU models.
"""

import json
import pathlib

import pytest
import torch

from hide_and_seek import HideAndSeek
from synthetic import DATASETS, train_test

BASELINE_PATH = pathlib.Path(__file__).parent / "baselines" / "syn_metrics.json"

# Changing any of this invalidates every recorded number, so the baseline stores a copy and
# the test refuses to compare against a baseline recorded under a different configuration.
RUN_CONFIG = {
    "n": 10_000,
    "data_seed": 0,
    "task": "classification",
    "lmbda": 0.3,
    "n_epochs": 500,
    "perturbation": "draw_marginal",
    "model_seed": 0,
    "scale_x": True,
}

TRACKED_METRICS = ("tpr_mean", "fdr_mean", "f1", "pct_selected", "accuracy", "roc_auc")
TOLERANCE = 1e-8


def gpu_name(device):
    """The baseline key for a device: its GPU model."""
    return torch.cuda.get_device_name(torch.device(device))


def run_benchmark(dataset, device, config=RUN_CONFIG):
    """Fit one benchmark and return the tracked metrics."""
    x_train, y_train, x_test, y_test, g_test = train_test(
        dataset, n=config["n"], seed=config["data_seed"]
    )
    model = HideAndSeek(
        task=config["task"],
        lmbda=config["lmbda"],
        n_epochs=config["n_epochs"],
        perturbation=config["perturbation"],
        scale_x=config["scale_x"],
        seed=config["model_seed"],
        device=device,
        verbose=False,
    ).fit(x_train, y_train)
    scores = model.evaluate(x_test, y_test, g=g_test)
    return {name: float(scores[name]) for name in TRACKED_METRICS}


def format_table(results):
    """A TPR/FDR/F1 table, as printed by the recorder and on failure."""
    header = f"{'dataset':<9}{'TPR %':>10}{'FDR %':>10}{'F1 %':>10}{'kept':>9}{'roc_auc':>10}"
    lines = [header, "-" * len(header)]
    for dataset in DATASETS:
        if dataset not in results:
            continue
        row = results[dataset]
        lines.append(
            f"{dataset:<9}{row['tpr_mean']:>10.4f}{row['fdr_mean']:>10.4f}"
            f"{row['f1']:>10.4f}{row['pct_selected']:>9.4f}{row['roc_auc']:>10.4f}"
        )
    return "\n".join(lines)


@pytest.fixture(scope="session")
def baseline():
    if not BASELINE_PATH.exists():
        pytest.skip(
            f"No baseline at {BASELINE_PATH}. Record one with "
            "`python tests/record_syn_baseline.py`."
        )
    return json.loads(BASELINE_PATH.read_text())


@pytest.fixture(scope="session")
def expected(baseline, device):
    if baseline["config"] != RUN_CONFIG:
        pytest.fail(
            "RUN_CONFIG no longer matches the baseline it was recorded under, so the "
            "recorded numbers mean nothing.\n"
            f"  baseline: {baseline['config']}\n"
            f"  current : {RUN_CONFIG}\n"
            "Re-record with `python tests/record_syn_baseline.py`."
        )
    gpu = gpu_name(device)
    if gpu not in baseline["devices"]:
        pytest.skip(
            f"No baseline recorded for this GPU, {gpu!r} (have: "
            f"{sorted(baseline['devices'])}). Record one with "
            f"`python tests/record_syn_baseline.py --device {device}`."
        )
    return baseline["devices"][gpu]["results"]


@pytest.fixture(scope="session")
def measured(expected, device):
    """Run all six benchmarks once for the whole module."""
    return {dataset: run_benchmark(dataset, device) for dataset in DATASETS}


@pytest.mark.slow
@pytest.mark.parametrize("dataset", DATASETS)
def test_metrics_match_the_recorded_baseline(dataset, measured, expected):
    if dataset not in expected:
        pytest.fail(
            f"{dataset} has no recorded baseline. Re-record with "
            "`python tests/record_syn_baseline.py`."
        )

    actual, want = measured[dataset], expected[dataset]
    drifted = {
        name: (want[name], actual[name])
        for name in TRACKED_METRICS
        if abs(actual[name] - want[name]) > TOLERANCE
    }

    if drifted:
        detail = "\n".join(
            f"    {name:<14} baseline {old!r}  now {new!r}  (delta {new - old:+.3e})"
            for name, (old, new) in drifted.items()
        )
        pytest.fail(
            f"{dataset} no longer reproduces its recorded results:\n{detail}\n\n"
            f"Current run:\n{format_table(measured)}\n\n"
            "If this change was intentional, re-record with "
            "`python tests/record_syn_baseline.py`."
        )


@pytest.mark.slow
def test_switched_datasets_stay_in_a_sensible_range(measured):
    """A loose floor, so re-recording a badly broken baseline still trips something.

    The exact comparison above pins every digit, but it is only as good as whatever was last
    recorded. These bounds are deliberately wide -- Syn6 (the hardest pairing, sums of squares
    against the sinusoid) lands near 89% or near 97-99% TPR depending on the seed and the GPU
    model (seed 0: 89% on an L4, 97% on an L40 or Blackwell); the others sit near 98%.
    """
    for dataset in ("Syn4", "Syn5", "Syn6"):
        assert measured[dataset]["tpr_mean"] > 85.0, dataset
        assert measured[dataset]["fdr_mean"] < 15.0, dataset
