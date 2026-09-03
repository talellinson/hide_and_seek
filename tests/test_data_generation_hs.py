"""The ported generator matches the original it came from, and fixes its overflow.

The fidelity test is the one that matters: it pins ``data_generation_hs`` against the
AISTATS_2026 ``Data_Generation.py`` it was ported from, so the log-odds refactor can be
shown to have changed no data. It is the only place that passes a ``RandomState`` -- the
generator's own default, and everything the experiments run, use ``default_rng``.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from synthetic import data_generation_hs as dg

FROZEN_PATH = Path(
    "/home/tyellins/projects/causal_flow/event_causality/AISTATS_2026/utils/Data_Generation.py"
)
SEEDS = (0, 1, 2)
N = 10_000


@pytest.fixture(scope="module")
def frozen():
    """The generator this file was ported from, loaded by path."""
    if not FROZEN_PATH.exists():
        pytest.skip(f"The original generator is not available at {FROZEN_PATH}.")
    spec = importlib.util.spec_from_file_location("frozen_data_generation", FROZEN_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("dataset", dg.DATASETS)
@pytest.mark.parametrize("seed", SEEDS)
def test_matches_the_original_it_was_ported_from(frozen, dataset, seed):
    """Same X, y and g as the AISTATS_2026 generator, given the RNG it used."""
    x, y, g = dg.generate_data(
        n=N, data_type=dataset, seed=seed, out="Y", rng=np.random.RandomState(seed)
    )
    x_expected, y_expected, g_expected = frozen.generate_data(
        n=N, data_type=dataset, seed=seed, out="Y", num_features=dg.NUM_FEATURES
    )

    assert np.array_equal(x, x_expected)
    assert np.array_equal(y, y_expected)
    assert np.array_equal(g, g_expected)


@pytest.mark.parametrize("dataset", ("Syn3", "Syn5", "Syn6"))
def test_extreme_features_no_longer_overflow_to_nan(dataset):
    """The original's exp(f(x)) overflowed here, taking prob_0 to nan with it."""
    # Syn3's exp(-x9) term is the one that blows up; the switch feature picks the branch.
    x = np.zeros((3, dg.NUM_FEATURES))
    x[:, 9] = [-6.0, -7.0, -8.0]
    x[:, dg.SWITCH_FEATURE] = 1.0  # send Syn5/Syn6 down their Syn3 branch

    _, prob_y, _, logit = dg.Label_Generation(x, dataset, np.random.default_rng(0))

    assert np.all(np.isfinite(logit))
    assert np.all(np.isfinite(prob_y))
    assert np.all(prob_y >= 0.0) and np.all(prob_y <= 1.0)


@pytest.mark.parametrize("dataset", dg.DATASETS)
def test_logit_output_is_the_log_odds(dataset):
    """out='Logit' is the quantity with prob_0 = sigmoid(logit) -- the regression target."""
    _, logit, _ = dg.generate_data(n=N, data_type=dataset, seed=0, out="Logit")
    _, prob, _ = dg.generate_data(n=N, data_type=dataset, seed=0, out="Prob")

    assert logit.shape == (N,)
    assert np.all(np.isfinite(logit))
    assert np.allclose(1.0 / (1.0 + np.exp(-logit)), prob[:, 0])


@pytest.mark.parametrize("dataset", dg.DATASETS)
def test_ground_truth_marks_the_features_that_drive_each_row(dataset):
    _, _, g = dg.generate_data(n=N, data_type=dataset, seed=0, out="Y")
    row_sums = g.sum(axis=1)

    expected = {"Syn1": {2}, "Syn2": {4}, "Syn3": {4}}.get(dataset)
    if expected is not None:
        assert set(np.unique(row_sums)) == expected
        assert g[:, dg.SWITCH_FEATURE].sum() == 0  # no switch, so feature 10 is noise
    else:
        # A switched dataset: one branch's features plus the switch feature itself.
        sizes = {"Syn4": {2, 4}, "Syn5": {2, 4}, "Syn6": {4, 4}}[dataset]
        assert set(np.unique(row_sums)) == {size + 1 for size in sizes}
        assert np.all(g[:, dg.SWITCH_FEATURE] == 1.0)


@pytest.mark.parametrize("dataset", dg.DATASETS)
def test_default_rng_is_reproducible_and_seed_dependent(dataset):
    x, y, g = dg.generate_data(n=1_000, data_type=dataset, seed=0, out="Y")
    x_again, y_again, g_again = dg.generate_data(n=1_000, data_type=dataset, seed=0, out="Y")
    x_other, _, _ = dg.generate_data(n=1_000, data_type=dataset, seed=1, out="Y")

    assert np.array_equal(x, x_again) and np.array_equal(y, y_again) and np.array_equal(g, g_again)
    assert not np.array_equal(x, x_other)


def test_unknown_arguments_are_rejected():
    with pytest.raises(ValueError, match="out"):
        dg.generate_data(n=10, data_type="Syn1", out="Probability")
    with pytest.raises(ValueError, match="Unknown data_type"):
        dg.generate_data(n=10, data_type="Syn7")
