import numpy as np
import pytest
import torch

from hide_and_seek.perturbations import (
    ConditionalRFPerturber,
    MarginalPerturber,
    make_perturber,
)

PERTURBERS = ["draw_marginal", "conditional_rf"]


def to_np(tensor):
    return tensor.detach().cpu().numpy()


@pytest.fixture
def reference(device):
    """Training bank with a strong dependence between columns 0 and 1."""
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=400)
    x0 = x1 + 0.1 * rng.normal(size=400)
    rest = rng.normal(size=(400, 3))
    return torch.tensor(np.column_stack([x0, x1, rest]), dtype=torch.float32, device=device)


@pytest.mark.parametrize("method", PERTURBERS)
def test_emits_only_values_from_the_training_bank(method, reference):
    """The contract: draws come from the fitted reference, never from the query batch."""
    perturber = make_perturber(method, seed=0).fit(reference)

    query = torch.full_like(reference[:50], 999.0)
    out = to_np(perturber.sample(query))

    ref = to_np(reference)
    for j in range(ref.shape[1]):
        assert np.isin(out[:, j], ref[:, j]).all()
    assert not np.isin(999.0, out)


@pytest.mark.parametrize("method", PERTURBERS)
def test_handles_a_single_instance(method, reference):
    """Explaining one row has to work -- it has no marginal of its own to draw from."""
    perturber = make_perturber(method, seed=0).fit(reference)
    out = perturber.sample(reference[:1])
    assert out.shape == (1, reference.shape[1])
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("method", PERTURBERS)
@pytest.mark.parametrize("n_query", [1, 7, 400, 900])
def test_row_count_follows_the_query_not_the_reference(method, n_query, reference):
    perturber = make_perturber(method, seed=0).fit(reference)
    idx = torch.randint(0, len(reference), (n_query,), device=reference.device)
    assert perturber.sample(reference[idx]).shape == (n_query, reference.shape[1])


@pytest.mark.parametrize("method", PERTURBERS)
def test_output_matches_the_query_device_and_dtype(method, reference):
    perturber = make_perturber(method, seed=0).fit(reference)
    out = perturber.sample(reference[:20])
    assert out.device == reference.device
    assert out.dtype == reference.dtype


@pytest.mark.parametrize("method", PERTURBERS)
def test_reproducible_under_a_fixed_seed(method, reference):
    a = make_perturber(method, seed=7).fit(reference).sample(reference[:100])
    b = make_perturber(method, seed=7).fit(reference).sample(reference[:100])
    assert torch.equal(a, b)


@pytest.mark.parametrize("method", PERTURBERS)
def test_leaves_global_rng_untouched(method, reference, device):
    perturber = make_perturber(method, seed=3).fit(reference)

    torch.manual_seed(123)
    expected = torch.randn(4, device=device)

    torch.manual_seed(123)
    perturber.sample(reference[:20])
    actual = torch.randn(4, device=device)

    assert torch.equal(expected, actual)


@pytest.mark.parametrize("method", PERTURBERS)
def test_explicit_seed_gives_a_repeatable_one_off_draw(method, reference):
    perturber = make_perturber(method, seed=0).fit(reference)
    query = reference[:40]

    first = perturber.sample(query, seed=99)
    perturber.sample(query)  # advance the perturber's own stream in between
    assert torch.equal(first, perturber.sample(query, seed=99))


def test_explicit_seed_does_not_disturb_the_running_stream(reference):
    unseeded = MarginalPerturber(seed=5).fit(reference)
    interrupted = MarginalPerturber(seed=5).fit(reference)

    expected = [unseeded.sample(reference[:10]) for _ in range(2)]
    actual = [interrupted.sample(reference[:10])]
    interrupted.sample(reference[:10], seed=1234)
    actual.append(interrupted.sample(reference[:10]))

    assert all(torch.equal(a, b) for a, b in zip(expected, actual))


def test_reset_replays_the_draw_sequence(reference):
    perturber = MarginalPerturber(seed=11).fit(reference)
    first = perturber.sample(reference[:30])
    perturber.reset()
    assert torch.equal(first, perturber.sample(reference[:30]))


def test_marginal_destroys_dependence_between_columns(reference):
    out = to_np(MarginalPerturber(seed=0).fit(reference).sample(reference))
    ref = to_np(reference)
    # Columns 0 and 1 are near-identical in the reference; independent draws break that.
    assert abs(np.corrcoef(out[:, 0], out[:, 1])[0, 1]) < 0.15
    assert np.corrcoef(ref[:, 0], ref[:, 1])[0, 1] > 0.9


def test_conditional_rf_keeps_the_structure_a_marginal_draw_loses(reference):
    """A conditional draw for column 0 should still track column 1."""
    ref = to_np(reference)
    conditional = ConditionalRFPerturber(seed=0, min_samples_leaf=10).fit(reference)
    marginal = MarginalPerturber(seed=0).fit(reference)

    cond_corr = abs(np.corrcoef(to_np(conditional.sample(reference))[:, 0], ref[:, 1])[0, 1])
    marg_corr = abs(np.corrcoef(to_np(marginal.sample(reference))[:, 0], ref[:, 1])[0, 1])

    assert cond_corr > 0.7
    assert marg_corr < 0.15


def test_conditional_rf_conditions_on_the_query_rows(reference):
    """Conditioning must follow the rows being explained, not random reference rows."""
    perturber = ConditionalRFPerturber(seed=0, min_samples_leaf=10).fit(reference)

    # Query rows sorted by column 1; the draws for column 0 should inherit that ordering.
    query = reference[torch.argsort(reference[:, 1])]
    drawn = to_np(perturber.sample(query))[:, 0]

    assert np.corrcoef(drawn, to_np(query)[:, 1])[0, 1] > 0.7


@pytest.mark.parametrize("method", PERTURBERS)
def test_errors_before_fit_and_on_wrong_width(method, reference):
    perturber = make_perturber(method, seed=0)
    with pytest.raises(RuntimeError, match="not fitted"):
        perturber.sample(reference)

    perturber.fit(reference)
    with pytest.raises(ValueError, match="features"):
        perturber.sample(reference[:, :2])


def test_conditional_rf_rejects_too_few_rows(device):
    small = torch.randn(10, 3, device=device)
    with pytest.raises(ValueError, match="min_samples_leaf"):
        ConditionalRFPerturber(seed=0, min_samples_leaf=30).fit(small)


def test_unknown_method_names_are_rejected():
    with pytest.raises(ValueError, match="Unknown perturbation method"):
        make_perturber("knock_off")


def test_accepts_numpy_and_an_existing_instance(reference):
    perturber = MarginalPerturber(seed=0).fit(to_np(reference))
    assert perturber.n_reference_ == 400
    assert perturber.n_features_ == 5
    assert make_perturber(perturber) is perturber
