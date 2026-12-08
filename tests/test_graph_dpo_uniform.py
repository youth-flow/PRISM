import numpy as np
import pytest

from prism.graph_dpo.uniform import sample_uniform_global, uniform_global_design


def test_frozen_pool_has_15360_globally_uniform_edges():
    edges, probabilities = uniform_global_design(1024, 6)
    assert edges.shape == (15360, 3)
    assert edges[0].tolist() == [0, 0, 1]
    assert edges[14].tolist() == [0, 4, 5]
    assert edges[15].tolist() == [1, 0, 1]
    assert edges[-1].tolist() == [1023, 4, 5]
    np.testing.assert_allclose(probabilities, 1 / 15360)
    assert probabilities.sum() == pytest.approx(1)


def test_uniform_control_uses_exact_iid_inverse_cdf_draws():
    sample = sample_uniform_global(8, 6, size=32, seed=11)
    draws = np.random.default_rng(11).random(32)
    expected = np.searchsorted(
        np.arange(1, 121, dtype=float) / 120, draws, side="right",
    )
    np.testing.assert_array_equal(sample["edge_indices"], expected)
    assert sample["sampling_receipt"]["protocol"] == "weighted_with_replacement_inverse_cdf_v1"
    assert sample["sampling_receipt"]["with_replacement"] is True


def test_uniform_control_assigns_zero_to_ineligible_edges():
    eligible = np.array([[False, True, True], [True, False, True]])
    edges, probabilities = uniform_global_design(2, 3, eligible)
    assert edges.shape == (6, 3)
    np.testing.assert_array_equal(probabilities == 0, ~eligible.reshape(-1))
    np.testing.assert_allclose(probabilities[probabilities > 0], 0.25)


@pytest.mark.parametrize("prompt_count,candidates", [(0, 6), (1, 1), (True, 6)])
def test_uniform_design_rejects_invalid_dimensions(prompt_count, candidates):
    with pytest.raises(ValueError):
        uniform_global_design(prompt_count, candidates)
