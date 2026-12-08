import numpy as np
import pytest

from prism.graph_dpo.uniform import sample_uniform_global, uniform_global_design
from prism.weighted_sampling import weighted_without_replacement


def test_frozen_pool_has_15360_globally_uniform_edges():
    edges, probabilities = uniform_global_design(1024, 6)
    assert edges.shape == (15360, 3)
    assert edges[0].tolist() == [0, 0, 1]
    assert edges[14].tolist() == [0, 4, 5]
    assert edges[15].tolist() == [1, 0, 1]
    assert edges[-1].tolist() == [1023, 4, 5]
    np.testing.assert_allclose(probabilities, 1 / 15360)
    assert probabilities.sum() == pytest.approx(1)


def test_uniform_control_uses_exact_shared_gumbel_ranking():
    sample = sample_uniform_global(8, 6, size=32, seed=11)
    direct = weighted_without_replacement(sample["probabilities"], 32, 11)
    assert sample["edge_indices"].tolist() == direct["ordered_indices"]
    assert len(set(sample["edge_indices"].tolist())) == 32
    assert sample["sampling_receipt"]["protocol"] == "weighted_without_replacement_gumbel_v1"


@pytest.mark.parametrize("prompt_count,candidates", [(0, 6), (1, 1), (True, 6)])
def test_uniform_design_rejects_invalid_dimensions(prompt_count, candidates):
    with pytest.raises(ValueError):
        uniform_global_design(prompt_count, candidates)
