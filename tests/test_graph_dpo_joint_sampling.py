import numpy as np
import pytest

from prism.graph_dpo.joint_sampling import METHODS, sample_three_arms
from prism.graph_dpo.uniform import uniform_global_design


def fixture(size=7):
    edges, uniform = uniform_global_design(3, 4)
    graph = np.arange(1, 19, dtype=float).reshape(3, 6)
    graph /= graph.sum()
    ma = np.arange(18, 0, -1, dtype=float)
    ma /= ma.sum()
    return sample_three_arms(
        graph, edges, ma, edges, uniform,
        candidates_per_prompt=4, size=size, seed=11,
    ), graph, ma, uniform


def test_three_arms_use_prompt_major_flatten_and_identical_edge_keys():
    result, graph, ma, uniform = fixture()
    receipt = result["joint_receipt"]
    assert result["canonical_edges"].tolist()[:7] == [
        [0, 0, 1], [0, 0, 2], [0, 0, 3], [0, 1, 2], [0, 1, 3],
        [0, 2, 3], [1, 0, 1],
    ]
    np.testing.assert_array_equal(
        result["arms"][METHODS[0]]["probabilities"], graph.reshape(-1, order="C")
    )
    np.testing.assert_array_equal(result["arms"][METHODS[1]]["probabilities"], ma)
    np.testing.assert_array_equal(result["arms"][METHODS[2]]["probabilities"], uniform)
    for method in METHODS:
        arm_receipt = result["arms"][method]["sampling_receipt"]
        assert arm_receipt["common_gumbel_keys_sha256"] == receipt["common_gumbel_keys_sha256"]
        assert arm_receipt["canonical_edge_order_sha256"] == receipt["canonical_edge_order_sha256"]
        indices = result["arms"][method]["edge_indices"]
        assert len(indices) == len(set(indices.tolist())) == 7


def test_rankings_reuse_the_exact_full_edge_gumbel_vector():
    result, graph, ma, uniform = fixture(size=9)
    keys = np.random.default_rng(11).gumbel(size=18)
    distributions = (graph.reshape(-1), ma, uniform)
    for method, weights in zip(METHODS, distributions):
        expected = np.argsort(-(np.log(weights) + keys), kind="stable")[:9]
        np.testing.assert_array_equal(result["arms"][method]["edge_indices"], expected)


def test_zero_support_still_uses_edge_keyed_noise_and_checks_support():
    edges, uniform = uniform_global_design(2, 3)
    graph = np.full((2, 3), 1 / 6)
    ma = np.array([.5, .0, .0, .25, .25, .0])
    result = sample_three_arms(
        graph, edges, ma, edges, uniform,
        candidates_per_prompt=3, size=3, seed=11,
    )
    assert set(result["arms"][METHODS[1]]["edge_indices"]) == {0, 3, 4}
    with pytest.raises(ValueError, match="insufficient positive support"):
        sample_three_arms(
            graph, edges, ma, edges, uniform,
            candidates_per_prompt=3, size=4, seed=11,
        )


def test_rejects_wrong_edge_order_and_nonuniform_control():
    edges, uniform = uniform_global_design(2, 3)
    graph = np.full((2, 3), 1 / 6)
    ma = np.full(6, 1 / 6)
    wrong = edges.copy()
    wrong[[0, 1]] = wrong[[1, 0]]
    with pytest.raises(ValueError, match="prompt-major canonical"):
        sample_three_arms(
            graph, wrong, ma, edges, uniform,
            candidates_per_prompt=3, size=3, seed=11,
        )
    biased = uniform.copy()
    biased[0] += .01
    biased[1] -= .01
    with pytest.raises(ValueError, match="exactly global-uniform"):
        sample_three_arms(
            graph, edges, ma, edges, biased,
            candidates_per_prompt=3, size=3, seed=11,
        )


def test_joint_receipt_is_deterministic_and_changes_with_seed():
    first, *_ = fixture()
    second, *_ = fixture()
    assert first["joint_receipt"] == second["joint_receipt"]
    edges, uniform = uniform_global_design(3, 4)
    graph = np.arange(1, 19, dtype=float).reshape(3, 6)
    graph /= graph.sum()
    ma = graph.reshape(-1)[::-1].copy()
    other = sample_three_arms(
        graph, edges, ma, edges, uniform,
        candidates_per_prompt=4, size=7, seed=12,
    )
    assert first["joint_receipt"]["common_gumbel_keys_sha256"] != other["joint_receipt"]["common_gumbel_keys_sha256"]
    assert first["joint_receipt"]["joint_sha256"] != other["joint_receipt"]["joint_sha256"]
