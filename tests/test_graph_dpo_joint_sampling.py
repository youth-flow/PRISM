import hashlib

import numpy as np
import pytest

from prism.graph_dpo.joint_sampling import (
    METHODS,
    WARMUP_PROTOCOL,
    sample_three_arms,
    sample_uniform_warmup,
)
from prism.graph_dpo.uniform import uniform_global_design


def sizes(ours=7, direct=9):
    return {
        METHODS[0]: ours,
        METHODS[1]: direct,
        METHODS[2]: direct,
    }


def fixture(ours=7, direct=9):
    edges, uniform = uniform_global_design(3, 4)
    graph = np.arange(1, 19, dtype=float).reshape(3, 6)
    graph /= graph.sum()
    ma = np.arange(18, 0, -1, dtype=float)
    ma /= ma.sum()
    return sample_three_arms(
        graph, edges, ma, edges, uniform,
        candidates_per_prompt=4, sizes_by_method=sizes(ours, direct), seed=11,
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
    assert receipt["sizes_by_method"] == sizes()
    for method in METHODS:
        arm_receipt = result["arms"][method]["sampling_receipt"]
        assert arm_receipt["common_gumbel_keys_sha256"] == receipt["common_gumbel_keys_sha256"]
        assert arm_receipt["canonical_edge_order_sha256"] == receipt["canonical_edge_order_sha256"]
        indices = result["arms"][method]["edge_indices"]
        assert len(indices) == len(set(indices.tolist())) == sizes()[method]


def test_rankings_reuse_the_exact_full_edge_gumbel_vector():
    result, graph, ma, uniform = fixture(ours=7, direct=9)
    keys = np.random.default_rng(11).gumbel(size=18)
    distributions = (graph.reshape(-1), ma, uniform)
    for method, weights in zip(METHODS, distributions):
        expected = np.argsort(-(np.log(weights) + keys), kind="stable")[:sizes()[method]]
        np.testing.assert_array_equal(result["arms"][method]["edge_indices"], expected)


def test_zero_support_still_uses_edge_keyed_noise_and_checks_support():
    edges, uniform = uniform_global_design(2, 3)
    graph = np.full((2, 3), 1 / 6)
    ma = np.array([.5, .0, .0, .25, .25, .0])
    result = sample_three_arms(
        graph, edges, ma, edges, uniform,
        candidates_per_prompt=3,
        sizes_by_method=sizes(ours=3, direct=3), seed=11,
    )
    assert set(result["arms"][METHODS[1]]["edge_indices"]) == {0, 3, 4}
    with pytest.raises(ValueError, match="insufficient positive support"):
        sample_three_arms(
            graph, edges, ma, edges, uniform,
            candidates_per_prompt=3,
            sizes_by_method=sizes(ours=3, direct=4), seed=11,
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
            candidates_per_prompt=3,
            sizes_by_method=sizes(ours=3, direct=4), seed=11,
        )
    biased = uniform.copy()
    biased[0] += .01
    biased[1] -= .01
    with pytest.raises(ValueError, match="exactly global-uniform"):
        sample_three_arms(
            graph, edges, ma, edges, biased,
            candidates_per_prompt=3,
            sizes_by_method=sizes(ours=3, direct=4), seed=11,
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
        candidates_per_prompt=4, sizes_by_method=sizes(), seed=12,
    )
    assert first["joint_receipt"]["common_gumbel_keys_sha256"] != other["joint_receipt"]["common_gumbel_keys_sha256"]
    assert first["joint_receipt"]["joint_sha256"] != other["joint_receipt"]["joint_sha256"]


def test_warmup_selects_one_uniform_edge_per_prompt_on_an_independent_stream():
    result = sample_uniform_warmup(8, 6, seed=11)
    replay = sample_uniform_warmup(8, 6, seed=11)
    assert result["sampling_receipt"] == replay["sampling_receipt"]
    assert result["sampling_receipt"]["protocol"] == WARMUP_PROTOCOL
    assert result["sampling_receipt"]["returned_to_main_pool"] is True
    assert result["edges"].shape == (8, 3)
    np.testing.assert_array_equal(result["edges"][:, 0], np.arange(8))
    assert len(set(result["edge_indices"].tolist())) == 8
    main_keys = np.random.default_rng(11).gumbel(size=8 * 15)
    assert result["sampling_receipt"]["domain_separated_gumbel_keys_sha256"] != hashlib.sha256(
        main_keys.astype("<f8").tobytes()
    ).hexdigest()


def test_per_method_sizes_are_required_in_frozen_order():
    edges, uniform = uniform_global_design(2, 3)
    graph = np.full((2, 3), 1 / 6)
    with pytest.raises(ValueError, match="frozen method order"):
        sample_three_arms(
            graph, edges, uniform, edges, uniform,
            candidates_per_prompt=3,
            sizes_by_method={METHODS[1]: 4, METHODS[0]: 3, METHODS[2]: 4},
            seed=11,
        )
