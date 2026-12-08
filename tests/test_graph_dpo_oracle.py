import numpy as np
import pytest
from itertools import combinations

from prism.graph_dpo.graph_oracle import (
    allocate_prompt_mass,
    implicit_dpo_utilities,
    solve_fixed_pool_graph_design,
    solve_prompt_graph,
)


def test_implicit_dpo_utilities_apply_beta_exactly_once():
    pilot = np.array([[-2.0, -3.0, -5.0], [-1.5, -2.5, -4.0]])
    reference = np.array([[-2.5, -2.0, -6.0], [-1.0, -3.5, -3.0]])
    utility = implicit_dpo_utilities(pilot, reference, beta=0.1)
    np.testing.assert_allclose(utility, 0.1 * (pilot - reference))

    solved = solve_fixed_pool_graph_design(
        utility, beta=0.1, max_iter=50, relative_gap=1e-5,
    )
    expected_probabilities = np.exp(pilot - reference)
    expected_probabilities /= expected_probabilities.sum(axis=1, keepdims=True)
    for actual, expected in zip(solved["local"], expected_probabilities):
        np.testing.assert_allclose(actual["candidate_probabilities"], expected)


@pytest.mark.parametrize("beta", [0, -0.1, np.nan])
def test_implicit_dpo_utilities_reject_invalid_beta(beta):
    with pytest.raises(ValueError):
        implicit_dpo_utilities(np.zeros((1, 2)), np.zeros((1, 2)), beta=beta)


def test_uniform_pilot_utilities_give_uniform_complete_graph_design():
    result = solve_prompt_graph(
        np.zeros(4), beta=0.1, prompt_count=3, max_iter=10,
        relative_gap=1e-10,
    )
    np.testing.assert_allclose(result["candidate_probabilities"], 0.25)
    np.testing.assert_allclose(result["preference_curvature"], 0.25)
    np.testing.assert_allclose(result["conditional_edge_distribution"], 1 / 6)
    assert result["converged"]
    assert result["algebraic_connectivity"] > 0


def test_reduced_solver_objective_equals_full_laplacian_pseudoinverse_trace():
    result = solve_prompt_graph(
        np.array([-0.4, -0.1, 0.2, 0.7]), beta=0.3, prompt_count=5,
        max_iter=1500, relative_gap=2e-5,
    )
    pairs = np.asarray(list(combinations(range(4), 2)))
    incidence = np.zeros((len(pairs), 4))
    incidence[np.arange(len(pairs)), pairs[:, 0]] = 1
    incidence[np.arange(len(pairs)), pairs[:, 1]] = -1
    policy = incidence.T @ (result["policy_edge_weights"][:, None] * incidence)
    preference = incidence.T @ (
        (result["conditional_edge_distribution"] * result["preference_curvature"])[:, None]
        * incidence
    )
    full_value = np.trace(policy @ np.linalg.pinv(preference, hermitian=True))
    np.testing.assert_allclose(result["objective"], full_value, rtol=1e-9, atol=1e-11)


def test_square_root_prompt_allocation_identity_and_nonuniform_mass():
    objectives = np.array([1.0, 4.0, 9.0])
    alpha, value = allocate_prompt_mass(objectives)
    np.testing.assert_allclose(alpha, [1 / 6, 2 / 6, 3 / 6])
    np.testing.assert_allclose(value, 36.0)
    np.testing.assert_allclose(np.sum(objectives / alpha), value)


def test_global_design_is_local_shapes_plus_square_root_layer_without_pilot_offset():
    utilities = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [-0.2, 0.0, 0.1, 0.35],
        [-0.4, -0.1, 0.25, 0.5],
    ])
    result = solve_fixed_pool_graph_design(
        utilities, beta=0.5, max_iter=2000, relative_gap=2e-5,
    )
    assert result["pilot_information_offset"] is None
    assert result["global_edge_distribution"].shape == (3, 6)
    np.testing.assert_allclose(result["global_edge_distribution"].sum(), 1.0)
    np.testing.assert_allclose(
        result["global_edge_distribution"].sum(axis=1),
        result["prompt_distribution"],
    )
    assert all(item["algebraic_connectivity"] > 1e-12 for item in result["local"])
    assert all(item["converged"] for item in result["local"])
    expected = np.sqrt(result["local_objectives"])
    expected /= expected.sum()
    np.testing.assert_allclose(result["prompt_distribution"], expected)


def test_graph_design_uses_only_eligible_fisher_edges_but_keeps_full_target():
    eligible = np.array([True, False, True, True, True, True])
    result = solve_prompt_graph(
        np.array([-0.4, -0.1, 0.2, 0.7]),
        beta=0.3,
        prompt_count=5,
        max_iter=1500,
        relative_gap=2e-5,
        eligible_edges=eligible,
    )
    assert result["conditional_edge_distribution"][1] == 0
    assert result["policy_edge_weights"][1] > 0
    assert result["converged"]
    assert result["algebraic_connectivity"] > 0
