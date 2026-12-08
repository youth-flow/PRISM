import numpy as np
import pytest

from prism.graph_dpo.will_ma import (
    complete_edge_design,
    fit_policy_proxy,
    solve_global_design,
    standardize_pca,
)


def test_standardize_pca_is_deterministic_nonwhitened_and_drops_constants():
    rng = np.random.default_rng(4)
    features = rng.normal(size=(3, 4, 6))
    features[..., -1] = 7
    projected, receipt = standardize_pca(features, components=3)
    replay, replay_receipt = standardize_pca(features, components=3)
    np.testing.assert_allclose(projected, replay)
    assert receipt == replay_receipt
    assert projected.shape == (3, 4, 3)
    assert receipt["constant_coordinates_dropped"] == 1
    assert receipt["pca"] == "svd_nonwhitened"


def test_proxy_matches_prompt_centering_and_returns_psd_information():
    features = np.array([
        [[1., 0.], [0., 1.], [-1., 0.]],
        [[0., -1.], [1., 1.], [-1., 1.]],
    ])
    logps = np.array([[-1., -2., -4.], [-3., -1., -2.]])
    result = fit_policy_proxy(features, logps, ridge_alpha=.1)
    np.testing.assert_allclose(result["candidate_probabilities"].sum(axis=1), 1)
    np.testing.assert_allclose(result["information"], result["information"].T)
    assert np.linalg.eigvalsh(result["information"]).min() >= -1e-12


def test_complete_edge_design_uses_prompt_major_lexicographic_pairs():
    features = np.arange(2 * 3 * 2, dtype=float).reshape(2, 3, 2)
    edges, vectors = complete_edge_design(features, beta=.5)
    assert edges.tolist() == [
        [0, 0, 1], [0, 0, 2], [0, 1, 2],
        [1, 0, 1], [1, 0, 2], [1, 1, 2],
    ]
    np.testing.assert_allclose(vectors[0], .5 * (features[0, 0] - features[0, 1]))


def test_global_design_is_simplex_deterministic_and_monotone():
    vectors = np.array([[1., 0.], [0., 1.], [1., 1.], [1., -1.]])
    information = np.array([[2., .2], [.2, 1.]])
    result = solve_global_design(
        vectors, information, design_ridge=.01, max_iter=80, relative_gap=1e-8
    )
    replay = solve_global_design(
        vectors, information, design_ridge=.01, max_iter=80, relative_gap=1e-8
    )
    np.testing.assert_allclose(result["weights"], replay["weights"])
    assert result["weights"].sum() == pytest.approx(1)
    assert np.all(result["weights"] >= 0)
    assert np.all(np.diff(result["objective_history"]) <= 1e-10)
    assert result["objective"] <= result["initial_objective"]
    assert result["float_positive_support"] <= len(vectors)
    assert result["certificate"] == "fresh_original_simplex_frank_wolfe_dual_gap"
    assert result["relative_dual_gap"] <= 1e-8


def test_global_design_excludes_ineligible_edges_and_certifies_original_simplex():
    vectors = np.array([[1., 0.], [0., 1.], [1., 1.], [1., -1.]])
    information = np.array([[2., .2], [.2, 1.]])
    eligible = np.array([True, False, True, True])
    result = solve_global_design(
        vectors,
        information,
        design_ridge=.01,
        max_iter=80,
        relative_gap=1e-8,
        eligible_mask=eligible,
    )
    assert result["weights"][1] == 0
    assert result["float_positive_support"] <= 3
    assert result["relative_dual_gap"] <= 1e-8


@pytest.mark.parametrize("bad", [0, -1, np.nan])
def test_proxy_rejects_invalid_ridge(bad):
    with pytest.raises(ValueError):
        fit_policy_proxy(np.ones((1, 2, 1)), np.zeros((1, 2)), ridge_alpha=bad)
