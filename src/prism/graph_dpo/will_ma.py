"""Explicit log-linear/PCA implementation of the Han--Goyal--Ma v2 proxy.

The paper does not publish code or fully specify preprocessing and
Frank--Wolfe details.  This module therefore makes every otherwise-implicit
choice explicit and deterministic.  For the frozen three-arm experiment its
``features`` and ``sequence_logps`` are forward outputs of the pinned start
policy.  This direct baseline never sees ours' warmup pilot.  The module
performs no model forward pass and does not read preference labels.
"""
from itertools import combinations

import numpy as np


def standardize_pca(features, components=128, epsilon=1e-12):
    """Standardize candidate features and apply non-whitened PCA.

    Args:
        features: ``(M, k, d)`` last-token hidden representations.
        components: requested output dimension, capped by matrix rank bounds.

    Returns:
        Projected features and a JSON-safe preprocessing receipt.
    """
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 3 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("features must be a nonempty finite (M,k,d) tensor")
    if type(components) is not int or components < 1:
        raise ValueError("components must be a positive integer")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite")
    flat = x.reshape(-1, x.shape[-1])
    mean = flat.mean(axis=0)
    scale = flat.std(axis=0)
    active = scale > epsilon
    if not np.any(active):
        raise ValueError("all feature coordinates are constant")
    z = (flat[:, active] - mean[active]) / scale[active]
    _, singular_values, vt = np.linalg.svd(z, full_matrices=False)
    dimension = min(components, vt.shape[0])
    basis = vt[:dimension].T
    projected = (z @ basis).reshape(x.shape[0], x.shape[1], dimension)
    receipt = {
        "standardization": "pool_coordinate_mean_std_ddof0",
        "constant_coordinates_dropped": int((~active).sum()),
        "pca": "svd_nonwhitened",
        "requested_components": components,
        "output_components": dimension,
        "leading_singular_values": singular_values[:dimension].tolist(),
    }
    return projected, receipt


def fit_policy_proxy(features, sequence_logps, ridge_alpha=1e-3):
    """Fit the prompt-centered start-policy log-probability ridge proxy.

    The input features are expected to have already gone through the frozen
    standardize/PCA transform.  ``ridge_alpha`` is explicit because Appendix F
    denotes it by alpha but does not report its numerical value.
    """
    phi = np.asarray(features, dtype=np.float64)
    logps = np.asarray(sequence_logps, dtype=np.float64)
    if phi.ndim != 3 or min(phi.shape) < 1 or not np.isfinite(phi).all():
        raise ValueError("features must be a nonempty finite (M,k,d) tensor")
    if logps.shape != phi.shape[:2] or not np.isfinite(logps).all():
        raise ValueError("sequence_logps must be finite with shape (M,k)")
    if not np.isfinite(ridge_alpha) or ridge_alpha <= 0:
        raise ValueError("ridge_alpha must be positive and finite")

    x = phi.reshape(-1, phi.shape[-1])
    target = (logps - logps.mean(axis=1, keepdims=True)).reshape(-1)
    gram = x.T @ x + ridge_alpha * np.eye(x.shape[1], dtype=np.float64)
    theta = np.linalg.solve(gram, x.T @ target)
    logits = np.einsum("mkd,d->mk", phi, theta, optimize=True)
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=1, keepdims=True)

    means = np.einsum("mk,mkd->md", probabilities, phi, optimize=True)
    centered = phi - means[:, None, :]
    information = np.einsum(
        "mk,mkd,mke->de", probabilities, centered, centered, optimize=True
    ) / phi.shape[0]
    information = (information + information.T) / 2
    return {
        "theta": theta,
        "candidate_probabilities": probabilities,
        "information": information,
        "ridge_alpha": float(ridge_alpha),
    }


def complete_edge_design(features, beta=0.1):
    """Return prompt-major complete-graph edges and beta-scaled differences."""
    phi = np.asarray(features, dtype=np.float64)
    if phi.ndim != 3 or min(phi.shape) < 1 or not np.isfinite(phi).all():
        raise ValueError("features must be a nonempty finite (M,k,d) tensor")
    if phi.shape[1] < 2:
        raise ValueError("each prompt needs at least two candidates")
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive and finite")
    pairs = list(combinations(range(phi.shape[1]), 2))
    edges = np.empty((phi.shape[0] * len(pairs), 3), dtype=np.int64)
    vectors = np.empty((len(edges), phi.shape[2]), dtype=np.float64)
    cursor = 0
    for prompt in range(phi.shape[0]):
        for left, right in pairs:
            edges[cursor] = prompt, left, right
            vectors[cursor] = beta * (phi[prompt, left] - phi[prompt, right])
            cursor += 1
    return edges, vectors


def _criterion(information, covariance, design_ridge):
    matrix = covariance + design_ridge * np.eye(covariance.shape[0])
    inverse = np.linalg.solve(matrix, np.eye(matrix.shape[0]))
    value = float(np.trace(information @ inverse))
    return value, inverse


def solve_global_design(
    design_vectors,
    information,
    *,
    design_ridge=1e-3,
    max_iter=1000,
    relative_gap=1e-6,
    eligible_mask=None,
):
    """Solve the Appendix-F trace proxy on one global edge simplex.

    Normalized nonnegative L-BFGS-B is used only as the search method.
    Acceptance is based on a fresh objective and original-simplex Frank--Wolfe
    dual gap recomputed here, never on the coordinate optimizer's status.
    """
    vectors = np.asarray(design_vectors, dtype=np.float64)
    target = np.asarray(information, dtype=np.float64)
    if vectors.ndim != 2 or min(vectors.shape) < 1 or not np.isfinite(vectors).all():
        raise ValueError("design_vectors must be a nonempty finite matrix")
    if target.shape != (vectors.shape[1], vectors.shape[1]) or not np.isfinite(target).all():
        raise ValueError("information has the wrong shape or nonfinite values")
    if not np.allclose(target, target.T, atol=1e-10):
        raise ValueError("information must be symmetric")
    if np.linalg.eigvalsh(target).min() < -1e-9:
        raise ValueError("information must be positive semidefinite")
    if not np.isfinite(design_ridge) or design_ridge <= 0:
        raise ValueError("design_ridge must be positive and finite")
    if type(max_iter) is not int or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if not np.isfinite(relative_gap) or relative_gap <= 0:
        raise ValueError("relative_gap must be positive and finite")

    edge_count = vectors.shape[0]
    if eligible_mask is None:
        eligible = np.ones(edge_count, dtype=bool)
    else:
        raw_eligible = np.asarray(eligible_mask)
        if raw_eligible.size != edge_count:
            raise ValueError("eligible_mask must contain one flag per design vector")
        if raw_eligible.dtype != np.bool_:
            if not np.issubdtype(raw_eligible.dtype, np.integer) or not np.all(
                (raw_eligible == 0) | (raw_eligible == 1)
            ):
                raise ValueError("eligible_mask must contain only booleans")
        eligible = raw_eligible.astype(bool, copy=True).reshape(-1)
        if not eligible.any():
            raise ValueError("eligible_mask must retain at least one design vector")
    from prism.design import joint_design

    reduced_vectors = vectors[eligible]
    initial = np.full(len(reduced_vectors), 1 / len(reduced_vectors), dtype=np.float64)
    initial_covariance = np.einsum(
        "n,nd,ne->de", initial, reduced_vectors, reduced_vectors, optimize=True
    )
    initial_objective, _ = _criterion(target, initial_covariance, design_ridge)
    reduced_weights, search = joint_design(
        reduced_vectors,
        target,
        initial,
        design_ridge,
        max_iter=max_iter,
        relative_gap=relative_gap,
    )
    weights = np.zeros(edge_count, dtype=np.float64)
    weights[eligible] = reduced_weights
    covariance = np.einsum("n,nd,ne->de", weights, vectors, vectors, optimize=True)
    objective, inverse = _criterion(target, covariance, design_ridge)
    sensitivity = inverse @ target @ inverse
    scores = np.einsum("nd,de,ne->n", vectors, sensitivity, vectors, optimize=True)
    average_score = float(np.dot(weights[eligible], scores[eligible]))
    gap = max(0.0, float(scores[eligible].max() - average_score))
    relative = gap / max(1.0, abs(objective))

    return {
        "weights": weights,
        "objective": objective,
        "initial_objective": initial_objective,
        "iterations": search["iterations"],
        "evaluations": search["evaluations"],
        "relative_dual_gap": relative,
        "objective_history": [
            initial_objective,
            *[item["objective"] for item in search["history"]],
            objective,
        ],
        "float_positive_support": int(np.count_nonzero(weights > 0)),
        "converged": bool(relative <= relative_gap),
        "certificate": "fresh_original_simplex_frank_wolfe_dual_gap",
        "solver": "normalized_nonnegative_lbfgsb_with_fresh_fw_certificate_v1",
        "search_optimizer_message": search["optimizer_message"],
        "design_ridge": float(design_ridge),
    }
