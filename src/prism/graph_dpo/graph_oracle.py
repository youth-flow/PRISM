"""Convex graph oracle after cancelling the full-row-rank gradient matrix.

The pilot samples never enter these functions.  They only create the pilot
checkpoint whose forward utilities are supplied here.  Each prompt is solved
locally, followed by the analytic square-root allocation across prompts.
"""

from itertools import combinations
import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logsumexp

from prism.graph_dpo.eligibility import validate_eligible_mask


def implicit_dpo_utilities(pilot_sequence_logps, reference_sequence_logps, *, beta):
    """Construct the only utility convention accepted by the graph oracle.

    ``u[j, a]`` is beta times the sequence-log-probability ratio between the
    shared pilot policy and the frozen start policy.  Keeping this conversion
    next to the solver prevents callers from accidentally omitting beta or
    applying it twice before :func:`solve_fixed_pool_graph_design` divides by
    beta to recover the finite-pool policy logits.
    """
    pilot = np.asarray(pilot_sequence_logps, dtype=np.float64)
    reference = np.asarray(reference_sequence_logps, dtype=np.float64)
    if (pilot.ndim != 2 or min(pilot.shape) < 1
            or reference.shape != pilot.shape
            or not np.isfinite(pilot).all()
            or not np.isfinite(reference).all()):
        raise ValueError(
            "pilot and reference sequence log-probs must be finite matrices "
            "with the same nonempty (M,k) shape"
        )
    if pilot.shape[1] < 2:
        raise ValueError("each prompt must have at least two candidates")
    if type(beta) not in (int, float) or not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    return float(beta) * (pilot - reference)


def _inputs(utilities, beta, prompt_count):
    utilities = np.asarray(utilities, dtype=np.float64)
    if (utilities.ndim != 1 or len(utilities) < 2
            or not np.isfinite(utilities).all()):
        raise ValueError("utilities must be a finite vector with at least two candidates")
    if type(beta) not in (int, float) or not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    if type(prompt_count) is not int or prompt_count < 1:
        raise ValueError("prompt_count must be a positive integer")
    return utilities


def _incidence(candidate_count):
    pairs = np.asarray(list(combinations(range(candidate_count), 2)), dtype=np.int64)
    full = np.zeros((len(pairs), candidate_count), dtype=np.float64)
    full[np.arange(len(pairs)), pairs[:, 0]] = 1.0
    full[np.arange(len(pairs)), pairs[:, 1]] = -1.0
    return pairs, full, full[:, :-1]


def _graph_primitives(utilities, beta, prompt_count):
    utilities = _inputs(utilities, beta, prompt_count)
    pairs, incidence, reduced = _incidence(len(utilities))
    logits = utilities / beta
    probabilities = np.exp(logits - logsumexp(logits))
    # This is the finite-pool SNIS policy curvature.  The common 1/M factor is
    # retained so local objective values have the scale of the global oracle.
    policy_weights = (
        len(utilities) / (beta * prompt_count * (len(utilities) - 1))
        * probabilities[pairs[:, 0]] * probabilities[pairs[:, 1]]
    )
    margins = utilities[pairs[:, 0]] - utilities[pairs[:, 1]]
    preference_probabilities = expit(margins)
    preference_curvature = preference_probabilities * (1 - preference_probabilities)
    policy_laplacian_reduced = reduced.T @ (policy_weights[:, None] * reduced)
    return pairs, incidence, reduced, probabilities, policy_weights, preference_curvature, policy_laplacian_reduced


def _objective_gradient(q, reduced, curvature, target):
    information = reduced.T @ ((q * curvature)[:, None] * reduced)
    try:
        factor = np.linalg.cholesky(information)
        inverse = np.linalg.solve(factor.T, np.linalg.solve(factor, np.eye(len(factor))))
    except np.linalg.LinAlgError:
        return float("inf"), np.full_like(q, -float("inf")), information
    middle = inverse @ target @ inverse
    sensitivity = curvature * np.einsum(
        "ei,ij,ej->e", reduced, middle, reduced, optimize=True
    )
    value = float(np.sum(target * inverse.T))
    return value, -sensitivity, information


def _coverage(incidence, conductance):
    laplacian = incidence.T @ (conductance[:, None] * incidence)
    eigenvalues = np.linalg.eigvalsh((laplacian + laplacian.T) / 2)
    return float(eigenvalues[1]), laplacian


def solve_prompt_graph(utilities, *, beta, prompt_count, max_iter=5000,
                       relative_gap=1e-6, coverage_tolerance=1e-12,
                       eligible_edges=None):
    """Solve one prompt's convex graph problem on the edge simplex.

    Conditional gradient starts from the fully connected uniform design.  At
    every finite iteration its information graph remains connected; there is
    no artificial ridge or pilot-Fisher offset in the objective.
    """
    for value, name in ((relative_gap, "relative_gap"),
                        (coverage_tolerance, "coverage_tolerance")):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if type(max_iter) is not int or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    primitives = _graph_primitives(utilities, beta, prompt_count)
    pairs, incidence, reduced, probabilities, policy_weights, curvature, target = primitives
    edge_count = len(pairs)
    if eligible_edges is None:
        eligible = np.ones(edge_count, dtype=bool)
    else:
        eligible = validate_eligible_mask(
            np.asarray(eligible_edges)[None, :],
            1,
            len(utilities),
            require_connected=True,
        )[0]
    q = eligible.astype(np.float64)
    q /= q.sum()
    history = []

    for iteration in range(max_iter):
        value, gradient, information = _objective_gradient(q, reduced, curvature, target)
        vertex = int(np.argmin(np.where(eligible, gradient, np.inf)))
        gap = max(0.0, float(q @ gradient - gradient[vertex]))
        history.append({"iteration": iteration, "objective": value, "fw_gap": gap})
        if gap <= relative_gap * max(value, 1e-15):
            break
        atom_information = curvature[vertex] * np.outer(reduced[vertex], reduced[vertex])

        def line(step):
            matrix = (1 - step) * information + step * atom_information
            try:
                inverse = np.linalg.inv(matrix)
            except np.linalg.LinAlgError:
                return float("inf")
            return float(np.sum(target * inverse.T))

        upper = 1 - 1e-12
        result = minimize_scalar(
            line, bounds=(0.0, upper), method="bounded", options={"xatol": 1e-12}
        )
        candidates = (0.0, float(result.x), upper)
        step = min(candidates, key=line)
        if step <= 1e-15:
            break
        q *= 1 - step
        q[vertex] += step

    value, gradient, _ = _objective_gradient(q, reduced, curvature, target)
    gap = max(0.0, float(q @ gradient - np.min(gradient[eligible])))
    algebraic_connectivity, _ = _coverage(incidence, q * curvature)
    if not algebraic_connectivity > coverage_tolerance:
        raise RuntimeError("Local preference-information graph lost coverage")
    return {
        "edges": pairs,
        "eligible_edges": eligible,
        "conditional_edge_distribution": q,
        "candidate_probabilities": probabilities,
        "policy_edge_weights": policy_weights,
        "preference_curvature": curvature,
        "objective": value,
        "fw_gap": gap,
        "converged": bool(gap <= relative_gap * max(value, 1e-15)),
        "algebraic_connectivity": algebraic_connectivity,
        "iterations": len(history),
        "history": history,
    }


def allocate_prompt_mass(local_objectives):
    """Return alpha_j proportional to sqrt(c_j) and its exact objective."""
    local_objectives = np.asarray(local_objectives, dtype=np.float64)
    if (local_objectives.ndim != 1 or not len(local_objectives)
            or not np.isfinite(local_objectives).all()
            or np.any(local_objectives <= 0)):
        raise ValueError("local objectives must be a finite positive vector")
    roots = np.sqrt(local_objectives)
    alpha = roots / roots.sum()
    objective = float(roots.sum() ** 2)
    if not np.isclose(np.sum(local_objectives / alpha), objective, rtol=1e-12, atol=1e-12):
        raise RuntimeError("Square-root allocation identity failed")
    return alpha, objective


def solve_fixed_pool_graph_design(utilities, *, beta, max_iter=5000,
                                  relative_gap=1e-6, coverage_tolerance=1e-12,
                                  eligible_mask=None):
    """Solve M local graphs and apply the one analytic allocation layer."""
    utilities = np.asarray(utilities, dtype=np.float64)
    if utilities.ndim != 2 or utilities.shape[0] < 1 or utilities.shape[1] < 2:
        raise ValueError("utilities must have shape [prompts, candidates]")
    if not np.isfinite(utilities).all():
        raise ValueError("utilities must be finite")
    prompt_count = len(utilities)
    edge_count = utilities.shape[1] * (utilities.shape[1] - 1) // 2
    if eligible_mask is None:
        eligible = np.ones((prompt_count, edge_count), dtype=bool)
    else:
        eligible = validate_eligible_mask(
            eligible_mask,
            prompt_count,
            utilities.shape[1],
            require_connected=True,
        )
    local = [
        solve_prompt_graph(
            row, beta=beta, prompt_count=prompt_count, max_iter=max_iter,
            relative_gap=relative_gap, coverage_tolerance=coverage_tolerance,
            eligible_edges=eligible[prompt_index],
        )
        for prompt_index, row in enumerate(utilities)
    ]
    alpha, objective = allocate_prompt_mass([result["objective"] for result in local])
    global_edge_distribution = np.vstack([
        mass * result["conditional_edge_distribution"]
        for mass, result in zip(alpha, local)
    ])
    if not np.isclose(global_edge_distribution.sum(), 1, rtol=0, atol=1e-12):
        raise RuntimeError("Global edge distribution does not sum to one")
    return {
        "prompt_distribution": alpha,
        "conditional_edge_distributions": np.vstack([
            result["conditional_edge_distribution"] for result in local
        ]),
        "global_edge_distribution": global_edge_distribution,
        "local_objectives": np.asarray([result["objective"] for result in local]),
        "objective": objective,
        "local": local,
        "pilot_information_offset": None,
    }
