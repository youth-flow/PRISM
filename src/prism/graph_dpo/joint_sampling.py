"""Sample the adaptive and direct graph-DPO arms with shared iid draws.

All methods are bound to one prompt-major canonical edge order.  A single
sequence of uniform variates is reused by every arm and transformed through
each arm's CDF.  Draws are with replacement, avoiding the inclusion cap that
fixed-size sampling without replacement would add to the oracle.  The graph
distribution is deliberately accepted as ``(M, C(k,2))``
and flattened in C order only after the canonical layout has been checked.
The adaptive graph arm takes ``n2`` edges after its warmup; the Ma and uniform
controls each take the full ``N`` edges directly from the start policy.
"""

import hashlib
from itertools import combinations

import numpy as np

from prism.graph_dpo.eligibility import (
    eligibility_sha256,
    validate_eligible_mask,
)
PROTOCOL = "graph_dpo_mixed_size_common_uniform_with_replacement_v4"
METHODS = (
    "pilot_graph",
    "han_goyal_ma_v2_global",
    "uniform_global",
)
WARMUP_PROTOCOL = "graph_dpo_per_prompt_uniform_eligible_warmup_v2"


def _sha(array, dtype):
    value = np.asarray(array, dtype=dtype)
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def _canonical_edges(prompt_count, candidates_per_prompt):
    pairs = np.asarray(
        list(combinations(range(candidates_per_prompt), 2)), dtype=np.int64
    )
    edges = np.empty((prompt_count * len(pairs), 3), dtype=np.int64)
    for prompt in range(prompt_count):
        start = prompt * len(pairs)
        edges[start:start + len(pairs), 0] = prompt
        edges[start:start + len(pairs), 1:] = pairs
    return edges


def _edge_order(value, expected, name):
    edges = np.asarray(value, dtype=np.int64)
    if edges.shape != expected.shape or not np.array_equal(edges, expected):
        raise ValueError(
            f"{name} must use the exact prompt-major canonical edge order"
        )
    return edges


def _distribution(value, edge_count, name):
    weights = np.asarray(value, dtype=np.float64)
    if (weights.shape != (edge_count,) or not np.isfinite(weights).all()
            or np.any(weights < 0)):
        raise ValueError(f"{name} must be a finite nonnegative edge distribution")
    if not np.isclose(weights.sum(dtype=np.float64), 1.0, rtol=0, atol=1e-12):
        raise ValueError(f"{name} must sum to one")
    return weights


def _sample_with_common_draws(weights, draws, size, seed):
    positive = np.flatnonzero(weights > 0)
    probabilities = weights[positive].astype(np.float64, copy=True)
    probabilities /= probabilities.sum(dtype=np.float64)
    cdf = np.cumsum(probabilities, dtype=np.float64)
    cdf[-1] = 1.0
    local = np.searchsorted(cdf, draws[:size], side="right")
    selected = positive[local].astype(np.int64)
    if np.any(weights[selected] <= 0):
        raise RuntimeError("Inverse-CDF sampling selected a zero-mass edge")
    return selected, {
        "protocol": "weighted_with_replacement_inverse_cdf_v1",
        "joint_protocol": PROTOCOL,
        "seed": seed,
        "size": size,
        "pool_size": len(weights),
        "positive_support": int(np.count_nonzero(weights > 0)),
        "weights_sha256": _sha(weights, "<f8"),
        "ordered_indices": selected.tolist(),
        "selected_indices_sha256": _sha(selected, "<i8"),
        "draw_log_probabilities": np.log(weights[selected]).tolist(),
        "with_replacement": True,
        "independent_draws_within_arm": True,
        "inclusion_probabilities": None,
    }


def sample_uniform_warmup(
    prompt_count,
    candidates_per_prompt,
    *,
    seed,
    eligible_mask=None,
):
    """Select one independent uniform edge per prompt for the graph warmup.

    A domain-separated RNG stream prevents the warmup keys from accidentally
    reusing the common acquisition keys even when both calls use seed 11.
    The selected edges are returned to the full pool before the adaptive
    ``n2`` draw, so no exclusion mask is produced here.
    """
    if type(prompt_count) is not int or prompt_count < 1:
        raise ValueError("prompt_count must be a positive integer")
    if type(candidates_per_prompt) is not int or candidates_per_prompt < 2:
        raise ValueError("candidates_per_prompt must be an integer >= 2")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    per_prompt = candidates_per_prompt * (candidates_per_prompt - 1) // 2
    if eligible_mask is None:
        eligible = np.ones((prompt_count, per_prompt), dtype=bool)
    else:
        eligible = validate_eligible_mask(
            eligible_mask,
            prompt_count,
            candidates_per_prompt,
            require_connected=True,
        )
    edges = _canonical_edges(prompt_count, candidates_per_prompt)
    # SeedSequence provides deterministic domain separation without relying on
    # process-randomized Python hashes.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x50524D57]))
    keys = rng.gumbel(size=(prompt_count, per_prompt)).astype(np.float64)
    local = np.argmax(np.where(eligible, keys, -np.inf), axis=1).astype(np.int64)
    selected = np.arange(prompt_count, dtype=np.int64) * per_prompt + local
    return {
        "edges": edges[selected],
        "edge_indices": selected,
        "sampling_receipt": {
            "protocol": WARMUP_PROTOCOL,
            "seed": seed,
            "size": prompt_count,
            "prompts": prompt_count,
            "candidates_per_prompt": candidates_per_prompt,
            "edges_per_prompt": per_prompt,
            "eligible_edges": int(eligible.sum()),
            "minimum_eligible_edges_per_prompt": int(eligible.sum(axis=1).min()),
            "eligibility_mask_sha256": eligibility_sha256(
                eligible, prompt_count, candidates_per_prompt
            ),
            "one_edge_per_prompt": True,
            "selected_indices_sha256": _sha(selected, "<i8"),
            "domain_separated_gumbel_keys_sha256": _sha(keys, "<f8"),
            "returned_to_main_pool": True,
        },
    }


def sample_three_arms(
    graph_weights,
    ma_edges,
    ma_weights,
    uniform_edges,
    uniform_weights,
    *,
    candidates_per_prompt,
    sizes_by_method,
    seed,
    eligible_mask=None,
):
    """Select one adaptive ``n2`` and two direct ``N`` manifests jointly.

    Args:
        graph_weights: Ours' global distribution with shape ``(M, C(k,2))``.
        ma_edges, ma_weights: Ma-v2 edge order and flattened distribution.
        uniform_edges, uniform_weights: Uniform-control edge order/distribution.
        candidates_per_prompt: Frozen ``k`` used to construct canonical edges.
        sizes_by_method: Exact per-arm sizes.  In the frozen experiment these
            are 8192 for ``pilot_graph`` and 9216 for both direct controls.
        seed: Shared random seed; the frozen experiment uses 11.
    """
    if type(candidates_per_prompt) is not int or candidates_per_prompt < 2:
        raise ValueError("candidates_per_prompt must be an integer >= 2")
    if (not isinstance(sizes_by_method, dict)
            or tuple(sizes_by_method) != METHODS
            or any(type(value) is not int or value < 1
                   for value in sizes_by_method.values())):
        raise ValueError("sizes_by_method must contain positive sizes in frozen method order")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    graph = np.asarray(graph_weights, dtype=np.float64)
    per_prompt = candidates_per_prompt * (candidates_per_prompt - 1) // 2
    if graph.ndim != 2 or graph.shape[0] < 1 or graph.shape[1] != per_prompt:
        raise ValueError("graph_weights must have shape (M, C(k,2))")
    expected_edges = _canonical_edges(graph.shape[0], candidates_per_prompt)
    _edge_order(ma_edges, expected_edges, "ma_edges")
    _edge_order(uniform_edges, expected_edges, "uniform_edges")
    edge_count = len(expected_edges)
    if eligible_mask is None:
        eligible = np.ones(graph.shape, dtype=bool)
    else:
        eligible = validate_eligible_mask(
            eligible_mask,
            graph.shape[0],
            candidates_per_prompt,
            require_connected=True,
        )
    eligible_flat = eligible.reshape(-1, order="C")
    # C-order is prompt-major, then the lexicographic combinations order used
    # by both graph_oracle and will_ma.complete_edge_design.
    weights = {
        METHODS[0]: _distribution(
            graph.reshape(-1, order="C"), edge_count, "graph_weights"
        ),
        METHODS[1]: _distribution(
            ma_weights, edge_count, "ma_weights"
        ),
        METHODS[2]: _distribution(
            uniform_weights, edge_count, "uniform_weights"
        ),
    }
    for name, distribution in weights.items():
        if np.any(distribution[~eligible_flat] != 0):
            raise ValueError(f"{name} assigns mass to an ineligible edge")
    expected_uniform = eligible_flat.astype(np.float64)
    expected_uniform /= expected_uniform.sum()
    if not np.array_equal(weights[METHODS[2]], expected_uniform):
        raise ValueError(
            "uniform_weights must be exactly global-uniform over eligible edges"
        )
    maximum_size = max(sizes_by_method.values())
    draws = np.random.default_rng(seed).random(maximum_size).astype(np.float64)
    if not np.isfinite(draws).all() or np.any((draws < 0) | (draws >= 1)):
        raise RuntimeError("Invalid common uniform draw")
    edge_order_sha = _sha(expected_edges, "<i8")
    draw_sha = _sha(draws, "<f8")
    mask_sha = eligibility_sha256(
        eligible, graph.shape[0], candidates_per_prompt
    )
    arms = {}
    for method in METHODS:
        selected, receipt = _sample_with_common_draws(
            weights[method], draws, sizes_by_method[method], seed
        )
        receipt.update(
            canonical_edge_order_sha256=edge_order_sha,
            common_uniform_draws_sha256=draw_sha,
            eligibility_mask_sha256=mask_sha,
        )
        arms[method] = {
            "edge_indices": selected,
            "edges": expected_edges[selected],
            "probabilities": weights[method],
            "sampling_receipt": receipt,
        }

    selection_hashes = {
        method: arms[method]["sampling_receipt"]["selected_indices_sha256"]
        for method in METHODS
    }
    joint_material = "\0".join([
        PROTOCOL, str(seed), edge_order_sha, draw_sha, mask_sha,
        *(f"{method}:{sizes_by_method[method]}:{selection_hashes[method]}"
          for method in METHODS),
    ]).encode()
    return {
        "protocol": PROTOCOL,
        "canonical_edges": expected_edges,
        "arms": arms,
        "joint_receipt": {
            "protocol": PROTOCOL,
            "methods": list(METHODS),
            "seed": seed,
            "sizes_by_method": dict(sizes_by_method),
            "pool_size": edge_count,
            "eligible_pool_size": int(eligible_flat.sum()),
            "canonical_edge_order": "prompt_major_lexicographic_pairs",
            "canonical_edge_order_sha256": edge_order_sha,
            "common_uniform_draws_sha256": draw_sha,
            "maximum_draws": maximum_size,
            "with_replacement": True,
            "eligibility_mask_sha256": mask_sha,
            "selection_sha256_by_method": selection_hashes,
            "joint_sha256": hashlib.sha256(joint_material).hexdigest(),
        },
    }
