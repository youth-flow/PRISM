"""Sample the adaptive and direct graph-DPO arms with edge-keyed noise.

All methods are bound to one prompt-major canonical edge order.  A single
Gumbel vector is generated over that full order and reused for every arm, so
``seed`` denotes the same random key for a given edge even if method supports
differ.  The graph distribution is deliberately accepted as ``(M, C(k,2))``
and flattened in C order only after the canonical layout has been checked.
The adaptive graph arm takes ``n2`` edges after its warmup; the Ma and uniform
controls each take the full ``N`` edges directly from the start policy.
"""

import hashlib
from itertools import combinations

import numpy as np

from prism.weighted_sampling import PROTOCOL as GUMBEL_PROTOCOL


PROTOCOL = "graph_dpo_mixed_size_common_gumbel_v2"
METHODS = (
    "pilot_graph",
    "han_goyal_ma_v2_global",
    "uniform_global",
)
WARMUP_PROTOCOL = "graph_dpo_per_prompt_uniform_warmup_v1"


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


def _distribution(value, edge_count, size, name):
    weights = np.asarray(value, dtype=np.float64)
    if (weights.shape != (edge_count,) or not np.isfinite(weights).all()
            or np.any(weights < 0)):
        raise ValueError(f"{name} must be a finite nonnegative edge distribution")
    if not np.isclose(weights.sum(dtype=np.float64), 1.0, rtol=0, atol=1e-12):
        raise ValueError(f"{name} must sum to one")
    if np.count_nonzero(weights > 0) < size:
        raise ValueError(f"{name} has insufficient positive support for the sample")
    return weights


def _sample_with_common_keys(weights, keys, size, seed):
    positive = np.flatnonzero(weights > 0)
    scores = np.log(weights[positive]) + keys[positive]
    order = positive[np.argsort(-scores, kind="stable")]
    selected = order[:size]

    ordered_log_weights = np.log(weights[order])
    remaining_log_mass = np.logaddexp.accumulate(
        ordered_log_weights[::-1]
    )[::-1]
    base = ordered_log_weights[:size] - remaining_log_mass[0]
    conditional = ordered_log_weights[:size] - remaining_log_mass[:size]
    return selected, {
        "protocol": GUMBEL_PROTOCOL,
        "joint_protocol": PROTOCOL,
        "seed": seed,
        "size": size,
        "pool_size": len(weights),
        "positive_support": len(positive),
        "weights_sha256": _sha(weights, "<f8"),
        "ordered_indices": selected.tolist(),
        "selected_indices_sha256": _sha(selected, "<i8"),
        "base_log_probabilities": base.tolist(),
        "conditional_log_probabilities": conditional.tolist(),
        "inclusion_probabilities": None,
    }


def sample_uniform_warmup(prompt_count, candidates_per_prompt, *, seed):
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
    edges = _canonical_edges(prompt_count, candidates_per_prompt)
    # SeedSequence provides deterministic domain separation without relying on
    # process-randomized Python hashes.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x50524D57]))
    keys = rng.gumbel(size=(prompt_count, per_prompt)).astype(np.float64)
    local = np.argmax(keys, axis=1).astype(np.int64)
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
    if any(size > edge_count for size in sizes_by_method.values()):
        raise ValueError("an arm size cannot exceed the canonical edge pool")

    # C-order is prompt-major, then the lexicographic combinations order used
    # by both graph_oracle and will_ma.complete_edge_design.
    weights = {
        METHODS[0]: _distribution(graph.reshape(-1, order="C"), edge_count,
                                  sizes_by_method[METHODS[0]],
                                  "graph_weights"),
        METHODS[1]: _distribution(ma_weights, edge_count,
                                  sizes_by_method[METHODS[1]], "ma_weights"),
        METHODS[2]: _distribution(uniform_weights, edge_count,
                                  sizes_by_method[METHODS[2]],
                                  "uniform_weights"),
    }
    expected_uniform = np.full(edge_count, 1 / edge_count, dtype=np.float64)
    if not np.array_equal(weights[METHODS[2]], expected_uniform):
        raise ValueError("uniform_weights must be exactly global-uniform")

    keys = np.random.default_rng(seed).gumbel(size=edge_count).astype(np.float64)
    if not np.isfinite(keys).all():
        raise RuntimeError("Nonfinite common Gumbel key")
    edge_order_sha = _sha(expected_edges, "<i8")
    key_sha = _sha(keys, "<f8")
    arms = {}
    for method in METHODS:
        selected, receipt = _sample_with_common_keys(
            weights[method], keys, sizes_by_method[method], seed
        )
        receipt.update(
            canonical_edge_order_sha256=edge_order_sha,
            common_gumbel_keys_sha256=key_sha,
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
        PROTOCOL, str(seed), edge_order_sha, key_sha,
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
            "canonical_edge_order": "prompt_major_lexicographic_pairs",
            "canonical_edge_order_sha256": edge_order_sha,
            "common_gumbel_keys_sha256": key_sha,
            "selection_sha256_by_method": selection_hashes,
            "joint_sha256": hashlib.sha256(joint_material).hexdigest(),
        },
    }
