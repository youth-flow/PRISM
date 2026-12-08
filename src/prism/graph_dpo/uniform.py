"""Global uniform acquisition control for the fixed prompt/candidate pool."""

from itertools import combinations

import numpy as np

from prism.graph_dpo.eligibility import validate_eligible_mask
def uniform_global_design(prompt_count, candidates_per_prompt, eligible_mask=None):
    """Return canonical edges and uniform mass over API-distinguishable edges."""
    if type(prompt_count) is not int or prompt_count < 1:
        raise ValueError("prompt_count must be a positive integer")
    if type(candidates_per_prompt) is not int or candidates_per_prompt < 2:
        raise ValueError("candidates_per_prompt must be an integer >= 2")
    pairs = list(combinations(range(candidates_per_prompt), 2))
    edges = np.empty((prompt_count * len(pairs), 3), dtype=np.int64)
    cursor = 0
    for prompt in range(prompt_count):
        for left, right in pairs:
            edges[cursor] = prompt, left, right
            cursor += 1
    if eligible_mask is None:
        eligible = np.ones((prompt_count, len(pairs)), dtype=bool)
    else:
        eligible = validate_eligible_mask(
            eligible_mask, prompt_count, candidates_per_prompt
        )
    probabilities = eligible.reshape(-1).astype(np.float64)
    probabilities /= probabilities.sum()
    return edges, probabilities


def sample_uniform_global(
    prompt_count,
    candidates_per_prompt,
    size,
    seed,
    eligible_mask=None,
):
    """Sample iid global-uniform edges with replacement."""
    edges, probabilities = uniform_global_design(
        prompt_count, candidates_per_prompt, eligible_mask
    )
    if type(size) is not int or size < 1:
        raise ValueError("size must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    draws = np.random.default_rng(seed).random(size)
    positive = np.flatnonzero(probabilities > 0)
    normalized = probabilities[positive].astype(np.float64, copy=True)
    normalized /= normalized.sum(dtype=np.float64)
    cdf = np.cumsum(normalized)
    cdf[-1] = 1.0
    selected = positive[np.searchsorted(cdf, draws, side="right")].astype(np.int64)
    if np.any(probabilities[selected] <= 0):
        raise RuntimeError("Inverse-CDF sampling selected a zero-mass edge")
    receipt = {
        "protocol": "weighted_with_replacement_inverse_cdf_v1",
        "seed": seed,
        "size": size,
        "with_replacement": True,
        "ordered_indices": selected.tolist(),
    }
    return {
        "edges": edges[selected],
        "edge_indices": selected,
        "probabilities": probabilities,
        "sampling_receipt": receipt,
    }
