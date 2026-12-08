"""Global uniform acquisition control for the fixed prompt/candidate pool."""

from itertools import combinations

import numpy as np

from prism.weighted_sampling import weighted_without_replacement


def uniform_global_design(prompt_count, candidates_per_prompt):
    """Return prompt-major complete edges and one global uniform distribution."""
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
    probabilities = np.full(len(edges), 1 / len(edges), dtype=np.float64)
    return edges, probabilities


def sample_uniform_global(prompt_count, candidates_per_prompt, size, seed):
    """Sample distinct global-uniform edges using the shared Gumbel protocol."""
    edges, probabilities = uniform_global_design(prompt_count, candidates_per_prompt)
    receipt = weighted_without_replacement(probabilities, size, seed)
    selected = np.asarray(receipt["ordered_indices"], dtype=np.int64)
    return {
        "edges": edges[selected],
        "edge_indices": selected,
        "probabilities": probabilities,
        "sampling_receipt": receipt,
    }
