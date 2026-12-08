"""API-distinguishable edge contract for one fixed candidate pool.

The candidate pool itself stays immutable.  This module only marks pairwise
comparisons that a text-label API can actually distinguish.  Equality is
deliberately exact: no whitespace, Unicode, or case normalization is applied.
"""

import hashlib
from itertools import combinations

import numpy as np


PROTOCOL = "graph_dpo_api_distinguishable_edges_v1"


def _mask_sha256(mask):
    value = np.asarray(mask, dtype=np.uint8)
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def canonical_pairs(candidates_per_prompt):
    """Return the lexicographic candidate pairs used by every design arm."""
    if type(candidates_per_prompt) is not int or candidates_per_prompt < 2:
        raise ValueError("candidates_per_prompt must be an integer >= 2")
    return np.asarray(
        list(combinations(range(candidates_per_prompt), 2)), dtype=np.int64
    )


def validate_eligible_mask(
    mask,
    prompt_count,
    candidates_per_prompt,
    *,
    require_connected=False,
):
    """Validate and return a boolean ``(M, C(k,2))`` eligibility mask."""
    if type(prompt_count) is not int or prompt_count < 1:
        raise ValueError("prompt_count must be a positive integer")
    pairs = canonical_pairs(candidates_per_prompt)
    value = np.asarray(mask)
    expected = (prompt_count, len(pairs))
    if value.shape != expected:
        raise ValueError(f"eligible edge mask must have shape {expected}")
    if value.dtype != np.bool_:
        if not np.issubdtype(value.dtype, np.integer) or not np.all(
            (value == 0) | (value == 1)
        ):
            raise ValueError("eligible edge mask must contain only booleans")
        value = value.astype(bool)
    else:
        value = value.copy()
    if np.any(value.sum(axis=1) == 0):
        raise ValueError("every prompt needs at least one eligible edge")
    if require_connected:
        for prompt_index, row in enumerate(value):
            parent = np.arange(candidates_per_prompt)

            def root(index):
                while parent[index] != index:
                    parent[index] = parent[parent[index]]
                    index = parent[index]
                return index

            for (left, right), eligible in zip(pairs, row):
                if eligible:
                    left_root, right_root = root(int(left)), root(int(right))
                    parent[right_root] = left_root
            if len({root(index) for index in range(candidates_per_prompt)}) != 1:
                raise ValueError(
                    "eligible edge graph is disconnected for prompt "
                    f"{prompt_index}"
                )
    return value


def derive_eligible_edges(records, prompt_count, candidates_per_prompt):
    """Derive the shared edge mask from immutable pool records.

    An edge is ineligible exactly when either the stored response-token
    sequence or the stored final decoded response string is exactly equal.
    The string comparison is code-point exact and intentionally performs no
    stripping, case folding, whitespace folding, or Unicode normalization.
    """
    if not isinstance(records, list):
        raise ValueError("candidate pool records must be a list")
    pairs = canonical_pairs(candidates_per_prompt)
    expected_rows = prompt_count * candidates_per_prompt
    if len(records) != expected_rows:
        raise ValueError("candidate pool record count does not match M*k")
    mask = np.ones((prompt_count, len(pairs)), dtype=bool)
    token_equal = np.zeros_like(mask)
    text_equal = np.zeros_like(mask)
    for prompt_index in range(prompt_count):
        start = prompt_index * candidates_per_prompt
        group = records[start:start + candidates_per_prompt]
        for candidate_index, record in enumerate(group):
            if (
                not isinstance(record, dict)
                or record.get("prompt_index") != prompt_index
                or record.get("candidate_index") != candidate_index
                or not isinstance(record.get("response"), str)
                or not isinstance(record.get("response_tokens"), list)
                or any(type(token) is not int for token in record["response_tokens"])
            ):
                raise ValueError("candidate pool order or response fields changed")
        for edge_index, (left, right) in enumerate(pairs):
            left_record, right_record = group[int(left)], group[int(right)]
            token_equal[prompt_index, edge_index] = (
                left_record["response_tokens"] == right_record["response_tokens"]
            )
            text_equal[prompt_index, edge_index] = (
                left_record["response"] == right_record["response"]
            )
    mask &= ~(token_equal | text_equal)
    validated = validate_eligible_mask(
        mask,
        prompt_count,
        candidates_per_prompt,
        require_connected=True,
    )
    invalid_by_prompt = (~validated).sum(axis=1)
    receipt = {
        "protocol": PROTOCOL,
        "canonical_edge_order": "prompt_major_lexicographic_pairs",
        "equality_semantics": {
            "response_tokens": "exact_integer_sequence_equality",
            "decoded_response": "exact_stored_string_equality",
            "normalization": None,
            "invalid_when": "token_sequence_equal_or_decoded_response_equal",
        },
        "prompts": prompt_count,
        "candidates_per_prompt": candidates_per_prompt,
        "canonical_edges": int(validated.size),
        "eligible_edges": int(validated.sum()),
        "ineligible_edges": int((~validated).sum()),
        "prompts_with_ineligible_edges": int(np.count_nonzero(invalid_by_prompt)),
        "minimum_eligible_edges_per_prompt": int(validated.sum(axis=1).min()),
        "token_equal_edges": int(token_equal.sum()),
        "decoded_text_equal_edges": int(text_equal.sum()),
        "token_text_disagreement_edges": int(np.count_nonzero(token_equal ^ text_equal)),
        "mask_dtype": "uint8",
        "mask_shape": list(validated.shape),
        "mask_sha256": _mask_sha256(validated),
        "every_prompt_connected": True,
    }
    return validated, receipt


def eligibility_sha256(mask, prompt_count, candidates_per_prompt):
    """Return the canonical uint8-C-order digest for a validated mask."""
    value = validate_eligible_mask(mask, prompt_count, candidates_per_prompt)
    return _mask_sha256(value)
