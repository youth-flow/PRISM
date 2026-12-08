import copy

import numpy as np
import pytest

from prism.graph_dpo.eligibility import (
    PROTOCOL,
    derive_eligible_edges,
    eligibility_sha256,
    validate_eligible_mask,
)


def _record(prompt, candidate, response, tokens):
    return {
        "prompt_index": prompt,
        "candidate_index": candidate,
        "response": response,
        "response_tokens": tokens,
    }


def test_exact_token_or_exact_decoded_text_equality_defines_mask():
    records = [
        _record(0, 0, "x", [1]),
        _record(0, 1, "y", [1]),
        _record(0, 2, "z", [2]),
        _record(1, 0, "a", [3]),
        _record(1, 1, "a", [4]),
        _record(1, 2, "b", [5]),
    ]
    mask, receipt = derive_eligible_edges(records, 2, 3)
    np.testing.assert_array_equal(
        mask,
        [[False, True, True], [False, True, True]],
    )
    assert receipt["protocol"] == PROTOCOL
    assert receipt["ineligible_edges"] == 2
    assert receipt["token_equal_edges"] == 1
    assert receipt["decoded_text_equal_edges"] == 1
    assert receipt["token_text_disagreement_edges"] == 2
    assert receipt["equality_semantics"]["normalization"] is None
    assert receipt["mask_sha256"] == eligibility_sha256(mask, 2, 3)


def test_whitespace_and_case_are_not_normalized():
    records = [
        _record(0, 0, "Answer", [1]),
        _record(0, 1, "answer", [2]),
        _record(0, 2, "Answer ", [3]),
    ]
    mask, receipt = derive_eligible_edges(records, 1, 3)
    assert mask.all()
    assert receipt["ineligible_edges"] == 0


def test_pool_order_and_connected_eligibility_fail_closed():
    records = [
        _record(0, 0, "a", [1]),
        _record(0, 1, "b", [2]),
        _record(0, 2, "c", [3]),
    ]
    changed = copy.deepcopy(records)
    changed[1]["candidate_index"] = 2
    with pytest.raises(ValueError, match="order"):
        derive_eligible_edges(changed, 1, 3)
    disconnected = np.array([[True, False, False, False, False, True]])
    with pytest.raises(ValueError, match="disconnected"):
        validate_eligible_mask(disconnected, 1, 4, require_connected=True)
