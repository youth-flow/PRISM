import json
import math

import numpy as np
import pytest

from prism.graph_dpo.api_labeling import (
    build_ab_ba_request_plan,
    build_strict_adjudication_request,
    canonical_observation_id,
)
from prism.graph_dpo.api_runner import (
    API_KEY_ENV,
    CONSERVATIVE_MAX_INPUT_TOKENS,
    CONTINGENCY_PURPOSE,
    HARD_CAP_USD,
    MODEL,
    MAX_OUTPUT_TOKENS,
    PURPOSE,
    REVIEW_CEILING_USD,
    PROMPT_VERSION,
    build_bound_payload,
    build_payload,
    create_budget,
    dry_run_plan,
    labeling_profile,
    parse_structured_preference,
    require_api_key_environment,
    retryable_failure,
)


def response_for(preferred):
    return {"status": "completed", "output": [{"type": "message", "role": "assistant",
             "content": [{"type": "output_text", "text": json.dumps({"preferred": preferred})}]}]}


def test_profile_references_environment_without_secret_material():
    profile = labeling_profile()
    assert profile["model"] == "gpt-6-luna"
    assert profile["api_key_env"] == "OPENAI_API_KEY"
    assert profile["hard_cap_usd"] == 120
    assert profile["review_ceiling_usd"] == 108
    assert profile["conservative_max_input_tokens"] == 2000
    assert profile["max_output_tokens"] == 896
    assert all("sk-" not in str(value) for value in profile.values())
    with pytest.raises(RuntimeError):
        require_api_key_environment({})
    assert require_api_key_environment({API_KEY_ENV: "test-placeholder-not-a-real-key"}) is True


def test_payload_uses_responses_structured_output_and_strict_adjudication():
    conversation = [{"role": "user", "content": "Help"}]
    ordinary = build_payload(conversation, "first", "second")
    strict = build_payload(conversation, "first", "second", strict_binary=True)
    assert ordinary["model"] == MODEL
    assert ordinary["reasoning"] == {"effort": "medium"}
    assert ordinary["service_tier"] == "default" and ordinary["store"] is False
    assert ordinary["prompt_cache_options"] == {"mode": "explicit", "ttl": "30m"}
    assert ordinary["text"]["format"]["schema"]["properties"]["preferred"]["enum"] == ["A", "B", "TIE"]
    assert strict["text"]["format"]["schema"]["properties"]["preferred"]["enum"] == ["A", "B"]
    assert "api_key" not in json.dumps(ordinary).lower()


def test_planned_adjudication_binds_direction_and_strict_payload_hash():
    observation_id = canonical_observation_id(
        "a" * 64,
        [0, 0, 1],
        phase="main",
        namespace_sha256="c" * 64,
        occurrence_index=0,
    )
    base = build_ab_ba_request_plan(
        "a" * 64, np.array([[0, 0, 1]]), phase="main", model=MODEL,
        prompt_version=PROMPT_VERSION, observation_ids=[observation_id],
    )
    request = build_strict_adjudication_request(base, "A", "A")
    first = build_bound_payload(
        request, [{"role": "user", "content": "Help"}], {0: "left", 1: "right"}
    )
    replay = build_bound_payload(
        request, [{"role": "user", "content": "Help"}], {0: "left", 1: "right"}
    )
    assert first == replay
    assert first["payload"]["text"]["format"]["schema"]["properties"]["preferred"]["enum"] == ["A", "B"]
    swapped = build_bound_payload(
        request, [{"role": "user", "content": "Help"}], {0: "right", 1: "left"}
    )
    assert swapped["payload_sha256"] != first["payload_sha256"]
    tampered = dict(request, candidate_a=request["candidate_b"], candidate_b=request["candidate_a"])
    with pytest.raises(ValueError, match="candidate order"):
        build_bound_payload(
            tampered, [{"role": "user", "content": "Help"}], {0: "left", 1: "right"}
        )


def test_parser_accepts_only_one_schema_bound_output():
    assert parse_structured_preference(response_for("TIE")) == "TIE"
    assert parse_structured_preference(response_for("A"), strict_binary=True) == "A"
    with pytest.raises(ValueError):
        parse_structured_preference(response_for("TIE"), strict_binary=True)


def test_dry_run_maximum_for_new_protocol_fits_hard_cap():
    # Every with-replacement draw is a separate label observation.  Max input
    # The fixed-pool payload audit bounds every base/adjudication request below
    # 2,000 input tokens; 896 output tokens leave room for Luna reasoning and
    # the schema-bound answer while the all-retry envelope stays below $108.
    result = dry_run_plan(
        pilot_edges=1024,
        main_occurrences=26624,
        max_input_tokens=CONSERVATIVE_MAX_INPUT_TOKENS,
    )
    assert not result["network_calls_started"]
    assert result["label_observation_keys"] == 27648
    assert result["maximum_requests_with_adjudication"] == 82944
    assert result["maximum_attempts_including_retries"] == 165888
    assert math.isclose(result["worst_case_usd"], 107.495424, abs_tol=1e-9)
    assert result["worst_case_usd"] < REVIEW_CEILING_USD < HARD_CAP_USD


def test_dry_run_never_relies_on_manual_contingency_to_finish():
    # This plan is below $120 but above the $108 review stop.  It must be
    # rejected before execution rather than assume contingency approval.
    with pytest.raises(ValueError, match="review ceiling"):
        dry_run_plan(
            pilot_edges=30_000,
            main_occurrences=0,
            max_input_tokens=CONSERVATIVE_MAX_INPUT_TOKENS,
        )


def test_budget_reuses_existing_atomic_ledger_and_stops_labels_at_review_ceiling(tmp_path):
    budget = create_budget(tmp_path / "graph-labels.sqlite")
    state = budget.state()
    assert state["limits_usd"] == {
        "total": HARD_CAP_USD,
        PURPOSE: REVIEW_CEILING_USD,
        CONTINGENCY_PURPOSE: HARD_CAP_USD - REVIEW_CEILING_USD,
    }
    payload = build_payload([{"role": "user", "content": "x"}], "a", "b")
    assert budget.reserve("edge:AB:0", PURPOSE, MODEL, payload) is None
    assert budget.reserve("edge:AB:0", PURPOSE, MODEL, payload) is not None
    mutated = dict(payload, max_output_tokens=MAX_OUTPUT_TOKENS - 1)
    with pytest.raises(ValueError):
        budget.reserve("edge:AB:0", PURPOSE, MODEL, mutated)


@pytest.mark.parametrize("status,expected", [(400, False), (401, False), (429, True), (500, True), (503, True)])
def test_retry_policy_is_fail_closed_for_nontransient_http_errors(status, expected):
    assert retryable_failure(http_status=status) is expected
