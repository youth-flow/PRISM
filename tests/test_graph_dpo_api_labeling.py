import numpy as np
import pytest

from prism.graph_dpo.api_labeling import (
    apply_strict_adjudication,
    aggregate_ab_ba,
    build_acquisition_label_plan,
    build_ab_ba_request_plan,
    build_strict_adjudication_request,
    canonical_observation_id,
)


POOL_SHA = "a" * 64
NAMESPACE_SHA = "c" * 64


def request_plan(edges, phase="main"):
    rows = np.asarray(edges).tolist()
    observation_ids = [
        canonical_observation_id(
            POOL_SHA,
            edge,
            phase=phase,
            namespace_sha256=NAMESPACE_SHA,
            occurrence_index=index,
        )
        for index, edge in enumerate(rows)
    ]
    return build_ab_ba_request_plan(
        POOL_SHA,
        rows,
        phase=phase,
        model="gpt-6-luna",
        prompt_version="hh_pair_v1",
        observation_ids=observation_ids,
    )


def test_main_draws_are_independent_occurrences_even_for_the_same_edge():
    pilot = np.array([[0, 0, 1], [1, 0, 2]])
    methods = {
        "pilot_graph": np.array([[0, 0, 1], [2, 1, 3]]),
        "han_goyal_ma_v2_global": np.array([[1, 0, 2], [2, 1, 3]]),
        "uniform_global": np.array([[3, 0, 1], [0, 0, 1]]),
    }
    result = build_acquisition_label_plan(pilot, methods)
    assert result["main_observation_count"] == 6
    assert result["pilot_phase"] == "pilot"
    assert result["main_phase"] == "main"
    assert result["label_observation_keys"] == 8
    assert result["maximum_base_requests"] == 16
    assert result["maximum_requests_with_adjudication"] == 24
    assert result["main_references"]["pilot_graph"][0] != result["main_references"]["uniform_global"][1]
    assert result["per_method_main_sizes"] == {
        "pilot_graph": 2,
        "han_goyal_ma_v2_global": 2,
        "uniform_global": 2,
    }


def test_request_plan_is_method_blind_idempotent_and_has_both_orders():
    edges = np.array([[2, 1, 3], [0, 0, 1]])
    plan = request_plan(edges)
    replay = request_plan(edges)
    assert plan == replay
    assert len(plan) == 4
    assert {row["order"] for row in plan} == {"AB", "BA"}
    assert all("method" not in row for row in plan)
    assert len({row["request_id"] for row in plan}) == 4


@pytest.mark.parametrize(
    "ab,ba,label,consistent,adjudicate",
    [
        ("A", "B", 1.0, True, False),
        ("B", "A", 0.0, True, False),
        ("TIE", "TIE", None, True, True),
        ("A", "A", None, False, True),
        ("A", "TIE", 1.0, False, False),
    ],
)
def test_ab_ba_aggregation_maps_back_to_canonical_orientation(ab, ba, label, consistent, adjudicate):
    result = aggregate_ab_ba(ab, ba)
    assert result["canonical_left_label"] == label
    assert result["position_consistent"] is consistent
    assert result["requires_adjudication"] is adjudicate


def test_strict_adjudication_resolves_conflict_to_standard_binary_dpo_label():
    base = request_plan([[2, 1, 3]])
    conflict = aggregate_ab_ba("A", "A")
    request = build_strict_adjudication_request(base, "A", "A")
    replay = build_strict_adjudication_request(base, "A", "A")
    assert request == replay
    assert request["strict_binary"] is True
    assert request["idempotency_key"] == request["request_id"]
    assert request["candidate_a"] != request["candidate_b"]
    resolved = apply_strict_adjudication(conflict, "A", request=request)
    expected = 1.0 if request["order"] == "AB" else 0.0
    assert resolved["canonical_left_label"] == expected
    assert not resolved["requires_adjudication"]
    assert resolved["adjudication"]["request_id"] == request["request_id"]


def test_adjudication_identity_binds_evidence_and_rejects_crossed_replay():
    base = request_plan([[2, 1, 3]])
    first = build_strict_adjudication_request(base, "A", "A")
    changed = build_strict_adjudication_request(base, "B", "B")
    assert first["request_id"] != changed["request_id"]
    assert first["evidence_sha256"] != changed["evidence_sha256"]
    with pytest.raises(ValueError, match="does not bind"):
        apply_strict_adjudication(aggregate_ab_ba("B", "B"), "A", request=first)

    tampered = dict(first, candidate_a=first["candidate_b"], candidate_b=first["candidate_a"])
    with pytest.raises(ValueError, match="identity or prompt contract"):
        apply_strict_adjudication(aggregate_ab_ba("A", "A"), "A", request=tampered)


def test_adjudication_is_forbidden_when_two_base_votes_already_decide():
    base = request_plan([[2, 1, 3]])
    with pytest.raises(ValueError, match="must not be adjudicated"):
        build_strict_adjudication_request(base, "A", "B")
