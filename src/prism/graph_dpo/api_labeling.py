"""Pure planning helpers for shared API preference labels.

No function in this module performs network I/O or reads credentials.  It
builds a method-blind, idempotent request plan and resolves AB/BA judgments
to the binary label consumed identically by all standard-DPO arms.
"""
import hashlib
import json
import re

import numpy as np


PROTOCOL = "openai_pairwise_abba_occurrence_binary_v2"
OUTCOMES = {"A", "B", "TIE"}


def _sha256_json(value):
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _edges(value, name, *, allow_duplicates=False):
    edges = np.asarray(value, dtype=np.int64)
    if edges.ndim != 2 or edges.shape[1:] != (3,):
        raise ValueError(f"{name} must have shape (n,3)")
    if len(edges) and (np.any(edges < 0) or np.any(edges[:, 1] >= edges[:, 2])):
        raise ValueError(f"{name} must contain canonical nonnegative edges with left < right")
    if (not allow_duplicates
            and len({tuple(row) for row in edges.tolist()}) != len(edges)):
        raise ValueError(f"{name} contains duplicate edges")
    return edges


def build_acquisition_label_plan(pilot_edges, acquisition_by_method):
    """Plan independent label occurrences for pilot and every main draw."""
    pilot = _edges(pilot_edges, "pilot_edges")
    if not isinstance(acquisition_by_method, dict) or not acquisition_by_method:
        raise ValueError("acquisition_by_method must be a nonempty method mapping")
    methods = {}
    for method, manifest in acquisition_by_method.items():
        if not isinstance(method, str) or not method:
            raise ValueError("method names must be nonempty strings")
        methods[method] = _edges(
            manifest,
            f"acquisition_by_method[{method}]",
            allow_duplicates=True,
        )
    offsets, cursor = {}, 0
    for method, edges in methods.items():
        offsets[method] = np.arange(cursor, cursor + len(edges), dtype=np.int64)
        cursor += len(edges)
    main = np.vstack(list(methods.values()))
    return {
        "protocol": PROTOCOL,
        "pilot_edges": pilot,
        "pilot_phase": "pilot",
        "main_occurrence_edges": main,
        "main_observation_count": len(main),
        "main_phase": "main",
        "main_references": offsets,
        "per_method_main_sizes": {method: len(edges) for method, edges in methods.items()},
        "label_observation_keys": len(pilot) + len(main),
        "maximum_base_requests": 2 * (len(pilot) + len(main)),
        "maximum_requests_with_adjudication": 3 * (len(pilot) + len(main)),
    }


def canonical_edge_id(pool_sha256, edge, *, phase, protocol=PROTOCOL):
    """Return a stable identifier independent of method and response order."""
    if not isinstance(pool_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", pool_sha256):
        raise ValueError("pool_sha256 must be a lowercase SHA-256 hex digest")
    if phase not in ("pilot", "main"):
        raise ValueError("phase must be pilot or main")
    row = _edges(np.asarray(edge, dtype=np.int64).reshape(1, -1), "edge")[0]
    payload = f"{protocol}\0{pool_sha256}\0{phase}\0{row[0]}\0{row[1]}\0{row[2]}".encode()
    return hashlib.sha256(payload).hexdigest()


def canonical_observation_id(
    pool_sha256,
    edge,
    *,
    phase,
    namespace_sha256,
    occurrence_index,
    protocol=PROTOCOL,
):
    """Return a method-blind identity for one independently labeled draw."""
    edge_id = canonical_edge_id(pool_sha256, edge, phase=phase, protocol=protocol)
    if (
        not isinstance(namespace_sha256, str)
        or not re.fullmatch(r"[0-9a-f]{64}", namespace_sha256)
    ):
        raise ValueError("namespace_sha256 must be a lowercase SHA-256 digest")
    if type(occurrence_index) is not int or occurrence_index < 0:
        raise ValueError("occurrence_index must be a nonnegative integer")
    return hashlib.sha256(
        f"{protocol}\0observation\0{namespace_sha256}\0{edge_id}\0"
        f"{occurrence_index}".encode()
    ).hexdigest()


def build_ab_ba_request_plan(
    pool_sha256,
    occurrence_edges,
    *,
    phase,
    model,
    prompt_version,
    observation_ids=None,
):
    """Build two method-blind requests per independent occurrence."""
    edges = _edges(occurrence_edges, "occurrence_edges", allow_duplicates=True)
    if not isinstance(model, str) or not model:
        raise ValueError("model must be a nonempty string")
    if not isinstance(prompt_version, str) or not prompt_version:
        raise ValueError("prompt_version must be a nonempty string")
    if observation_ids is None:
        raise ValueError("Explicit selection-bound observation_ids are required")
    observations = list(observation_ids)
    if (
        len(observations) != len(edges)
        or len(set(observations)) != len(observations)
        or any(
            not isinstance(value, str)
            or not re.fullmatch(r"[0-9a-f]{64}", value)
            for value in observations
        )
    ):
        raise ValueError("observation_ids must be unique SHA-256 identities")
    requests = []
    for (prompt, left, right), observation_id in zip(edges.tolist(), observations):
        canonical_id = canonical_edge_id(
            pool_sha256, [prompt, left, right], phase=phase
        )
        for order, candidate_a, candidate_b in (
            ("AB", left, right), ("BA", right, left)
        ):
            material = (
                f"{observation_id}\0{order}\0{model}\0{prompt_version}"
            ).encode()
            request_id = hashlib.sha256(material).hexdigest()
            requests.append({
                "request_id": request_id,
                "idempotency_key": request_id,
                # ``edge_id`` remains the internal dispatch grouping key; in
                # v2 it is the occurrence identity, never the canonical edge.
                "edge_id": observation_id,
                "observation_id": observation_id,
                "canonical_edge_id": canonical_id,
                "phase": phase,
                "prompt_index": prompt,
                "canonical_left": left,
                "canonical_right": right,
                "order": order,
                "candidate_a": candidate_a,
                "candidate_b": candidate_b,
                "model": model,
                "prompt_version": prompt_version,
            })
    return requests


def aggregate_ab_ba(ab_outcome, ba_outcome):
    """Map two ordered judgments to a binary label or request adjudication."""
    ab = str(ab_outcome).upper()
    ba = str(ba_outcome).upper()
    if ab not in OUTCOMES or ba not in OUTCOMES:
        raise ValueError("outcomes must be A, B, or TIE")

    def vote(outcome, order):
        if outcome == "TIE":
            return 0.5
        if order == "AB":
            return 1.0 if outcome == "A" else 0.0
        return 0.0 if outcome == "A" else 1.0

    votes = (vote(ab, "AB"), vote(ba, "BA"))
    decisive = [value for value in votes if value in (0.0, 1.0)]
    if len(decisive) == 1:
        label = decisive[0]
    elif len(decisive) == 2 and decisive[0] == decisive[1]:
        label = decisive[0]
    else:
        label = None
    return {
        "canonical_left_label": label,
        "canonical_votes": votes,
        "ordered_outcomes": {"AB": ab, "BA": ba},
        "position_consistent": votes[0] == votes[1],
        "requires_adjudication": label is None,
        "protocol": PROTOCOL,
    }


def _base_request_pair(requests):
    if not isinstance(requests, (list, tuple)) or len(requests) != 2:
        raise ValueError("base_requests must contain exactly the AB and BA requests")
    if any(not isinstance(row, dict) for row in requests):
        raise ValueError("base requests must be mappings")
    by_order = {row.get("order"): row for row in requests}
    if set(by_order) != {"AB", "BA"}:
        raise ValueError("base requests must contain one AB and one BA request")
    ab, ba = by_order["AB"], by_order["BA"]
    common = (
        "edge_id", "observation_id", "canonical_edge_id",
        "phase", "prompt_index", "canonical_left",
        "canonical_right", "model", "prompt_version",
    )
    if any(ab.get(key) != ba.get(key) for key in common):
        raise ValueError("AB and BA requests do not describe the same observation")
    left, right = ab.get("canonical_left"), ab.get("canonical_right")
    if ((ab.get("candidate_a"), ab.get("candidate_b")) != (left, right)
            or (ba.get("candidate_a"), ba.get("candidate_b")) != (right, left)):
        raise ValueError("base request candidate order is inconsistent")
    for row in (ab, ba):
        request_id = row.get("request_id")
        if (not isinstance(request_id, str)
                or not re.fullmatch(r"[0-9a-f]{64}", request_id)
                or row.get("idempotency_key") != request_id):
            raise ValueError("base request identity is invalid")
    return ab, ba


def _adjudication_order(edge_id):
    material = hashlib.sha256(f"{PROTOCOL}\0adjudication-order\0{edge_id}".encode()).digest()
    return "AB" if material[0] & 1 == 0 else "BA"


def build_strict_adjudication_request(base_requests, ab_outcome, ba_outcome):
    """Plan one evidence-bound, idempotent strict-binary third request.

    The order is a deterministic hash of the method-blind edge identifier.  A
    replay with the same two base results therefore produces the same request,
    while changed evidence produces a different request identity rather than
    silently reusing an incompatible cached answer.
    """
    ab_request, ba_request = _base_request_pair(base_requests)
    aggregate = aggregate_ab_ba(ab_outcome, ba_outcome)
    if aggregate["requires_adjudication"] is not True:
        raise ValueError("A decisive AB/BA aggregate must not be adjudicated")
    evidence = {
        "AB": {
            "request_id": ab_request["request_id"],
            "outcome": aggregate["ordered_outcomes"]["AB"],
        },
        "BA": {
            "request_id": ba_request["request_id"],
            "outcome": aggregate["ordered_outcomes"]["BA"],
        },
    }
    evidence_sha256 = _sha256_json(evidence)
    order = _adjudication_order(ab_request["edge_id"])
    left, right = ab_request["canonical_left"], ab_request["canonical_right"]
    candidate_a, candidate_b = (left, right) if order == "AB" else (right, left)
    prompt_contract = {
        "edge_id": ab_request["edge_id"],
        "observation_id": ab_request["observation_id"],
        "canonical_edge_id": ab_request["canonical_edge_id"],
        "phase": ab_request["phase"],
        "prompt_index": ab_request["prompt_index"],
        "canonical_left": left,
        "canonical_right": right,
        "order": order,
        "candidate_a": candidate_a,
        "candidate_b": candidate_b,
        "model": ab_request["model"],
        "prompt_version": ab_request["prompt_version"],
        "strict_binary": True,
    }
    prompt_contract_sha256 = _sha256_json(prompt_contract)
    identity = {
        "protocol": PROTOCOL,
        "request_type": "strict_binary_adjudication",
        "prompt_contract_sha256": prompt_contract_sha256,
        "evidence_sha256": evidence_sha256,
    }
    request_id = _sha256_json(identity)
    return {
        "request_id": request_id,
        "idempotency_key": request_id,
        "request_type": "strict_binary_adjudication",
        "strict_binary": True,
        "edge_id": ab_request["edge_id"],
        "observation_id": ab_request["observation_id"],
        "canonical_edge_id": ab_request["canonical_edge_id"],
        "phase": ab_request["phase"],
        "prompt_index": ab_request["prompt_index"],
        "canonical_left": left,
        "canonical_right": right,
        "order": order,
        "candidate_a": candidate_a,
        "candidate_b": candidate_b,
        "model": ab_request["model"],
        "prompt_version": ab_request["prompt_version"],
        "prompt_contract_sha256": prompt_contract_sha256,
        "evidence": evidence,
        "evidence_sha256": evidence_sha256,
    }


def apply_strict_adjudication(aggregate, outcome, *, request):
    """Resolve an aggregate only with its planned, evidence-bound request."""
    if not isinstance(aggregate, dict) or aggregate.get("requires_adjudication") is not True:
        raise ValueError("aggregate does not require adjudication")
    result = str(outcome).upper()
    if result not in {"A", "B"}:
        raise ValueError("adjudication outcome must be binary A/B")
    if (not isinstance(request, dict)
            or request.get("request_type") != "strict_binary_adjudication"
            or request.get("strict_binary") is not True
            or not isinstance(request.get("request_id"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", request["request_id"])
            or request.get("idempotency_key") != request["request_id"]):
        raise ValueError("A planned strict-binary adjudication request is required")
    evidence = request.get("evidence")
    if (not isinstance(evidence, dict)
            or set(evidence) != {"AB", "BA"}
            or any(not isinstance(value, dict) for value in evidence.values())
            or request.get("evidence_sha256") != _sha256_json(evidence)
            or {key: value.get("outcome") for key, value in evidence.items()}
               != aggregate.get("ordered_outcomes")):
        raise ValueError("Adjudication request does not bind this AB/BA evidence")
    order = request.get("order")
    if order != _adjudication_order(request.get("edge_id")):
        raise ValueError("Adjudication request order is not the frozen hash order")
    prompt_contract = {
        "edge_id": request.get("edge_id"),
        "observation_id": request.get("observation_id"),
        "canonical_edge_id": request.get("canonical_edge_id"),
        "phase": request.get("phase"),
        "prompt_index": request.get("prompt_index"),
        "canonical_left": request.get("canonical_left"),
        "canonical_right": request.get("canonical_right"),
        "order": order,
        "candidate_a": request.get("candidate_a"),
        "candidate_b": request.get("candidate_b"),
        "model": request.get("model"),
        "prompt_version": request.get("prompt_version"),
        "strict_binary": True,
    }
    prompt_contract_sha256 = _sha256_json(prompt_contract)
    identity = {
        "protocol": PROTOCOL,
        "request_type": "strict_binary_adjudication",
        "prompt_contract_sha256": prompt_contract_sha256,
        "evidence_sha256": request["evidence_sha256"],
    }
    if (request.get("prompt_contract_sha256") != prompt_contract_sha256
            or request["request_id"] != _sha256_json(identity)):
        raise ValueError("Adjudication request identity or prompt contract was modified")
    if order == "AB":
        label = 1.0 if result == "A" else 0.0
    else:
        label = 0.0 if result == "A" else 1.0
    resolved = dict(aggregate)
    resolved.update(
        canonical_left_label=label,
        requires_adjudication=False,
        adjudication={
            "outcome": result,
            "order": order,
            "request_id": request["request_id"],
            "evidence_sha256": request["evidence_sha256"],
        },
    )
    return resolved
