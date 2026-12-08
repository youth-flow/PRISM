"""Crash-safe local export/dispatch/import for graph-DPO API labels.

The committed experiment remains plan-only.  This module does not read a
credential or start a request unless :func:`dispatch_label_packet` receives
``execute=True``.  Paid dispatch reuses :class:`prism.api_budget.USDBudget` and
``BudgetTransport`` so every HTTP attempt is admitted, cached, and settled
before its append-only result record is written.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
from threading import Lock, RLock
from urllib.error import HTTPError, URLError

from prism.api_budget import (
    PRICE_DATE, BudgetExceeded, BudgetTransport, DispatchPaused, USDBudget,
    request_reservation, usage_micro_usd,
)
from prism.io import digest, dump

from .api_labeling import (
    PROTOCOL as LABEL_PROTOCOL,
    aggregate_ab_ba,
    apply_strict_adjudication,
    build_ab_ba_request_plan,
    build_strict_adjudication_request,
)
from .api_runner import (
    API_KEY_ENV,
    CONSERVATIVE_MAX_INPUT_TOKENS,
    ENDPOINT,
    HARD_CAP_USD,
    MAX_ATTEMPTS,
    MODEL,
    PROMPT_VERSION,
    PURPOSE,
    REVIEW_CEILING_USD,
    build_bound_payload,
    create_budget,
    labeling_profile,
    parse_structured_preference,
    require_api_key_environment,
    retryable_failure,
    worst_case_cost_usd,
)


PACKET_PROTOCOL = "graph_dpo_openai_occurrence_label_packet_v2"
RESULT_PROTOCOL = "graph_dpo_openai_occurrence_label_result_v2"
IMPORT_PROTOCOL = "graph_dpo_binary_occurrence_label_import_v2"
SETTLEMENT_PROTOCOL = "graph_dpo_phase_settlement_evidence_v1"
API_AUTHORIZATION_PROTOCOL = "graph_dpo_plan_api_dispatch_authorization_v1"
LEDGER_CONTRACT_PROTOCOL = "graph_dpo_shared_api_ledger_contract_v1"
TIMEOUT_SECONDS = 180
_SHA256 = re.compile(r"[0-9a-f]{64}")
_RESULT_LOCKS = {}
_RESULT_LOCKS_GUARD = Lock()


class IncompleteLabelResults(RuntimeError):
    """Raised when an import or resume lacks a decisive saved observation."""


def _sha256_json(value):
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_immutable(path, value):
    """Write a JSON artifact once, accepting only a byte-equivalent replay."""
    target = Path(path)
    if target.exists():
        existing = json.loads(target.read_text(encoding="utf-8"))
        if existing != value:
            raise FileExistsError(f"Refusing to replace immutable artifact: {target}")
        return existing
    dump(target, value)
    return value


def _prompt_record(prompt_records, prompt_index):
    if not isinstance(prompt_records, dict) or prompt_index not in prompt_records:
        raise ValueError(f"Missing prompt record {prompt_index}")
    row = prompt_records[prompt_index]
    if not isinstance(row, dict) or set(row) != {"conversation", "candidate_responses"}:
        raise ValueError("Each prompt record needs only conversation and candidate_responses")
    conversation, responses = row["conversation"], row["candidate_responses"]
    if not isinstance(conversation, list) or not conversation or not isinstance(responses, dict):
        raise ValueError("Invalid prompt conversation or candidate response mapping")
    return conversation, responses


def export_label_packet(
    path,
    *,
    pool_sha256,
    phase,
    edges,
    prompt_records,
    observation_ids=None,
):
    """Freeze exact AB/BA payloads for one ``pilot`` or ``main`` namespace.

    ``prompt_records`` maps integer prompt indices to ``conversation`` and an
    integer-keyed ``candidate_responses`` mapping.  Only the two responses used
    by each edge are copied into the packet context; no credential is read.
    """
    if observation_ids is None or len(observation_ids) != len(edges):
        raise ValueError("Explicit selection observation_ids are required")
    ordered = sorted(
        zip(observation_ids, edges), key=lambda item: item[0]
    )
    ordered_ids = [item[0] for item in ordered]
    ordered_edges = [item[1] for item in ordered]
    requests = build_ab_ba_request_plan(
        pool_sha256, ordered_edges, phase=phase, model=MODEL,
        prompt_version=PROMPT_VERSION, observation_ids=ordered_ids,
    )
    contexts, bound_requests = [], []
    for offset in range(0, len(requests), 2):
        pair = requests[offset:offset + 2]
        first = pair[0]
        conversation, responses = _prompt_record(prompt_records, first["prompt_index"])
        left, right = first["canonical_left"], first["canonical_right"]
        if (left not in responses or right not in responses
                or not isinstance(responses[left], str)
                or not isinstance(responses[right], str)):
            raise ValueError("Frozen edge candidate responses are missing or non-text")
        context = {
            "edge_id": first["edge_id"],
            "observation_id": first["observation_id"],
            "canonical_edge_id": first["canonical_edge_id"],
            "prompt_index": first["prompt_index"],
            "canonical_left": left,
            "canonical_right": right,
            "conversation": conversation,
            "candidate_responses": [
                {"candidate_index": left, "text": responses[left]},
                {"candidate_index": right, "text": responses[right]},
            ],
        }
        contexts.append(context)
        for request in pair:
            bound_requests.append({
                "request": request,
                "bound": build_bound_payload(request, conversation, responses),
            })
    body = {
        "schema_version": 2,
        "protocol": PACKET_PROTOCOL,
        "label_protocol": LABEL_PROTOCOL,
        "pool_sha256": pool_sha256,
        "phase": phase,
        "profile": labeling_profile(),
        "contexts": contexts,
        "requests": bound_requests,
    }
    packet = {**body, "packet_id": _sha256_json(body)}
    _validate_packet(packet)
    return _write_immutable(path, packet)


def _context_responses(context):
    rows = context.get("candidate_responses")
    if not isinstance(rows, list) or len(rows) != 2:
        raise ValueError("Packet context must contain exactly two candidate responses")
    responses = {}
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"candidate_index", "text"}
                or type(row["candidate_index"]) is not int
                or not isinstance(row["text"], str)
                or row["candidate_index"] in responses):
            raise ValueError("Invalid packet candidate response")
        responses[row["candidate_index"]] = row["text"]
    return responses


def _validate_packet(packet):
    required = {
        "schema_version", "protocol", "label_protocol", "pool_sha256", "phase",
        "profile", "contexts", "requests", "packet_id",
    }
    if not isinstance(packet, dict) or set(packet) != required:
        raise ValueError("Invalid graph label packet keys")
    body = {key: packet[key] for key in packet if key != "packet_id"}
    if (packet["schema_version"] != 2 or packet["protocol"] != PACKET_PROTOCOL
            or packet["label_protocol"] != LABEL_PROTOCOL
            or packet["phase"] not in {"pilot", "main"}
            or packet["profile"] != labeling_profile()
            or not isinstance(packet["pool_sha256"], str)
            or not _SHA256.fullmatch(packet["pool_sha256"])
            or packet["packet_id"] != _sha256_json(body)):
        raise ValueError("Graph label packet identity or frozen profile changed")
    contexts = packet["contexts"]
    if not isinstance(contexts, list) or not contexts:
        raise ValueError("Graph label packet needs at least one context")
    edge_ids, expected_requests = set(), []
    for context in contexts:
        expected = {
            "edge_id", "observation_id", "canonical_edge_id", "prompt_index",
            "canonical_left", "canonical_right",
            "conversation", "candidate_responses",
        }
        if not isinstance(context, dict) or set(context) != expected:
            raise ValueError("Invalid graph label context keys")
        edge_id = context["edge_id"]
        prompt, left, right = (context["prompt_index"], context["canonical_left"],
                               context["canonical_right"])
        if (not isinstance(edge_id, str) or not _SHA256.fullmatch(edge_id)
                or context["observation_id"] != edge_id
                or not _SHA256.fullmatch(str(context["canonical_edge_id"]))
                or edge_id in edge_ids or type(prompt) is not int or prompt < 0
                or type(left) is not int or type(right) is not int
                or left < 0 or left >= right or not isinstance(context["conversation"], list)
                or not context["conversation"]):
            raise ValueError("Invalid or duplicate graph label context")
        edge_ids.add(edge_id)
        responses = _context_responses(context)
        if set(responses) != {left, right}:
            raise ValueError("Packet context candidates do not match its canonical edge")
        pair = build_ab_ba_request_plan(
            packet["pool_sha256"], [[prompt, left, right]], phase=packet["phase"],
            model=MODEL, prompt_version=PROMPT_VERSION,
            observation_ids=[context["observation_id"]],
        )
        if any(
            row["edge_id"] != edge_id
            or row["canonical_edge_id"] != context["canonical_edge_id"]
            for row in pair
        ):
            raise ValueError("Packet context edge identity changed")
        for request in pair:
            expected_requests.append({
                "request": request,
                "bound": build_bound_payload(
                    request, context["conversation"], responses,
                ),
            })
    if packet["requests"] != expected_requests:
        raise ValueError("Packet requests or exact payload hashes changed")
    return packet


def load_label_packet(path):
    packet = json.loads(Path(path).read_text(encoding="utf-8"))
    return _validate_packet(packet)


def _dispatch_id(packet, request_id, attempt):
    return f"graph-label/{packet['phase']}/{packet['packet_id']}/{request_id}/{attempt}"


def _wire_idempotency_key(dispatch_id):
    return hashlib.sha256(dispatch_id.encode()).hexdigest()


def _load_result_records(path, packet):
    target = Path(path)
    records = []
    if not target.exists():
        return records
    with target.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"Invalid result JSONL line {number}") from exc
            if (not isinstance(row, dict) or row.get("protocol") != RESULT_PROTOCOL
                    or row.get("packet_id") != packet["packet_id"]
                    or row.get("phase") != packet["phase"]):
                raise ValueError("Result ledger contains another packet or protocol")
            request, attempt = row.get("request"), row.get("attempt")
            if (not isinstance(request, dict) or not isinstance(request.get("request_id"), str)
                    or not _SHA256.fullmatch(request["request_id"])
                    or type(attempt) is not int or not 0 <= attempt < MAX_ATTEMPTS
                    or row.get("dispatch_id") != _dispatch_id(packet, request["request_id"], attempt)
                    or row.get("edge_id") != request.get("edge_id")
                    or row.get("observation_id") != request.get("observation_id")
                    or row.get("canonical_edge_id") != request.get("canonical_edge_id")
                    or not isinstance(row.get("payload_sha256"), str)
                    or not _SHA256.fullmatch(row["payload_sha256"])
                    or row.get("outcome") not in {None, "A", "B", "TIE"}
                    or not isinstance(row.get("error"), (dict, type(None)))
                    or not isinstance(row.get("budget_receipt"), dict)
                    or row["budget_receipt"].get("dispatch_id") != row.get("dispatch_id")
                    or row["budget_receipt"].get("wire_idempotency_key")
                    != _wire_idempotency_key(row.get("dispatch_id", ""))
                    or (row.get("response_sha256") is not None
                        and (not isinstance(row["response_sha256"], str)
                             or not _SHA256.fullmatch(row["response_sha256"])))):
                raise ValueError("Invalid graph label result record")
            if request.get("strict_binary") is True and row.get("outcome") == "TIE":
                raise ValueError("Strict adjudication cannot save a tie")
            records.append(row)
    seen = set()
    for row in records:
        key = (row["request"]["request_id"], row["attempt"])
        if key in seen:
            raise ValueError("Duplicate request attempt in append-only result ledger")
        seen.add(key)
    _validate_records_against_packet(packet, records)
    return records


def _validate_records_against_packet(packet, records):
    base = {
        row["request"]["request_id"]: row
        for row in packet["requests"]
    }
    deferred = []
    for row in records:
        planned = base.get(row["request"]["request_id"])
        if planned is None:
            deferred.append(row)
            continue
        if (row["request"] != planned["request"]
                or row["payload_sha256"] != planned["bound"]["payload_sha256"]):
            raise ValueError("Saved base result does not bind its frozen packet payload")
    expected_strict = {}
    for ab, ba in _base_pairs(packet):
        ab_row, ba_row = _successful(records, ab["request_id"]), _successful(records, ba["request_id"])
        if ab_row is None or ba_row is None:
            continue
        aggregate = aggregate_ab_ba(ab_row["outcome"], ba_row["outcome"])
        if not aggregate["requires_adjudication"]:
            continue
        request = build_strict_adjudication_request(
            [ab, ba], ab_row["outcome"], ba_row["outcome"],
        )
        context = _context_for(packet, request["edge_id"])
        bound = build_bound_payload(
            request, context["conversation"], _context_responses(context),
        )
        expected_strict[request["request_id"]] = (request, bound)
    for row in deferred:
        expected = expected_strict.get(row["request"]["request_id"])
        if expected is None:
            raise ValueError("Result ledger contains an unplanned request identity")
        request, bound = expected
        if row["request"] != request or row["payload_sha256"] != bound["payload_sha256"]:
            raise ValueError("Saved adjudication does not bind its frozen evidence and payload")


def _result_lock(path):
    key = os.path.normcase(str(Path(path).resolve()))
    with _RESULT_LOCKS_GUARD:
        return _RESULT_LOCKS.setdefault(key, RLock())


def _append_record(path, record):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)
    with _result_lock(target):
        with target.open("a", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
            stream.flush()
            os.fsync(stream.fileno())


def _validate_budget_records(budget, records):
    """Bind every append-only record to its authoritative SQLite dispatch."""
    with budget.transaction() as db:
        for row in records:
            saved = db.execute(
                "SELECT purpose,model,status,response,request_id FROM dispatch WHERE id=?",
                (row["dispatch_id"],),
            ).fetchone()
            if saved is None or saved[:2] != (PURPOSE, MODEL):
                raise ValueError("Result record is missing from the matching USD ledger")
            purpose, model, status, response, provider_request_id = saved
            del purpose, model
            received = row["outcome"] is not None or (
                row["error"] and row["error"].get("type") == "malformed_response"
            )
            if received:
                if status != "completed" or response is None:
                    raise ValueError("Received result is not completed in the USD ledger")
                data = json.loads(response)
                _validate_authoritative_completed_result(
                    row, data, provider_request_id,
                )
            elif status not in {"reserved", "uncertain", "failed_no_charge"}:
                raise ValueError("Failed result has an invalid USD ledger status")


def _validate_authoritative_completed_result(
    result, response, provider_request_id,
):
    if (
        _sha256_json(response) != result["response_sha256"]
        or provider_request_id != result["provider_request_id"]
        or response.get("id") != result["response_id"]
        or response.get("usage", {}) != result["usage"]
    ):
        raise ValueError("Provider response identity changed across result ledgers")
    try:
        parsed = parse_structured_preference(
            response,
            strict_binary=result["request"].get("strict_binary") is True,
        )
    except ValueError:
        if (
            result["outcome"] is not None
            or result["error"]
            != {"type": "malformed_response", "retryable": True}
        ):
            raise ValueError(
                "Saved result does not match its malformed provider response"
            )
        return None, "malformed_response"
    if result["outcome"] != parsed or result["error"] is not None:
        raise ValueError("Saved result outcome differs from provider response")
    return parsed, "valid_preference"


def _result_record(packet, request, bound, attempt, receipt, *, outcome=None,
                   response=None, provider_request_id=None, error=None):
    value = {
        "protocol": RESULT_PROTOCOL,
        "packet_id": packet["packet_id"],
        "phase": packet["phase"],
        "edge_id": request["edge_id"],
        "observation_id": request["observation_id"],
        "canonical_edge_id": request["canonical_edge_id"],
        "request": request,
        "attempt": attempt,
        "dispatch_id": _dispatch_id(packet, request["request_id"], attempt),
        "payload_sha256": bound["payload_sha256"],
        "outcome": outcome,
        "error": error,
        "provider_request_id": provider_request_id,
        "response_id": response.get("id") if isinstance(response, dict) else None,
        "response_sha256": _sha256_json(response) if isinstance(response, dict) else None,
        "usage": response.get("usage", {}) if isinstance(response, dict) else {},
        "budget_receipt": receipt,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    # Defense in depth: neither packet nor receipt has any credential field.
    if API_KEY_ENV.lower() in json.dumps(value, ensure_ascii=False).lower():
        raise ValueError("Credential environment name leaked into result record")
    return value


def _successful(records, request_id):
    matches = [row for row in records
               if row["request"]["request_id"] == request_id and row["outcome"] is not None]
    if len(matches) > 1:
        raise ValueError("A request has multiple successful append-only outcomes")
    return matches[0] if matches else None


def _context_for(packet, edge_id):
    matches = [row for row in packet["contexts"] if row["edge_id"] == edge_id]
    if len(matches) != 1:
        raise ValueError("Request does not have exactly one packet context")
    return matches[0]


def _dispatch_request(packet, request, context, budget_transport, key, result_path,
                      records, timeout_seconds):
    responses = _context_responses(context)
    bound = build_bound_payload(request, context["conversation"], responses)
    saved = _successful(records, request["request_id"])
    if saved is not None:
        if saved["request"] != request or saved["payload_sha256"] != bound["payload_sha256"]:
            raise ValueError("Saved result does not bind the current request payload")
        return saved["outcome"]
    prior = sorted(
        (row for row in records if row["request"]["request_id"] == request["request_id"]),
        key=lambda row: row["attempt"],
    )
    if [row["attempt"] for row in prior] != list(range(len(prior))):
        raise ValueError("Saved request attempts are not a contiguous prefix")
    if any(not row["error"].get("retryable", False) for row in prior):
        raise RuntimeError("Saved request has an uncertain/nonretryable failure; inspect before resuming")
    for attempt in range(len(prior), MAX_ATTEMPTS):
        dispatch_id = _dispatch_id(packet, request["request_id"], attempt)
        call = budget_transport.for_call(
            dispatch_id,
            idempotency_key=_wire_idempotency_key(dispatch_id),
        )
        try:
            response, provider_request_id = call(
                ENDPOINT, bound["payload"], key, timeout_seconds,
            )
        except (BudgetExceeded, DispatchPaused):
            # Admission failed before an HTTP request.  Keep this out of the
            # response ledger; the SQLite budget/control state is authoritative.
            raise
        except HTTPError as exc:
            retryable = retryable_failure(http_status=int(exc.code))
            row = _result_record(
                packet, request, bound, attempt, call.receipt,
                provider_request_id=(exc.headers or {}).get("x-request-id"),
                error={"type": "http_error", "status": int(exc.code),
                       "retryable": retryable},
            )
            _append_record(result_path, row)
            records.append(row)
            if retryable:
                continue
            raise RuntimeError("Nonretryable API response; no further request was sent") from exc
        except (URLError, TimeoutError, ConnectionError, OSError) as exc:
            row = _result_record(
                packet, request, bound, attempt, call.receipt,
                error={"type": "billing_uncertain_transport_failure", "retryable": False},
            )
            _append_record(result_path, row)
            records.append(row)
            raise RuntimeError("Transport outcome is billing-uncertain; no automatic retry") from exc
        except Exception as exc:
            row = _result_record(
                packet, request, bound, attempt, call.receipt,
                error={"type": "dispatch_or_settlement_failure", "retryable": False},
            )
            _append_record(result_path, row)
            records.append(row)
            raise RuntimeError("Dispatch/settlement failed; inspect the USD ledger") from exc
        strict = request.get("strict_binary") is True
        try:
            outcome = parse_structured_preference(response, strict_binary=strict)
        except ValueError:
            row = _result_record(
                packet, request, bound, attempt, call.receipt, response=response,
                provider_request_id=provider_request_id,
                error={"type": "malformed_response", "retryable": True},
            )
            _append_record(result_path, row)
            records.append(row)
            continue
        row = _result_record(
            packet, request, bound, attempt, call.receipt, outcome=outcome,
            response=response, provider_request_id=provider_request_id,
        )
        _append_record(result_path, row)
        records.append(row)
        return outcome
    raise RuntimeError(f"Request exhausted its {MAX_ATTEMPTS} budgeted attempts")


def _base_pairs(packet):
    pairs = []
    for offset in range(0, len(packet["requests"]), 2):
        rows = packet["requests"][offset:offset + 2]
        by_order = {row["request"]["order"]: row["request"] for row in rows}
        if set(by_order) != {"AB", "BA"}:
            raise ValueError("Packet base requests are not AB/BA pairs")
        pairs.append((by_order["AB"], by_order["BA"]))
    return pairs


def _resolved_edge(packet, pair, records):
    ab, ba = pair
    ab_row, ba_row = _successful(records, ab["request_id"]), _successful(records, ba["request_id"])
    if ab_row is None or ba_row is None:
        raise IncompleteLabelResults(f"Missing AB/BA result for edge {ab['edge_id']}")
    if ab_row["request"] != ab or ba_row["request"] != ba:
        raise ValueError("Saved base request metadata changed")
    aggregate = aggregate_ab_ba(ab_row["outcome"], ba_row["outcome"])
    adjudication_request = None
    if aggregate["requires_adjudication"]:
        adjudication_request = build_strict_adjudication_request(
            [ab, ba], ab_row["outcome"], ba_row["outcome"],
        )
        strict = _successful(records, adjudication_request["request_id"])
        if strict is None:
            raise IncompleteLabelResults(f"Missing strict adjudication for edge {ab['edge_id']}")
        if strict["request"] != adjudication_request:
            raise ValueError("Saved adjudication request does not bind the base evidence")
        aggregate = apply_strict_adjudication(
            aggregate, strict["outcome"], request=adjudication_request,
        )
    return aggregate, adjudication_request


def label_status(packet_path, result_path, ledger_path=None):
    """Inspect packet/result/budget progress without credentials or network I/O."""
    packet = load_label_packet(packet_path)
    records = _load_result_records(result_path, packet)
    complete, pending, adjudications = 0, 0, 0
    for pair in _base_pairs(packet):
        try:
            aggregate, request = _resolved_edge(packet, pair, records)
        except IncompleteLabelResults:
            pending += 1
            continue
        if aggregate["canonical_left_label"] not in (0.0, 1.0):
            raise ValueError("Completed edge does not have a binary label")
        complete += 1
        adjudications += request is not None
    budget = None
    if ledger_path is not None and Path(ledger_path).exists():
        opened = USDBudget.open_existing(ledger_path)
        _validate_budget_records(opened, records)
        budget = opened.state()
    return {
        "packet_id": packet["packet_id"],
        "phase": packet["phase"],
        "network_calls_started": False,
        "label_observation_keys": len(packet["contexts"]),
        "completed_edges": complete,
        "pending_edges": pending,
        "saved_adjudications": adjudications,
        "saved_successful_requests": sum(row["outcome"] is not None for row in records),
        "saved_result_records": len(records),
        "ledger_present": budget is not None,
        "budget": budget,
        "worst_case_usd": worst_case_cost_usd(
            len(packet["contexts"]),
            max_input_tokens=CONSERVATIVE_MAX_INPUT_TOKENS,
        ),
    }


def _logical_plan_paths(plan):
    raw_root = plan.get("run_root")
    if not isinstance(raw_root, str) or not raw_root:
        raise ValueError("Plan-bound API dispatch requires a run_root")
    posix_root = PurePosixPath(raw_root)
    if posix_root.is_absolute() and ".." not in posix_root.parts:
        label_root = posix_root / "labels"
        return {
            "root": str(posix_root),
            "shared_ledger": str(label_root / "api_budget.sqlite"),
            "sidecar": str(label_root / "api_budget.contract.json"),
        }
    native_root = Path(raw_root)
    if native_root.is_absolute() and ".." not in native_root.parts:
        label_root = native_root / "labels"
        return {
            "root": str(native_root),
            "shared_ledger": str(label_root / "api_budget.sqlite"),
            "sidecar": str(label_root / "api_budget.contract.json"),
        }
    raise ValueError("Plan-bound API dispatch requires an absolute logical run_root")


def _plan_phase_paths(plan, phase, *, physical_run_root=None):
    if phase not in {"pilot", "main"}:
        raise ValueError("phase must be pilot or main")
    if plan.get("experiment_protocol") != "hh_fixed_pool_graph_dpo_continuation_v3":
        raise RuntimeError(
            "The current source executes only continuation v3; use the archived "
            "r2 source for v2 audit/replay"
        )
    logical = _logical_plan_paths(plan)
    if physical_run_root is None:
        root = Path(plan["run_root"])
        if not root.is_absolute():
            raise ValueError(
                "This platform requires an absolute --physical-run-root mirror"
            )
    else:
        root = Path(physical_run_root)
        if not root.is_absolute():
            raise ValueError("physical_run_root must be an absolute native path")
        root = root.resolve()
    label_root = root / "labels"
    phase_root = label_root / phase
    return {
        "root": root,
        "logical_root": logical["root"],
        "packet": phase_root / "packet.json",
        "results": phase_root / "results.jsonl",
        "shared_ledger": label_root / "api_budget.sqlite",
        "export_stage": (
            "pilot_label_export" if phase == "pilot" else "main_label_export"
        ),
        "import_stage": (
            "pilot_label_import" if phase == "pilot" else "main_label_import"
        ),
        "expected_observations": 1024 if phase == "pilot" else 26624,
    }


def _expected_plan_ledger_contract(plan):
    logical = _logical_plan_paths(plan)
    body = {
        "schema_version": 1,
        "protocol": LEDGER_CONTRACT_PROTOCOL,
        "plan_sha256": plan["plan_sha256"],
        "experiment_protocol": plan["experiment_protocol"],
        "run_root": logical["root"],
        "ledger_path": logical["shared_ledger"],
        "sidecar_path": logical["sidecar"],
        "model": MODEL,
        "purpose": PURPOSE,
        "review_ceiling_usd": REVIEW_CEILING_USD,
        "hard_cap_usd": HARD_CAP_USD,
        "price_date": PRICE_DATE,
    }
    return {**body, "ledger_id": _sha256_json(body)}


def _label_artifacts_exist(root):
    labels = Path(root) / "labels"
    names = ("packet.json", "results.jsonl", "settlement.json", "labels.json")
    return any((labels / phase / name).exists()
               for phase in ("pilot", "main") for name in names)


def initialize_plan_api_ledger(plan, *, physical_run_root=None):
    """Create the one v3 USD ledger before any label packet is published."""
    from .orchestrator import validate_plan

    validate_plan(plan)
    contract = _expected_plan_ledger_contract(plan)
    paths = _plan_phase_paths(
        plan, "pilot", physical_run_root=physical_run_root,
    )
    ledger = paths["shared_ledger"]
    sidecar = ledger.with_name("api_budget.contract.json")
    if ledger.exists() or sidecar.exists():
        if not ledger.is_file() or not sidecar.is_file():
            raise RuntimeError("Canonical API ledger/sidecar pair is incomplete")
        return verify_plan_api_ledger(
            plan, physical_run_root=physical_run_root,
        )
    if _label_artifacts_exist(paths["root"]):
        raise RuntimeError(
            "Refusing to recreate a missing canonical ledger after label artifacts exist"
        )
    budget = create_budget(ledger)
    with budget.transaction() as db:
        db.execute(
            "CREATE TABLE graph_dpo_ledger_contract ("
            "singleton INTEGER PRIMARY KEY CHECK(singleton=1),"
            "ledger_id TEXT NOT NULL,plan_sha256 TEXT NOT NULL,"
            "contract_json TEXT NOT NULL)"
        )
        db.execute(
            "INSERT INTO graph_dpo_ledger_contract VALUES (1,?,?,?)",
            (
                contract["ledger_id"], plan["plan_sha256"],
                json.dumps(contract, ensure_ascii=False, sort_keys=True),
            ),
        )
    _write_immutable(sidecar, contract)
    return verify_plan_api_ledger(
        plan, physical_run_root=physical_run_root,
    )


def verify_plan_api_ledger(
    plan, ledger_path=None, *, physical_run_root=None,
):
    """Verify the canonical sidecar, generic USD contract, and DB identity."""
    from .orchestrator import validate_plan

    validate_plan(plan)
    expected = _expected_plan_ledger_contract(plan)
    paths = _plan_phase_paths(
        plan, "pilot", physical_run_root=physical_run_root,
    )
    canonical = paths["shared_ledger"].resolve()
    if ledger_path is not None and Path(ledger_path).resolve() != canonical:
        raise ValueError("v3 label work requires the canonical shared USD ledger")
    sidecar = canonical.with_name("api_budget.contract.json")
    if not canonical.is_file() or not sidecar.is_file():
        if _label_artifacts_exist(paths["root"]):
            raise RuntimeError(
                "Canonical API ledger/sidecar is missing after label artifacts exist"
            )
        raise FileNotFoundError("Canonical API ledger/sidecar has not been initialized")
    if json.loads(sidecar.read_text(encoding="utf-8")) != expected:
        raise ValueError("Canonical API ledger sidecar changed")
    budget = USDBudget.open_existing(canonical)
    with budget.transaction() as db:
        exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='graph_dpo_ledger_contract'"
        ).fetchone()
        row = (
            db.execute(
                "SELECT ledger_id,plan_sha256,contract_json "
                "FROM graph_dpo_ledger_contract WHERE singleton=1"
            ).fetchone()
            if exists else None
        )
    encoded = json.dumps(expected, ensure_ascii=False, sort_keys=True)
    if row != (expected["ledger_id"], plan["plan_sha256"], encoded):
        raise ValueError("Canonical API ledger DB identity changed")
    state = budget.state()
    if state["limits_usd"] != {
        "total": HARD_CAP_USD,
        PURPOSE: REVIEW_CEILING_USD,
        "graph_label_contingency": HARD_CAP_USD - REVIEW_CEILING_USD,
    }:
        raise ValueError("Canonical API ledger USD limits changed")
    return {"contract": expected, "state": state}


def _ledger_snapshot(ledger_path):
    ledger = Path(ledger_path).resolve()
    with sqlite3.connect(f"file:{ledger.as_posix()}?mode=ro", uri=True) as db:
        rows = db.execute(
            "SELECT id,purpose,reserved,charged,status FROM dispatch ORDER BY id"
        ).fetchall()
    statuses = {}
    for row in rows:
        statuses[row[4]] = statuses.get(row[4], 0) + 1
    return {
        "dispatch_count": len(rows),
        "charged_micro_usd": sum(
            int(row[3]) for row in rows if row[3] is not None
        ),
        "unresolved_reserved_micro_usd": sum(
            int(row[2]) for row in rows if row[3] is None
        ),
        "committed_micro_usd": sum(
            int(row[3] if row[3] is not None else row[2]) for row in rows
        ),
        "status_counts": statuses,
        "dispatch_state_sha256": _sha256_json([
            {
                "dispatch_id": row[0], "purpose": row[1],
                "reserved_micro_usd": row[2], "charged_micro_usd": row[3],
                "status": row[4],
            }
            for row in rows
        ]),
    }


def verify_pilot_settlement_in_shared_ledger(plan, *, physical_run_root=None):
    """Require the sealed pilot rows to remain in the canonical live ledger."""
    paths = _plan_phase_paths(
        plan, "pilot", physical_run_root=physical_run_root,
    )
    ledger = paths["shared_ledger"]
    verify_plan_api_ledger(
        plan, ledger, physical_run_root=physical_run_root,
    )
    settlement_path = paths["root"] / "labels" / "pilot" / "settlement.json"
    packet = load_label_packet(paths["packet"])
    records = _load_result_records(paths["results"], packet)
    settlement = _load_phase_settlement(
        settlement_path,
        paths["packet"],
        paths["results"],
        packet,
        records,
        plan=plan,
        ledger_path=ledger,
        physical_run_root=physical_run_root,
    )
    snapshot = settlement["ledger_snapshot"]
    if (
        settlement["phase"] != "pilot"
        or settlement["dispatch_count"] != len(settlement["rows"])
        or snapshot["dispatch_count"] != len(settlement["rows"])
        or snapshot["unresolved_reserved_micro_usd"] != 0
        or set(snapshot["status_counts"]) - {"completed", "failed_no_charge"}
    ):
        raise ValueError("Pilot settlement is not a closed pilot-only ledger state")
    with sqlite3.connect(f"file:{Path(ledger).as_posix()}?mode=ro", uri=True) as db:
        live_rows = {
            row[0]: row[1:]
            for row in db.execute(
                "SELECT id,purpose,model,payload_sha,reserved,charged,status,"
                "response,request_id FROM dispatch ORDER BY id"
            ).fetchall()
        }
    for evidence in settlement["rows"]:
        live = live_rows.get(evidence["dispatch_id"])
        if live is None:
            raise ValueError("Pilot dispatch disappeared from the shared ledger")
        (
            purpose, model, payload_sha, reserved, charged, status,
            response_text, provider_request_id,
        ) = live
        response_sha = (
            _sha256_json(json.loads(response_text))
            if response_text is not None and evidence["status"] == "completed"
            else None
        )
        if (
            purpose != evidence["purpose"]
            or model != evidence["model"]
            or payload_sha != evidence["ledger_payload_sha256"]
            or reserved != evidence["reserved_micro_usd"]
            or charged != evidence["charged_micro_usd"]
            or status != evidence["status"]
            or response_sha != evidence["response_sha256"]
            or provider_request_id != evidence["provider_request_id"]
        ):
            raise ValueError("Pilot dispatch changed in the shared ledger")
    live_snapshot = _ledger_snapshot(ledger)
    if (
        live_snapshot["dispatch_count"] < snapshot["dispatch_count"]
        or live_snapshot["charged_micro_usd"] < snapshot["charged_micro_usd"]
        or live_snapshot["committed_micro_usd"] < snapshot["committed_micro_usd"]
    ):
        raise ValueError("Shared ledger cumulative state regressed after pilot")
    return settlement


def make_plan_api_authorization(
    plan,
    phase,
    completed_receipts,
    *,
    authority_note,
    nonce,
    physical_run_root=None,
):
    """Create a reviewable authorization bound to one formal v3 packet."""
    from .dependency_audit import verify_stage_dependency_outputs
    from .orchestrator import validate_plan

    validate_plan(plan)
    paths = _plan_phase_paths(
        plan, phase, physical_run_root=physical_run_root,
    )
    verify_plan_api_ledger(
        plan, paths["shared_ledger"], physical_run_root=physical_run_root,
    )
    if phase == "main":
        verify_pilot_settlement_in_shared_ledger(
            plan, physical_run_root=physical_run_root,
        )
    verify_stage_dependency_outputs(
        plan, paths["import_stage"], completed_receipts,
        physical_run_root=physical_run_root,
    )
    if not isinstance(authority_note, str) or len(authority_note.strip()) < 12:
        raise ValueError("API authority_note must explain the explicit paid action")
    if not isinstance(nonce, str) or len(nonce) < 12:
        raise ValueError("API authorization nonce must be at least 12 characters")
    packet = load_label_packet(paths["packet"])
    if (
        packet["phase"] != phase
        or len(packet["contexts"]) != paths["expected_observations"]
    ):
        raise ValueError("Formal packet observation count or phase changed")
    body = {
        "schema_version": 1,
        "protocol": API_AUTHORIZATION_PROTOCOL,
        "plan_sha256": plan["plan_sha256"],
        "experiment_protocol": plan["experiment_protocol"],
        "run_root": paths["logical_root"],
        "physical_run_root": str(paths["root"].resolve()),
        "phase": phase,
        "export_stage": paths["export_stage"],
        "packet_id": packet["packet_id"],
        "packet_sha256": digest(paths["packet"]),
        "label_observation_count": len(packet["contexts"]),
        "shared_ledger_path": str(paths["shared_ledger"].resolve()),
        "result_path": str(paths["results"].resolve()),
        "model": MODEL,
        "max_attempts": MAX_ATTEMPTS,
        "review_ceiling_usd": REVIEW_CEILING_USD,
        "hard_cap_usd": HARD_CAP_USD,
        "paid_api_calls_authorized": True,
        "network_calls_authorized": True,
        "authority_note": authority_note.strip(),
        "nonce": nonce,
    }
    return {**body, "authorization_sha256": _sha256_json(body)}


def _validate_plan_api_authorization(plan, packet, paths, authorization, token):
    if not isinstance(authorization, dict):
        raise PermissionError("A dedicated API dispatch authorization is required")
    body = {
        key: value for key, value in authorization.items()
        if key != "authorization_sha256"
    }
    expected = {
        "schema_version": 1,
        "protocol": API_AUTHORIZATION_PROTOCOL,
        "plan_sha256": plan["plan_sha256"],
        "experiment_protocol": plan["experiment_protocol"],
        "run_root": paths["logical_root"],
        "physical_run_root": str(paths["root"].resolve()),
        "phase": packet["phase"],
        "export_stage": paths["export_stage"],
        "packet_id": packet["packet_id"],
        "packet_sha256": digest(paths["packet"]),
        "label_observation_count": paths["expected_observations"],
        "shared_ledger_path": str(paths["shared_ledger"].resolve()),
        "result_path": str(paths["results"].resolve()),
        "model": MODEL,
        "max_attempts": MAX_ATTEMPTS,
        "review_ceiling_usd": REVIEW_CEILING_USD,
        "hard_cap_usd": HARD_CAP_USD,
        "paid_api_calls_authorized": True,
        "network_calls_authorized": True,
        "authority_note": authorization.get("authority_note"),
        "nonce": authorization.get("nonce"),
    }
    identity = authorization.get("authorization_sha256")
    if (
        body != expected
        or not isinstance(expected["authority_note"], str)
        or len(expected["authority_note"].strip()) < 12
        or not isinstance(expected["nonce"], str)
        or len(expected["nonce"]) < 12
        or identity != _sha256_json(body)
        or token != identity
    ):
        raise PermissionError("Invalid or mutated API dispatch authorization")
    return authorization


def dispatch_plan_label_phase(
    plan,
    phase,
    completed_receipts,
    *,
    execute=False,
    api_authorization=None,
    authorization_token=None,
    environ=None,
    transport=None,
    timeout_seconds=TIMEOUT_SECONDS,
    workers=1,
    physical_run_root=None,
):
    """Dispatch only the plan-bound formal packet using one shared USD ledger."""
    from .dependency_audit import verify_stage_dependency_outputs
    from .orchestrator import validate_plan

    validate_plan(plan)
    paths = _plan_phase_paths(
        plan, phase, physical_run_root=physical_run_root,
    )
    verify_plan_api_ledger(
        plan, paths["shared_ledger"], physical_run_root=physical_run_root,
    )
    if phase == "main":
        verify_pilot_settlement_in_shared_ledger(
            plan, physical_run_root=physical_run_root,
        )
    verify_stage_dependency_outputs(
        plan, paths["import_stage"], completed_receipts,
        physical_run_root=physical_run_root,
    )
    packet = load_label_packet(paths["packet"])
    if (
        packet["phase"] != phase
        or len(packet["contexts"]) != paths["expected_observations"]
    ):
        raise ValueError("Formal packet observation count or phase changed")
    if execute:
        _validate_plan_api_authorization(
            plan, packet, paths, api_authorization, authorization_token,
        )
    result = dispatch_label_packet(
        paths["packet"], paths["shared_ledger"], paths["results"],
        execute=execute,
        expected_packet_id=packet["packet_id"] if execute else None,
        environ=environ,
        transport=transport,
        timeout_seconds=timeout_seconds,
        workers=workers,
    )
    return {
        **result,
        "plan_sha256": plan["plan_sha256"],
        "formal_plan_bound": True,
        "logical_run_root": paths["logical_root"],
        "physical_run_root": str(paths["root"].resolve()),
        "packet_path": str(paths["packet"]),
        "result_path": str(paths["results"]),
        "shared_ledger_path": str(paths["shared_ledger"]),
    }


def dispatch_label_packet(packet_path, ledger_path, result_path, *, execute=False,
                          expected_packet_id=None, environ=None, transport=None,
                          timeout_seconds=TIMEOUT_SECONDS, workers=1):
    """Resume one packet, defaulting to a no-key, no-network inspection plan."""
    if type(execute) is not bool:
        raise TypeError("execute must be boolean")
    if type(timeout_seconds) is not int or timeout_seconds < 1:
        raise ValueError("timeout_seconds must be a positive integer")
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("workers must be an integer in 1..16")
    packet = load_label_packet(packet_path)
    records = _load_result_records(result_path, packet)
    summary = {
        "packet_id": packet["packet_id"],
        "phase": packet["phase"],
        "network_calls_started": False,
        "base_requests": len(packet["requests"]),
        "saved_successful_requests": sum(row["outcome"] is not None for row in records),
        "saved_result_records": len(records),
        "review_ceiling_usd": packet["profile"]["review_ceiling_usd"],
        "hard_cap_usd": packet["profile"]["hard_cap_usd"],
        "workers": workers,
        "worst_case_usd": worst_case_cost_usd(
            len(packet["contexts"]),
            max_input_tokens=CONSERVATIVE_MAX_INPUT_TOKENS,
        ),
    }
    if not execute:
        return summary
    if (not isinstance(expected_packet_id, str)
            or not _SHA256.fullmatch(expected_packet_id)
            or expected_packet_id != packet["packet_id"]):
        raise PermissionError(
            "Paid dispatch requires the exact reviewed expected_packet_id"
        )
    require_api_key_environment(environ)
    source = os.environ if environ is None else environ
    key = source.get(API_KEY_ENV)
    if records and not Path(ledger_path).is_file():
        raise FileNotFoundError(
            "Existing result records require their original USD ledger"
        )
    budget = create_budget(ledger_path)
    _validate_budget_records(budget, records)
    budget_transport = BudgetTransport(budget, PURPOSE, transport)
    initial_count = len(records)
    records_by_edge = {}
    for row in records:
        records_by_edge.setdefault(row["edge_id"], []).append(row)

    def dispatch_edge(pair):
        context = _context_for(packet, pair[0]["edge_id"])
        # Packet validation guarantees one pair per edge, so workers never
        # mutate the same in-memory list. SQLite serializes budget admission;
        # append-only result publication remains one complete line per write.
        edge_records = list(records_by_edge.get(pair[0]["edge_id"], ()))
        ab_outcome = _dispatch_request(
            packet, pair[0], context, budget_transport, key, result_path,
            edge_records, timeout_seconds,
        )
        ba_outcome = _dispatch_request(
            packet, pair[1], context, budget_transport, key, result_path,
            edge_records, timeout_seconds,
        )
        aggregate = aggregate_ab_ba(ab_outcome, ba_outcome)
        if aggregate["requires_adjudication"]:
            request = build_strict_adjudication_request(
                list(pair), ab_outcome, ba_outcome,
            )
            outcome = _dispatch_request(
                packet, request, context, budget_transport, key, result_path,
                edge_records, timeout_seconds,
            )
            apply_strict_adjudication(aggregate, outcome, request=request)
        return pair[0]["edge_id"]

    pairs = _base_pairs(packet)
    if workers == 1:
        for pair in pairs:
            dispatch_edge(pair)
    else:
        # Bound concurrency so an exceptional/uncertain response can leave at
        # most ``workers`` already-started edges in flight. Unstarted futures
        # are cancelled; the USD ledger makes every completed wire request
        # replayable if its JSONL publication was interrupted.
        executor = ThreadPoolExecutor(max_workers=workers)
        futures = [executor.submit(dispatch_edge, pair) for pair in pairs]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=True)

    records = _load_result_records(result_path, packet)
    started = len(records) - initial_count
    if started < 0:
        raise RuntimeError("Append-only result ledger lost saved records")
    new_records = records[initial_count:]
    summary.update(
        network_calls_started=any(
            not row["budget_receipt"].get("replayed_response", False)
            for row in new_records
        ),
        newly_saved_result_records=started,
        saved_successful_requests=sum(row["outcome"] is not None for row in records),
        saved_result_records=len(records),
        budget=budget.state(),
    )
    return summary


def seal_phase_settlement(
    packet_path, result_path, ledger_path, output_path, *, plan=None,
    physical_run_root=None,
):
    """Freeze packet-scoped SQLite settlements before a phase import."""
    packet = load_label_packet(packet_path)
    records = _load_result_records(result_path, packet)
    if not records:
        raise ValueError("Cannot seal an empty phase result ledger")
    for pair in _base_pairs(packet):
        aggregate, _ = _resolved_edge(packet, pair, records)
        if aggregate["canonical_left_label"] not in (0.0, 1.0):
            raise ValueError("Phase settlement requires complete binary labels")
    result_by_dispatch = {row["dispatch_id"]: row for row in records}
    if len(result_by_dispatch) != len(records):
        raise ValueError("Phase result dispatch identities are not unique")
    ledger = Path(ledger_path).resolve()
    if not ledger.is_file():
        raise FileNotFoundError("USD ledger is missing")
    formal_ledger = (
        verify_plan_api_ledger(
            plan, ledger, physical_run_root=physical_run_root,
        )["contract"]
        if plan is not None else None
    )
    prefix = f"graph-label/{packet['phase']}/{packet['packet_id']}/"
    with sqlite3.connect(f"file:{ledger.as_posix()}?mode=ro", uri=True) as db:
        rows = db.execute(
            "SELECT id,purpose,model,payload_sha,reserved,charged,status,"
            "response,request_id FROM dispatch WHERE id LIKE ? ORDER BY id",
            (prefix + "%",),
        ).fetchall()
    if {row[0] for row in rows} != set(result_by_dispatch):
        raise ValueError("Phase result set and SQLite settlement set differ")
    evidence_rows = []
    for row in rows:
        (
            dispatch_id, purpose, model, payload_sha, reserved, charged,
            status, response_text, provider_request_id,
        ) = row
        result = result_by_dispatch[dispatch_id]
        context = _context_for(packet, result["observation_id"])
        bound = build_bound_payload(
            result["request"], context["conversation"],
            _context_responses(context),
        )
        ledger_payload_sha = hashlib.sha256(
            json.dumps(
                bound["payload"], ensure_ascii=False, sort_keys=True,
            ).encode()
        ).hexdigest()
        if (
            purpose != PURPOSE
            or model != MODEL
            or bound["payload_sha256"] != result["payload_sha256"]
            or payload_sha != ledger_payload_sha
            or status in {"reserved", "uncertain"}
            or status not in {"completed", "failed_no_charge"}
        ):
            raise ValueError("Phase SQLite settlement identity/status changed")
        response_sha = None
        parsed_outcome = None
        response_parse_status = None
        response_id = None
        if status == "completed":
            if response_text is None or charged is None:
                raise ValueError("Completed phase settlement lacks response/charge")
            response = json.loads(response_text)
            response_sha = _sha256_json(response)
            response_id = response.get("id")
            parsed_outcome, response_parse_status = (
                _validate_authoritative_completed_result(
                    result, response, provider_request_id,
                )
            )
            if (
                response_sha != result["response_sha256"]
                or provider_request_id != result["provider_request_id"]
                or response_id != result["response_id"]
                or response.get("usage", {}) != result["usage"]
                or charged
                != usage_micro_usd(
                    model, response["usage"], response.get("service_tier")
                )
            ):
                raise ValueError("Phase response usage or charge changed")
        else:
            response_parse_status = "failed_no_charge"
            if (
                charged != 0
                or result["outcome"] is not None
                or result["response_sha256"] is not None
                or result["response_id"] is not None
                or result["usage"] != {}
                or not isinstance(result["error"], dict)
                or result["error"].get("type") != "http_error"
            ):
                raise ValueError("Invalid no-charge phase result")
        evidence_rows.append({
            "dispatch_id": dispatch_id,
            "request_id": result["request"]["request_id"],
            "observation_id": result["observation_id"],
            "canonical_edge_id": result["canonical_edge_id"],
            "attempt": result["attempt"],
            "purpose": purpose,
            "model": model,
            "bound_payload_sha256": result["payload_sha256"],
            "ledger_payload_sha256": payload_sha,
            "reserved_micro_usd": reserved,
            "charged_micro_usd": charged,
            "status": status,
            "response_sha256": response_sha,
            "response_id": response_id,
            "parsed_outcome": parsed_outcome,
            "response_parse_status": response_parse_status,
            "provider_request_id": provider_request_id,
        })
    body = {
        "schema_version": 1,
        "protocol": SETTLEMENT_PROTOCOL,
        "packet_id": packet["packet_id"],
        "phase": packet["phase"],
        "packet_sha256": digest(packet_path),
        "result_sha256": digest(result_path),
        "ledger_binding": (
            {
                "ledger_id": formal_ledger["ledger_id"],
                "plan_sha256": formal_ledger["plan_sha256"],
                "ledger_path": formal_ledger["ledger_path"],
                "review_ceiling_usd": formal_ledger["review_ceiling_usd"],
                "hard_cap_usd": formal_ledger["hard_cap_usd"],
            }
            if formal_ledger is not None else {
                "ledger_id": None,
                "plan_sha256": None,
                "ledger_path": str(ledger),
                "review_ceiling_usd": REVIEW_CEILING_USD,
                "hard_cap_usd": HARD_CAP_USD,
            }
        ),
        "ledger_snapshot": _ledger_snapshot(ledger),
        "dispatch_count": len(evidence_rows),
        "rows": evidence_rows,
    }
    artifact = {**body, "settlement_id": _sha256_json(body)}
    return _write_immutable(output_path, artifact)


def _load_phase_settlement(
    path, packet_path, result_path, packet, records, *, plan=None,
    ledger_path=None, physical_run_root=None,
):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    body = {key: item for key, item in value.items() if key != "settlement_id"}
    if (
        value.get("schema_version") != 1
        or value.get("protocol") != SETTLEMENT_PROTOCOL
        or value.get("packet_id") != packet["packet_id"]
        or value.get("phase") != packet["phase"]
        or value.get("packet_sha256") != digest(packet_path)
        or value.get("result_sha256") != digest(result_path)
        or not isinstance(value.get("rows"), list)
        or value.get("dispatch_count") != len(value["rows"])
        or value.get("settlement_id") != _sha256_json(body)
    ):
        raise ValueError("Invalid immutable phase settlement evidence")
    binding = value.get("ledger_binding")
    snapshot = value.get("ledger_snapshot")
    if (
        not isinstance(binding, dict)
        or set(binding) != {
            "ledger_id", "plan_sha256", "ledger_path",
            "review_ceiling_usd", "hard_cap_usd",
        }
        or not isinstance(snapshot, dict)
        or set(snapshot) != {
            "dispatch_count", "charged_micro_usd",
            "unresolved_reserved_micro_usd", "committed_micro_usd",
            "status_counts", "dispatch_state_sha256",
        }
        or any(
            type(snapshot[key]) is not int or snapshot[key] < 0
            for key in (
                "dispatch_count", "charged_micro_usd",
                "unresolved_reserved_micro_usd", "committed_micro_usd",
            )
        )
        or not isinstance(snapshot["status_counts"], dict)
        or not _SHA256.fullmatch(str(snapshot["dispatch_state_sha256"]))
    ):
        raise ValueError("Invalid settlement ledger binding or cumulative state")
    if plan is not None:
        formal = verify_plan_api_ledger(
            plan, ledger_path, physical_run_root=physical_run_root,
        )["contract"]
        expected_binding = {
            "ledger_id": formal["ledger_id"],
            "plan_sha256": formal["plan_sha256"],
            "ledger_path": formal["ledger_path"],
            "review_ceiling_usd": formal["review_ceiling_usd"],
            "hard_cap_usd": formal["hard_cap_usd"],
        }
        if binding != expected_binding:
            raise ValueError("Settlement belongs to another plan or USD ledger")
    expected_keys = {
        "dispatch_id", "request_id", "observation_id", "canonical_edge_id",
        "attempt", "purpose", "model", "bound_payload_sha256",
        "ledger_payload_sha256", "reserved_micro_usd", "charged_micro_usd",
        "status", "response_sha256", "response_id", "parsed_outcome",
        "response_parse_status", "provider_request_id",
    }
    result_by_dispatch = {row["dispatch_id"]: row for row in records}
    settlement_by_dispatch = {}
    for row in value["rows"]:
        if not isinstance(row, dict) or set(row) != expected_keys:
            raise ValueError("Phase settlement row schema changed")
        dispatch_id = row["dispatch_id"]
        if dispatch_id in settlement_by_dispatch:
            raise ValueError("Phase settlement repeats a dispatch")
        settlement_by_dispatch[dispatch_id] = row
    if set(settlement_by_dispatch) != set(result_by_dispatch):
        raise ValueError("Settlement evidence and result dispatch sets differ")
    for dispatch_id, result in result_by_dispatch.items():
        row = settlement_by_dispatch[dispatch_id]
        context = _context_for(packet, result["observation_id"])
        bound = build_bound_payload(
            result["request"], context["conversation"],
            _context_responses(context),
        )
        ledger_payload_sha = hashlib.sha256(
            json.dumps(
                bound["payload"], ensure_ascii=False, sort_keys=True,
            ).encode()
        ).hexdigest()
        expected_charge = (
            usage_micro_usd(MODEL, result["usage"], "default")
            if row["status"] == "completed"
            else None
        )
        if (
            row["request_id"] != result["request"]["request_id"]
            or row["observation_id"] != result["observation_id"]
            or row["canonical_edge_id"] != result["canonical_edge_id"]
            or row["attempt"] != result["attempt"]
            or row["purpose"] != PURPOSE
            or row["model"] != MODEL
            or row["bound_payload_sha256"] != result["payload_sha256"]
            or row["ledger_payload_sha256"] != ledger_payload_sha
            or row["reserved_micro_usd"]
            != request_reservation(MODEL, bound["payload"])
            or row["status"] not in {"completed", "failed_no_charge"}
            or (
                row["status"] == "completed"
                and (
                    row["charged_micro_usd"] != expected_charge
                    or row["response_sha256"] != result["response_sha256"]
                    or row["response_id"] != result["response_id"]
                    or row["provider_request_id"] != result["provider_request_id"]
                    or (
                        row["response_parse_status"] == "valid_preference"
                        and (
                            row["parsed_outcome"] != result["outcome"]
                            or result["error"] is not None
                        )
                    )
                    or (
                        row["response_parse_status"] == "malformed_response"
                        and (
                            row["parsed_outcome"] is not None
                            or result["outcome"] is not None
                            or result["error"] != {
                                "type": "malformed_response", "retryable": True,
                            }
                        )
                    )
                    or row["response_parse_status"]
                    not in {"valid_preference", "malformed_response"}
                )
            )
            or (
                row["status"] == "failed_no_charge"
                and (
                    row["charged_micro_usd"] != 0
                    or row["response_parse_status"] != "failed_no_charge"
                    or row["parsed_outcome"] is not None
                    or result["outcome"] is not None
                    or result["response_sha256"] is not None
                    or result["response_id"] is not None
                    or result["usage"] != {}
                    or not isinstance(result["error"], dict)
                    or result["error"].get("type") != "http_error"
                )
            )
        ):
            raise ValueError("Phase settlement row no longer binds its result")
    return value


def import_label_results(
    packet_path, result_path, settlement_path, output_path, *, plan=None,
    ledger_path=None,
):
    """Verify a complete result ledger and emit immutable binary DPO labels."""
    packet = load_label_packet(packet_path)
    records = _load_result_records(result_path, packet)
    _load_phase_settlement(
        settlement_path, packet_path, result_path, packet, records,
        plan=plan, ledger_path=ledger_path,
    )
    labels = []
    for pair in _base_pairs(packet):
        aggregate, adjudication = _resolved_edge(packet, pair, records)
        ab, ba = pair
        label = aggregate["canonical_left_label"]
        if label not in (0.0, 1.0):
            raise ValueError("Imported DPO label is not binary")
        labels.append({
            "edge_id": ab["edge_id"],
            "observation_id": ab["observation_id"],
            "canonical_edge_id": ab["canonical_edge_id"],
            "phase": packet["phase"],
            "prompt_index": ab["prompt_index"],
            "canonical_left": ab["canonical_left"],
            "canonical_right": ab["canonical_right"],
            "canonical_left_label": int(label),
            "base_request_ids": {"AB": ab["request_id"], "BA": ba["request_id"]},
            "adjudication_request_id": (
                adjudication["request_id"] if adjudication is not None else None
            ),
        })
    result_target = Path(result_path)
    if not result_target.is_file():
        raise FileNotFoundError("Append-only label result ledger is missing")
    artifact = {
        "schema_version": 2,
        "protocol": IMPORT_PROTOCOL,
        "packet_id": packet["packet_id"],
        "phase": packet["phase"],
        "input_sha256": {
            str(Path(packet_path)): digest(packet_path),
            str(result_target): digest(result_target),
            str(Path(settlement_path)): digest(settlement_path),
        },
        "labels": labels,
    }
    artifact["artifact_id"] = _sha256_json(artifact)
    return _write_immutable(output_path, artifact)
