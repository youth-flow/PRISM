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
from pathlib import Path
import re
from threading import Lock, RLock
from urllib.error import HTTPError, URLError

from prism.api_budget import (
    BudgetExceeded, BudgetTransport, DispatchPaused, USDBudget,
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
    MAX_ATTEMPTS,
    MODEL,
    PROMPT_VERSION,
    PURPOSE,
    build_bound_payload,
    create_budget,
    labeling_profile,
    parse_structured_preference,
    require_api_key_environment,
    retryable_failure,
    worst_case_cost_usd,
)


PACKET_PROTOCOL = "graph_dpo_openai_label_packet_v1"
RESULT_PROTOCOL = "graph_dpo_openai_label_result_v1"
IMPORT_PROTOCOL = "graph_dpo_binary_label_import_v1"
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


def export_label_packet(path, *, pool_sha256, phase, edges, prompt_records):
    """Freeze exact AB/BA payloads for one ``pilot`` or ``main`` namespace.

    ``prompt_records`` maps integer prompt indices to ``conversation`` and an
    integer-keyed ``candidate_responses`` mapping.  Only the two responses used
    by each edge are copied into the packet context; no credential is read.
    """
    requests = build_ab_ba_request_plan(
        pool_sha256, edges, phase=phase, model=MODEL,
        prompt_version=PROMPT_VERSION,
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
        "schema_version": 1,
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
    if (packet["schema_version"] != 1 or packet["protocol"] != PACKET_PROTOCOL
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
            "edge_id", "prompt_index", "canonical_left", "canonical_right",
            "conversation", "candidate_responses",
        }
        if not isinstance(context, dict) or set(context) != expected:
            raise ValueError("Invalid graph label context keys")
        edge_id = context["edge_id"]
        prompt, left, right = (context["prompt_index"], context["canonical_left"],
                               context["canonical_right"])
        if (not isinstance(edge_id, str) or not _SHA256.fullmatch(edge_id)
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
        )
        if any(row["edge_id"] != edge_id for row in pair):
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
                    or not isinstance(row.get("payload_sha256"), str)
                    or not _SHA256.fullmatch(row["payload_sha256"])
                    or row.get("outcome") not in {None, "A", "B", "TIE"}
                    or not isinstance(row.get("error"), (dict, type(None)))
                    or not isinstance(row.get("budget_receipt"), dict)
                    or row["budget_receipt"].get("dispatch_id") != row.get("dispatch_id")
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
                if (_sha256_json(data) != row["response_sha256"]
                        or provider_request_id != row["provider_request_id"]):
                    raise ValueError("Provider response identity changed across result ledgers")
            elif status not in {"reserved", "uncertain", "failed_no_charge"}:
                raise ValueError("Failed result has an invalid USD ledger status")


def _result_record(packet, request, bound, attempt, receipt, *, outcome=None,
                   response=None, provider_request_id=None, error=None):
    value = {
        "protocol": RESULT_PROTOCOL,
        "packet_id": packet["packet_id"],
        "phase": packet["phase"],
        "edge_id": request["edge_id"],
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
        call = budget_transport.for_call(dispatch_id)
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


def import_label_results(packet_path, result_path, output_path):
    """Verify a complete result ledger and emit immutable binary DPO labels."""
    packet = load_label_packet(packet_path)
    records = _load_result_records(result_path, packet)
    labels = []
    for pair in _base_pairs(packet):
        aggregate, adjudication = _resolved_edge(packet, pair, records)
        ab, ba = pair
        label = aggregate["canonical_left_label"]
        if label not in (0.0, 1.0):
            raise ValueError("Imported DPO label is not binary")
        labels.append({
            "edge_id": ab["edge_id"],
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
        "schema_version": 1,
        "protocol": IMPORT_PROTOCOL,
        "packet_id": packet["packet_id"],
        "phase": packet["phase"],
        "input_sha256": {
            str(Path(packet_path)): digest(packet_path),
            str(result_target): digest(result_target),
        },
        "labels": labels,
    }
    artifact["artifact_id"] = _sha256_json(artifact)
    return _write_immutable(output_path, artifact)
