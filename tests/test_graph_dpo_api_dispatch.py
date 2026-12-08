import json
from threading import Lock
import time

import pytest

import prism.graph_dpo.api_dispatch as api_dispatch
from prism.graph_dpo.api_dispatch import (
    dispatch_label_packet,
    export_label_packet,
    import_label_results,
    label_status,
    load_label_packet,
)
from prism.graph_dpo.api_runner import API_KEY_ENV


POOL_SHA = "b" * 64


def prompt_records():
    return {
        0: {
            "conversation": [{"role": "user", "content": "Please help."}],
            "candidate_responses": {0: "left answer", 1: "right answer"},
        }
    }


def completed_response(preferred, number):
    text = (json.dumps({"preferred": preferred}) if preferred is not None
            else "not structured json")
    return {
        "id": f"resp-{number}",
        "model": "gpt-6-luna",
        "status": "completed",
        "service_tier": "default",
        "usage": {"input_tokens": 40, "output_tokens": 5},
        "output": [{
            "type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": text}],
        }],
    }


class FakeTransport:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, url, payload, key, timeout):
        assert url == "https://api.openai.com/v1/responses"
        assert key == "unit-test-secret"
        assert timeout == 180
        number = len(self.calls)
        self.calls.append(payload)
        return completed_response(self.outcomes[number], number), f"req-{number}"


class NoCredentialRead(dict):
    def get(self, *args, **kwargs):  # pragma: no cover - assertion is the behavior
        raise AssertionError("dry-run inspected a credential mapping")


class ConcurrentTransport:
    def __init__(self):
        self.lock = Lock()
        self.calls = 0
        self.active = 0
        self.max_active = 0

    def __call__(self, url, payload, key, timeout):
        with self.lock:
            number = self.calls
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(0.02)
            data = json.loads(payload["input"][1]["content"])
            preferred = "A" if data["response_A"].startswith("left") else "B"
            return completed_response(preferred, number), f"concurrent-{number}"
        finally:
            with self.lock:
                self.active -= 1


def make_packet(tmp_path, phase="main"):
    path = tmp_path / f"{phase}.packet.json"
    packet = export_label_packet(
        path, pool_sha256=POOL_SHA, phase=phase, edges=[[0, 0, 1]],
        prompt_records=prompt_records(),
    )
    return path, packet


def test_export_is_immutable_namespaced_and_dry_run_never_reads_key(tmp_path):
    main_path, main = make_packet(tmp_path, "main")
    pilot_path, pilot = make_packet(tmp_path, "pilot")
    assert main["packet_id"] != pilot["packet_id"]
    assert main["requests"][0]["request"]["request_id"] != pilot["requests"][0]["request"]["request_id"]
    assert export_label_packet(
        main_path, pool_sha256=POOL_SHA, phase="main", edges=[[0, 0, 1]],
        prompt_records=prompt_records(),
    ) == main
    plan = dispatch_label_packet(
        main_path, tmp_path / "unused.sqlite", tmp_path / "unused.jsonl",
        environ=NoCredentialRead(),
    )
    assert plan["network_calls_started"] is False
    assert plan["base_requests"] == 2
    assert plan["worst_case_usd"] < plan["review_ceiling_usd"]
    assert not (tmp_path / "unused.sqlite").exists()
    assert not (tmp_path / "unused.jsonl").exists()
    status = label_status(main_path, tmp_path / "unused.jsonl")
    assert status["pending_edges"] == 1
    assert status["ledger_present"] is False


def test_dispatch_import_and_full_rerun_are_append_only_and_idempotent(tmp_path):
    packet_path, packet = make_packet(tmp_path)
    ledger, results = tmp_path / "budget.sqlite", tmp_path / "results.jsonl"
    transport = FakeTransport(["A", "B"])
    environment = {API_KEY_ENV: "unit-test-secret"}
    first = dispatch_label_packet(
        packet_path, ledger, results, execute=True, environ=environment,
        transport=transport, expected_packet_id=packet["packet_id"],
    )
    before = results.read_bytes()
    assert first["newly_saved_result_records"] == 2
    assert len(transport.calls) == 2
    second = dispatch_label_packet(
        packet_path, ledger, results, execute=True, environ=environment,
        transport=transport, expected_packet_id=packet["packet_id"],
    )
    assert len(transport.calls) == 2
    assert second["newly_saved_result_records"] == 0
    assert results.read_bytes() == before
    text = results.read_text(encoding="utf-8")
    assert "unit-test-secret" not in text and "OPENAI_API_KEY" not in text
    status = label_status(packet_path, results, ledger)
    assert status["completed_edges"] == 1 and status["pending_edges"] == 0
    assert status["ledger_present"] is True
    usage = status["budget"]["usage"]["graph_training_labels"]
    assert usage["unresolved_reservations_usd"] == 0

    imported = import_label_results(packet_path, results, tmp_path / "labels.json")
    assert imported["packet_id"] == packet["packet_id"]
    assert imported["labels"] == [{
        "edge_id": packet["contexts"][0]["edge_id"],
        "phase": "main",
        "prompt_index": 0,
        "canonical_left": 0,
        "canonical_right": 1,
        "canonical_left_label": 1,
        "base_request_ids": {
            "AB": packet["requests"][0]["request"]["request_id"],
            "BA": packet["requests"][1]["request"]["request_id"],
        },
        "adjudication_request_id": None,
    }]


def test_parallel_dispatch_is_bounded_and_imports_every_edge(tmp_path):
    records = {
        index: {
            "conversation": [{"role": "user", "content": f"prompt {index}"}],
            "candidate_responses": {
                0: f"left answer {index}", 1: f"right answer {index}",
            },
        }
        for index in range(4)
    }
    packet_path = tmp_path / "parallel.packet.json"
    packet = export_label_packet(
        packet_path, pool_sha256=POOL_SHA, phase="main",
        edges=[[index, 0, 1] for index in range(4)], prompt_records=records,
    )
    transport = ConcurrentTransport()
    result_path = tmp_path / "parallel.results.jsonl"
    summary = dispatch_label_packet(
        packet_path, tmp_path / "parallel.sqlite", result_path,
        execute=True, expected_packet_id=packet["packet_id"],
        environ={API_KEY_ENV: "unit-test-secret"}, transport=transport,
        workers=4,
    )
    assert summary["workers"] == 4
    assert transport.calls == 8
    assert transport.max_active >= 2
    assert len(result_path.read_text(encoding="utf-8").splitlines()) == 8
    imported = import_label_results(
        packet_path, result_path, tmp_path / "parallel.labels.json",
    )
    assert [row["prompt_index"] for row in imported["labels"]] == list(range(4))
    assert {row["canonical_left_label"] for row in imported["labels"]} == {1}


def test_conflict_dispatches_one_evidence_bound_strict_adjudication(tmp_path):
    packet_path, packet = make_packet(tmp_path)
    results = tmp_path / "results.jsonl"
    transport = FakeTransport(["A", "A", "A"])
    dispatch_label_packet(
        packet_path, tmp_path / "budget.sqlite", results, execute=True,
        environ={API_KEY_ENV: "unit-test-secret"}, transport=transport,
        expected_packet_id=packet["packet_id"],
    )
    assert len(transport.calls) == 3
    records = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
    strict = records[-1]
    assert strict["request"]["request_type"] == "strict_binary_adjudication"
    assert strict["request"]["strict_binary"] is True
    assert strict["request"]["evidence_sha256"]
    enum = transport.calls[-1]["text"]["format"]["schema"]["properties"]["preferred"]["enum"]
    assert enum == ["A", "B"]
    imported = import_label_results(packet_path, results, tmp_path / "labels.json")
    expected = 1 if strict["request"]["order"] == "AB" else 0
    assert imported["labels"][0]["canonical_left_label"] == expected
    assert imported["labels"][0]["adjudication_request_id"] == strict["request"]["request_id"]


def test_response_saved_before_jsonl_is_replayed_without_redispatch(tmp_path, monkeypatch):
    packet_path, packet = make_packet(tmp_path)
    ledger, results = tmp_path / "budget.sqlite", tmp_path / "results.jsonl"
    transport = FakeTransport(["A", "B"])
    original = api_dispatch._append_record
    failed = {"value": False}

    def crash_once(path, record):
        if not failed["value"]:
            failed["value"] = True
            raise RuntimeError("simulated process crash after response settlement")
        return original(path, record)

    monkeypatch.setattr(api_dispatch, "_append_record", crash_once)
    with pytest.raises(RuntimeError, match="simulated process crash"):
        dispatch_label_packet(
            packet_path, ledger, results, execute=True,
            environ={API_KEY_ENV: "unit-test-secret"}, transport=transport,
            expected_packet_id=packet["packet_id"],
        )
    assert len(transport.calls) == 1
    monkeypatch.setattr(api_dispatch, "_append_record", original)
    dispatch_label_packet(
        packet_path, ledger, results, execute=True,
        environ={API_KEY_ENV: "unit-test-secret"}, transport=transport,
        expected_packet_id=packet["packet_id"],
    )
    # AB came from USDBudget's cached completed response; only BA touched transport.
    assert len(transport.calls) == 2
    records = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
    assert records[0]["budget_receipt"]["replayed_response"] is True


def test_completed_malformed_response_uses_a_new_budgeted_attempt(tmp_path):
    packet_path, packet = make_packet(tmp_path)
    results = tmp_path / "results.jsonl"
    transport = FakeTransport([None, "A", "B"])
    dispatch_label_packet(
        packet_path, tmp_path / "budget.sqlite", results, execute=True,
        environ={API_KEY_ENV: "unit-test-secret"}, transport=transport,
        expected_packet_id=packet["packet_id"],
    )
    records = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
    assert len(transport.calls) == 3
    assert records[0]["error"] == {"retryable": True, "type": "malformed_response"}
    assert records[0]["attempt"] == 0 and records[1]["attempt"] == 1
    assert import_label_results(packet_path, results, tmp_path / "labels.json")["labels"][0]["canonical_left_label"] == 1


def test_packet_tampering_and_missing_environment_fail_closed(tmp_path):
    packet_path, _ = make_packet(tmp_path)
    tampered = json.loads(packet_path.read_text(encoding="utf-8"))
    tampered["contexts"][0]["candidate_responses"][0]["text"] = "changed"
    packet_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="identity"):
        load_label_packet(packet_path)

    clean_path, clean = make_packet(tmp_path / "clean")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        dispatch_label_packet(
            clean_path, tmp_path / "budget.sqlite", tmp_path / "results.jsonl",
            execute=True, environ={}, transport=FakeTransport(["A", "B"]),
            expected_packet_id=clean["packet_id"],
        )


def test_paid_dispatch_requires_the_reviewed_packet_hash_before_key_access(tmp_path):
    packet_path, _ = make_packet(tmp_path)
    with pytest.raises(PermissionError, match="expected_packet_id"):
        dispatch_label_packet(
            packet_path, tmp_path / "budget.sqlite", tmp_path / "results.jsonl",
            execute=True, environ=NoCredentialRead(),
            transport=FakeTransport(["A", "B"]),
        )
