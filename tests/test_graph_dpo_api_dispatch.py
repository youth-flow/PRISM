import json
from pathlib import Path
import sqlite3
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
    seal_phase_settlement,
)
from prism.graph_dpo.api_labeling import canonical_observation_id
from prism.graph_dpo.api_runner import API_KEY_ENV
from prism.graph_dpo.config import load_config
from prism.graph_dpo.orchestrator import build_plan, hash_json


POOL_SHA = "b" * 64
NAMESPACE_SHA = "c" * 64
ROOT = Path(__file__).resolve().parents[1]
CONTINUATION_CONFIG = ROOT / "configs" / "experiment.graph-dpo-continuation-v3.yaml"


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
        self.headers = []

    def __call__(self, url, payload, key, timeout, *, headers=None):
        assert url == "https://api.openai.com/v1/responses"
        assert key == "unit-test-secret"
        assert timeout == 180
        assert headers == {
            "Idempotency-Key": headers["Idempotency-Key"],
        }
        assert len(headers["Idempotency-Key"]) == 64
        number = len(self.calls)
        self.calls.append(payload)
        self.headers.append(headers)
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

    def __call__(self, url, payload, key, timeout, *, headers=None):
        assert headers and len(headers["Idempotency-Key"]) == 64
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
        observation_ids=[canonical_observation_id(
            POOL_SHA, [0, 0, 1], phase=phase,
            namespace_sha256=NAMESPACE_SHA, occurrence_index=0,
        )],
        prompt_records=prompt_records(),
    )
    return path, packet


def import_with_settlement(packet, results, ledger, output):
    settlement = output.with_name(output.stem + ".settlement.json")
    seal_phase_settlement(packet, results, ledger, settlement)
    return import_label_results(packet, results, settlement, output)


def test_export_is_immutable_namespaced_and_dry_run_never_reads_key(tmp_path):
    main_path, main = make_packet(tmp_path, "main")
    pilot_path, pilot = make_packet(tmp_path, "pilot")
    assert main["packet_id"] != pilot["packet_id"]
    assert main["requests"][0]["request"]["request_id"] != pilot["requests"][0]["request"]["request_id"]
    assert export_label_packet(
        main_path, pool_sha256=POOL_SHA, phase="main", edges=[[0, 0, 1]],
        observation_ids=[main["contexts"][0]["observation_id"]],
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


def test_formal_dispatch_is_plan_bound_and_uses_one_shared_ledger(
        tmp_path, monkeypatch):
    run_root = (tmp_path / "run").resolve()
    plan = build_plan(load_config(CONTINUATION_CONFIG), run_root=str(run_root))
    ledger_contract = api_dispatch.initialize_plan_api_ledger(plan)
    packet_path = run_root / "labels" / "pilot" / "packet.json"
    packet_path.parent.mkdir(parents=True)
    packet_path.write_text("{}", encoding="utf-8")
    packet = {
        "phase": "pilot", "packet_id": "a" * 64,
        "contexts": [{} for _ in range(1024)],
    }
    monkeypatch.setattr(api_dispatch, "load_label_packet", lambda _: packet)
    import prism.graph_dpo.dependency_audit as dependency_audit
    monkeypatch.setattr(
        dependency_audit, "verify_stage_dependency_outputs",
        lambda *args, **kwargs: {},
    )
    authorization = api_dispatch.make_plan_api_authorization(
        plan, "pilot", {},
        authority_note="Explicit unit-test paid API authority",
        nonce="formal-api-unit-test-0001",
    )
    captured = {}

    def fake_dispatch(packet_file, ledger, results, **kwargs):
        captured.update(
            packet=Path(packet_file), ledger=Path(ledger),
            results=Path(results), kwargs=kwargs,
        )
        return {"packet_id": packet["packet_id"], "network_calls_started": False}

    monkeypatch.setattr(api_dispatch, "dispatch_label_packet", fake_dispatch)
    result = api_dispatch.dispatch_plan_label_phase(
        plan, "pilot", {}, execute=True,
        api_authorization=authorization,
        authorization_token=authorization["authorization_sha256"],
    )
    assert captured["packet"] == packet_path
    assert captured["ledger"] == run_root / "labels" / "api_budget.sqlite"
    assert ledger_contract["contract"]["ledger_id"]
    assert captured["results"] == run_root / "labels" / "pilot" / "results.jsonl"
    assert result["formal_plan_bound"] is True

    mutated = dict(authorization)
    mutated["shared_ledger_path"] = str(tmp_path / "fresh-budget.sqlite")
    mutated["authorization_sha256"] = api_dispatch._sha256_json({
        key: value for key, value in mutated.items()
        if key != "authorization_sha256"
    })
    with pytest.raises(PermissionError, match="authorization"):
        api_dispatch.dispatch_plan_label_phase(
            plan, "pilot", {}, execute=True,
            api_authorization=mutated,
            authorization_token=mutated["authorization_sha256"],
        )


def test_physical_mirror_preserves_logical_ledger_identity(tmp_path):
    logical_root = "/online1/unit/formal-graph-dpo"
    plan = build_plan(load_config(CONTINUATION_CONFIG), run_root=logical_root)
    mirror_a = (tmp_path / "mirror-a").resolve()
    mirror_b = (tmp_path / "mirror-b").resolve()

    first = api_dispatch.initialize_plan_api_ledger(
        plan, physical_run_root=mirror_a,
    )
    second = api_dispatch.initialize_plan_api_ledger(
        plan, physical_run_root=mirror_b,
    )

    assert first["contract"] == second["contract"]
    assert first["contract"]["run_root"] == logical_root
    assert first["contract"]["ledger_path"] == (
        f"{logical_root}/labels/api_budget.sqlite"
    )
    assert first["contract"]["sidecar_path"] == (
        f"{logical_root}/labels/api_budget.contract.json"
    )
    assert (mirror_a / "labels" / "api_budget.sqlite").is_file()
    assert (mirror_b / "labels" / "api_budget.sqlite").is_file()
    assert api_dispatch.verify_plan_api_ledger(
        plan, physical_run_root=mirror_a,
    )["contract"]["ledger_id"] == first["contract"]["ledger_id"]


def test_formal_authorization_and_dispatch_use_physical_mirror(
    tmp_path, monkeypatch,
):
    logical_root = "/online1/unit/formal-graph-dpo"
    plan = build_plan(load_config(CONTINUATION_CONFIG), run_root=logical_root)
    mirror = (tmp_path / "mirror").resolve()
    api_dispatch.initialize_plan_api_ledger(plan, physical_run_root=mirror)
    packet_path = mirror / "labels" / "pilot" / "packet.json"
    packet_path.parent.mkdir(parents=True)
    packet_path.write_text("{}", encoding="utf-8")
    packet = {
        "phase": "pilot",
        "packet_id": "d" * 64,
        "contexts": [{} for _ in range(1024)],
    }
    monkeypatch.setattr(api_dispatch, "load_label_packet", lambda _: packet)
    import prism.graph_dpo.dependency_audit as dependency_audit
    dependency_calls = []

    def fake_dependencies(*args, **kwargs):
        dependency_calls.append(kwargs)
        return {}

    monkeypatch.setattr(
        dependency_audit, "verify_stage_dependency_outputs", fake_dependencies,
    )
    authorization = api_dispatch.make_plan_api_authorization(
        plan,
        "pilot",
        {},
        authority_note="Explicit local mirror paid API authority",
        nonce="local-mirror-unit-test-0001",
        physical_run_root=mirror,
    )
    assert authorization["run_root"] == logical_root
    assert authorization["physical_run_root"] == str(mirror)
    assert authorization["shared_ledger_path"] == str(
        mirror / "labels" / "api_budget.sqlite"
    )
    captured = {}

    def fake_dispatch(packet_file, ledger, results, **kwargs):
        captured.update(
            packet=Path(packet_file),
            ledger=Path(ledger),
            results=Path(results),
            kwargs=kwargs,
        )
        return {"packet_id": packet["packet_id"], "network_calls_started": False}

    monkeypatch.setattr(api_dispatch, "dispatch_label_packet", fake_dispatch)
    result = api_dispatch.dispatch_plan_label_phase(
        plan,
        "pilot",
        {},
        execute=True,
        api_authorization=authorization,
        authorization_token=authorization["authorization_sha256"],
        physical_run_root=mirror,
    )
    assert captured["packet"] == packet_path
    assert captured["ledger"] == mirror / "labels" / "api_budget.sqlite"
    assert captured["results"] == mirror / "labels" / "pilot" / "results.jsonl"
    assert result["logical_run_root"] == logical_root
    assert result["physical_run_root"] == str(mirror)
    assert len(dependency_calls) == 2
    assert all(call["physical_run_root"] == mirror for call in dependency_calls)


@pytest.mark.parametrize("physical_run_root", ["relative-mirror", None])
def test_invalid_or_missing_physical_mirror_fails_before_key_read(
    tmp_path, physical_run_root,
):
    plan = build_plan(
        load_config(CONTINUATION_CONFIG),
        run_root="/online1/unit/formal-graph-dpo",
    )
    mirror = (
        physical_run_root
        if physical_run_root is not None
        else (tmp_path / "missing-mirror").resolve()
    )
    expected = ValueError if physical_run_root is not None else FileNotFoundError
    with pytest.raises(expected, match="absolute native path|has not been initialized"):
        api_dispatch.dispatch_plan_label_phase(
            plan,
            "pilot",
            {},
            execute=True,
            environ=NoCredentialRead(),
            physical_run_root=mirror,
        )


def test_existing_mirror_for_another_plan_fails_before_key_read(tmp_path):
    config = load_config(CONTINUATION_CONFIG)
    original = build_plan(config, run_root="/online1/unit/formal-plan-a")
    other = build_plan(config, run_root="/online1/unit/formal-plan-b")
    mirror = (tmp_path / "mirror").resolve()
    api_dispatch.initialize_plan_api_ledger(
        original, physical_run_root=mirror,
    )
    with pytest.raises(ValueError, match="sidecar changed"):
        api_dispatch.dispatch_plan_label_phase(
            other,
            "pilot",
            {},
            execute=True,
            environ=NoCredentialRead(),
            physical_run_root=mirror,
        )


def test_outside_mirror_receipt_fails_before_key_read(tmp_path):
    logical_root = "/online1/unit/formal-graph-dpo"
    plan = build_plan(load_config(CONTINUATION_CONFIG), run_root=logical_root)
    mirror = (tmp_path / "mirror").resolve()
    api_dispatch.initialize_plan_api_ledger(plan, physical_run_root=mirror)
    export_spec = next(
        spec for spec in plan["stages"]
        if spec["stage"] == "pilot_label_export"
    )
    receipt_body = {
        "protocol": "graph_dpo_stage_receipt_v1",
        "status": "complete",
        "stage": "pilot_label_export",
        "plan_sha256": plan["plan_sha256"],
        "stage_contract_sha256": export_spec["contract_sha256"],
        "dependency_receipts": {"warmup_manifest": "f" * 64},
        "input_sha256": {},
        "output_sha256": {
            "/online1/unit/outside/packet.json": "0" * 64,
        },
    }
    receipt = {
        **receipt_body,
        "receipt_sha256": hash_json(receipt_body),
    }
    completed = {
        "pilot_label_export": receipt,
        "warmup_manifest": {"receipt_sha256": "f" * 64},
    }
    with pytest.raises(ValueError, match="outside the logical plan run_root"):
        api_dispatch.dispatch_plan_label_phase(
            plan,
            "pilot",
            completed,
            execute=True,
            environ=NoCredentialRead(),
            physical_run_root=mirror,
        )


@pytest.mark.parametrize("command", ["label-authorize", "plan-label-dispatch"])
def test_formal_label_cli_accepts_physical_run_root(command):
    from prism.graph_dpo.cli import _parser

    arguments = [
        command,
        "--plan", "plan.json",
        "--phase", "pilot",
        "--receipts-dir", "receipts",
        "--physical-run-root", r"C:\mirror\formal-run",
    ]
    if command == "label-authorize":
        arguments.extend([
            "--authority-note", "Explicit paid local mirror authorization",
            "--nonce", "local-mirror-cli-test",
            "--output", "authorization.json",
        ])
    args = _parser().parse_args(arguments)
    assert args.physical_run_root == r"C:\mirror\formal-run"


@pytest.mark.parametrize("missing", ["ledger", "sidecar"])
def test_formal_ledger_pair_cannot_be_recreated_after_packet(
        tmp_path, missing):
    run_root = (tmp_path / "run").resolve()
    plan = build_plan(load_config(CONTINUATION_CONFIG), run_root=str(run_root))
    initialized = api_dispatch.initialize_plan_api_ledger(plan)
    packet = run_root / "labels" / "pilot" / "packet.json"
    packet.parent.mkdir(parents=True, exist_ok=True)
    packet.write_text("{}", encoding="utf-8")
    target = (
        Path(initialized["contract"]["ledger_path"])
        if missing == "ledger"
        else Path(initialized["contract"]["sidecar_path"])
    )
    target.unlink()
    with pytest.raises(RuntimeError, match="missing|incomplete"):
        api_dispatch.initialize_plan_api_ledger(plan)
    with pytest.raises(RuntimeError, match="missing"):
        api_dispatch.dispatch_plan_label_phase(
            plan, "pilot", {}, execute=True, environ=NoCredentialRead(),
        )


def test_blank_replacement_db_cannot_reuse_formal_sidecar(tmp_path):
    run_root = (tmp_path / "run").resolve()
    plan = build_plan(load_config(CONTINUATION_CONFIG), run_root=str(run_root))
    initialized = api_dispatch.initialize_plan_api_ledger(plan)
    ledger = Path(initialized["contract"]["ledger_path"])
    ledger.unlink()
    api_dispatch.create_budget(ledger)
    with pytest.raises(ValueError, match="DB identity"):
        api_dispatch.verify_plan_api_ledger(plan)


def test_pilot_settlement_verification_uses_physical_mirror(tmp_path):
    logical_root = "/online1/unit/formal-graph-dpo"
    plan = build_plan(load_config(CONTINUATION_CONFIG), run_root=logical_root)
    mirror = (tmp_path / "mirror").resolve()
    api_dispatch.initialize_plan_api_ledger(plan, physical_run_root=mirror)
    packet_path = mirror / "labels" / "pilot" / "packet.json"
    packet = export_label_packet(
        packet_path,
        pool_sha256=POOL_SHA,
        phase="pilot",
        edges=[[0, 0, 1]],
        observation_ids=[canonical_observation_id(
            POOL_SHA,
            [0, 0, 1],
            phase="pilot",
            namespace_sha256="7" * 64,
            occurrence_index=0,
        )],
        prompt_records=prompt_records(),
    )
    ledger = mirror / "labels" / "api_budget.sqlite"
    results = mirror / "labels" / "pilot" / "results.jsonl"
    dispatch_label_packet(
        packet_path,
        ledger,
        results,
        execute=True,
        environ={API_KEY_ENV: "unit-test-secret"},
        transport=FakeTransport(["A", "B"]),
        expected_packet_id=packet["packet_id"],
    )
    settlement = seal_phase_settlement(
        packet_path,
        results,
        ledger,
        mirror / "labels" / "pilot" / "settlement.json",
        plan=plan,
        physical_run_root=mirror,
    )
    assert settlement["ledger_binding"]["ledger_path"] == (
        f"{logical_root}/labels/api_budget.sqlite"
    )
    verified = api_dispatch.verify_pilot_settlement_in_shared_ledger(
        plan, physical_run_root=mirror,
    )
    assert verified["settlement_id"] == settlement["settlement_id"]


def test_pilot_settlement_remains_in_same_cumulative_ledger_for_main(tmp_path):
    run_root = (tmp_path / "run").resolve()
    plan = build_plan(load_config(CONTINUATION_CONFIG), run_root=str(run_root))
    initialized = api_dispatch.initialize_plan_api_ledger(plan)
    ledger = Path(initialized["contract"]["ledger_path"])
    records = prompt_records()

    pilot_packet_path = run_root / "labels" / "pilot" / "packet.json"
    pilot = export_label_packet(
        pilot_packet_path, pool_sha256=POOL_SHA, phase="pilot",
        edges=[[0, 0, 1]], prompt_records=records,
        observation_ids=[canonical_observation_id(
            POOL_SHA, [0, 0, 1], phase="pilot",
            namespace_sha256="8" * 64, occurrence_index=0,
        )],
    )
    pilot_results = run_root / "labels" / "pilot" / "results.jsonl"
    dispatch_label_packet(
        pilot_packet_path, ledger, pilot_results, execute=True,
        environ={API_KEY_ENV: "unit-test-secret"},
        transport=FakeTransport(["A", "B"]),
        expected_packet_id=pilot["packet_id"],
    )
    pilot_settlement = seal_phase_settlement(
        pilot_packet_path, pilot_results, ledger,
        run_root / "labels" / "pilot" / "settlement.json", plan=plan,
    )
    assert pilot_settlement["ledger_snapshot"]["dispatch_count"] == 2
    api_dispatch.verify_pilot_settlement_in_shared_ledger(plan)

    main_packet_path = run_root / "labels" / "main" / "packet.json"
    main = export_label_packet(
        main_packet_path, pool_sha256=POOL_SHA, phase="main",
        edges=[[0, 0, 1]], prompt_records=records,
        observation_ids=[canonical_observation_id(
            POOL_SHA, [0, 0, 1], phase="main",
            namespace_sha256="9" * 64, occurrence_index=0,
        )],
    )
    dispatch_label_packet(
        main_packet_path, ledger,
        run_root / "labels" / "main" / "results.jsonl", execute=True,
        environ={API_KEY_ENV: "unit-test-secret"},
        transport=FakeTransport(["A", "B"]),
        expected_packet_id=main["packet_id"],
    )
    api_dispatch.verify_pilot_settlement_in_shared_ledger(plan)
    assert api_dispatch._ledger_snapshot(ledger)["dispatch_count"] == 4
    with sqlite3.connect(ledger) as db:
        pilot_dispatch_id = db.execute(
            "SELECT id FROM dispatch WHERE id LIKE 'graph-label/pilot/%' "
            "ORDER BY id LIMIT 1"
        ).fetchone()[0]
        db.execute("DELETE FROM dispatch WHERE id=?", (pilot_dispatch_id,))
    # The DB still carries the same formal ledger identity, but missing pilot
    # spending evidence blocks main/resume before any credential can be read.
    api_dispatch.verify_plan_api_ledger(plan)
    with pytest.raises(ValueError, match="disappeared"):
        api_dispatch.verify_pilot_settlement_in_shared_ledger(plan)
    with pytest.raises(ValueError, match="disappeared"):
        api_dispatch.dispatch_plan_label_phase(
            plan, "main", {}, execute=True, environ=NoCredentialRead(),
        )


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

    imported = import_with_settlement(
        packet_path, results, ledger, tmp_path / "labels.json"
    )
    assert imported["packet_id"] == packet["packet_id"]
    assert imported["labels"] == [{
        "edge_id": packet["contexts"][0]["edge_id"],
        "observation_id": packet["contexts"][0]["observation_id"],
        "canonical_edge_id": packet["contexts"][0]["canonical_edge_id"],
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


def test_import_rejects_rehashed_but_forged_settlement_row(tmp_path):
    packet_path, packet = make_packet(tmp_path)
    results = tmp_path / "results.jsonl"
    ledger = tmp_path / "budget.sqlite"
    dispatch_label_packet(
        packet_path, ledger, results, execute=True,
        environ={API_KEY_ENV: "unit-test-secret"},
        transport=FakeTransport(["A", "B"]),
        expected_packet_id=packet["packet_id"],
    )
    settlement_path = tmp_path / "settlement.json"
    settlement = seal_phase_settlement(
        packet_path, results, ledger, settlement_path,
    )
    settlement["rows"][0]["charged_micro_usd"] += 1
    settlement["settlement_id"] = api_dispatch._sha256_json({
        key: value for key, value in settlement.items()
        if key != "settlement_id"
    })
    settlement_path.write_text(json.dumps(settlement), encoding="utf-8")
    with pytest.raises(ValueError, match="no longer binds"):
        import_label_results(
            packet_path, results, settlement_path, tmp_path / "labels.json",
        )


def test_incomplete_phase_cannot_publish_immutable_settlement(tmp_path):
    packet_path, packet = make_packet(tmp_path)
    results = tmp_path / "results.jsonl"
    ledger = tmp_path / "budget.sqlite"

    class StopsAfterOne:
        def __init__(self):
            self.calls = 0

        def __call__(self, url, payload, key, timeout, *, headers=None):
            assert headers and len(headers["Idempotency-Key"]) == 64
            if self.calls:
                raise ConnectionError("simulated uncertain transport")
            self.calls += 1
            return completed_response("A", 0), "first-request"

    with pytest.raises(RuntimeError, match="billing-uncertain"):
        dispatch_label_packet(
            packet_path, ledger, results, execute=True,
            environ={API_KEY_ENV: "unit-test-secret"}, transport=StopsAfterOne(),
            expected_packet_id=packet["packet_id"],
        )
    settlement = tmp_path / "settlement.json"
    with pytest.raises(api_dispatch.IncompleteLabelResults):
        seal_phase_settlement(packet_path, results, ledger, settlement)
    assert not settlement.exists()


def test_settlement_reparses_db_response_and_rejects_outcome_flip(tmp_path):
    packet_path, packet = make_packet(tmp_path)
    results = tmp_path / "results.jsonl"
    ledger = tmp_path / "budget.sqlite"
    dispatch_label_packet(
        packet_path, ledger, results, execute=True,
        environ={API_KEY_ENV: "unit-test-secret"},
        transport=FakeTransport(["A", "B"]),
        expected_packet_id=packet["packet_id"],
    )
    rows = [json.loads(line) for line in results.read_text(
        encoding="utf-8"
    ).splitlines()]
    rows[0]["outcome"], rows[1]["outcome"] = "B", "A"
    results.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    before_resume = results.read_bytes()
    resume_transport = FakeTransport([])
    with pytest.raises(ValueError, match="differs from provider response"):
        dispatch_label_packet(
            packet_path, ledger, results, execute=True,
            environ={API_KEY_ENV: "unit-test-secret"},
            transport=resume_transport,
            expected_packet_id=packet["packet_id"],
        )
    assert resume_transport.calls == []
    assert results.read_bytes() == before_resume
    settlement = tmp_path / "settlement.json"
    with pytest.raises(ValueError, match="differs from provider response"):
        seal_phase_settlement(packet_path, results, ledger, settlement)
    assert not settlement.exists()


def test_settlement_rejects_adjudication_bypass_rewrite(tmp_path):
    packet_path, packet = make_packet(tmp_path)
    results = tmp_path / "results.jsonl"
    ledger = tmp_path / "budget.sqlite"
    dispatch_label_packet(
        packet_path, ledger, results, execute=True,
        environ={API_KEY_ENV: "unit-test-secret"},
        transport=FakeTransport(["A", "A", "A"]),
        expected_packet_id=packet["packet_id"],
    )
    rows = [json.loads(line) for line in results.read_text(
        encoding="utf-8"
    ).splitlines()]
    rows[1]["outcome"] = "B"
    results.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    settlement = tmp_path / "settlement.json"
    with pytest.raises(ValueError, match="unplanned request"):
        seal_phase_settlement(packet_path, results, ledger, settlement)
    assert not settlement.exists()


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
        observation_ids=[canonical_observation_id(
            POOL_SHA, [index, 0, 1], phase="main",
            namespace_sha256=NAMESPACE_SHA, occurrence_index=index,
        ) for index in range(4)],
    )
    transport = ConcurrentTransport()
    result_path = tmp_path / "parallel.results.jsonl"
    ledger_path = tmp_path / "parallel.sqlite"
    summary = dispatch_label_packet(
        packet_path, ledger_path, result_path,
        execute=True, expected_packet_id=packet["packet_id"],
        environ={API_KEY_ENV: "unit-test-secret"}, transport=transport,
        workers=4,
    )
    assert summary["workers"] == 4
    assert transport.calls == 8
    assert transport.max_active >= 2
    assert len(result_path.read_text(encoding="utf-8").splitlines()) == 8
    imported = import_with_settlement(
        packet_path, result_path, ledger_path, tmp_path / "parallel.labels.json",
    )
    assert {row["prompt_index"] for row in imported["labels"]} == set(range(4))
    assert [row["observation_id"] for row in imported["labels"]] == [
        row["observation_id"] for row in packet["contexts"]
    ]
    assert {row["canonical_left_label"] for row in imported["labels"]} == {1}


def test_conflict_dispatches_one_evidence_bound_strict_adjudication(tmp_path):
    packet_path, packet = make_packet(tmp_path)
    results = tmp_path / "results.jsonl"
    transport = FakeTransport(["A", "A", "A"])
    ledger = tmp_path / "budget.sqlite"
    dispatch_label_packet(
        packet_path, ledger, results, execute=True,
        environ={API_KEY_ENV: "unit-test-secret"}, transport=transport,
        expected_packet_id=packet["packet_id"],
    )
    assert len(transport.calls) == 3
    assert transport.headers[0]["Idempotency-Key"] != transport.headers[1][
        "Idempotency-Key"
    ]
    records = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
    strict = records[-1]
    assert strict["request"]["request_type"] == "strict_binary_adjudication"
    assert strict["request"]["strict_binary"] is True
    assert strict["request"]["evidence_sha256"]
    enum = transport.calls[-1]["text"]["format"]["schema"]["properties"]["preferred"]["enum"]
    assert enum == ["A", "B"]
    imported = import_with_settlement(
        packet_path, results, ledger, tmp_path / "labels.json"
    )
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
    ledger = tmp_path / "budget.sqlite"
    dispatch_label_packet(
        packet_path, ledger, results, execute=True,
        environ={API_KEY_ENV: "unit-test-secret"}, transport=transport,
        expected_packet_id=packet["packet_id"],
    )
    records = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
    assert len(transport.calls) == 3
    assert transport.headers[0]["Idempotency-Key"] != transport.headers[1][
        "Idempotency-Key"
    ]
    assert records[0]["error"] == {"retryable": True, "type": "malformed_response"}
    assert records[0]["attempt"] == 0 and records[1]["attempt"] == 1
    assert import_with_settlement(
        packet_path, results, ledger, tmp_path / "labels.json"
    )["labels"][0]["canonical_left_label"] == 1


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
