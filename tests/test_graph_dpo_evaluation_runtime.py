import gzip
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest

from prism.budgeted_judge import prepare_manifest
from prism.api_budget import PRICE_DATE, USDBudget, usage_micro_usd
from prism.io import digest
from prism.graph_dpo.config import load_config
import prism.graph_dpo.evaluation_runtime as evaluation
import prism.graph_dpo.science_runtime as science
from prism.local_judge import run_packet
from prism.judges import APIJudge, _messages, _usage
from prism.graph_dpo.orchestrator import (
    build_plan,
    make_execution_authorization,
    make_stage_receipt,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiment.graph-dpo.yaml"
CONTINUATION_CONFIG = (
    ROOT / "configs" / "experiment.graph-dpo-continuation-v3.yaml"
)


class FakeTokenizer:
    chat_template = "fake-template-v1"
    eos_token_id = 2
    pad_token_id = 0
    padding_side = "left"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is True and add_generation_prompt is True
        return [1, 10 + len(messages), 2]


class FakeEvaluationBackend:
    input_paths = []

    def __init__(self, method):
        self.method = method
        self.binding = {
            "backend": "fake-offline", "method": method,
            "identity": hashlib.sha256(method.encode()).hexdigest(),
        }

    def generate(self, messages, *, seed, max_prompt_tokens,
                 max_response_tokens, temperature):
        assert temperature in (0, 1.0)
        if temperature == 0:
            assert max_prompt_tokens == 2047
            assert max_response_tokens == 2048
        else:
            assert max_prompt_tokens == 2048
            assert max_response_tokens == 512
        token = 100 + seed % 97
        policy = -2.0 if self.method == "pi0" else -1.0
        reference = -2.0
        return {
            "response": f"{self.method} response {seed} to {messages[-1]['content']}",
            "response_tokens": [token, 2],
            "eos": True, "truncated": False,
            "policy_sequence_logp": policy,
            "reference_sequence_logp": reference,
        }


def _pair(prompt, suffix):
    prefix = f"\n\nHuman: {prompt}\n\nAssistant: "
    return {
        "chosen": prefix + f"chosen-{suffix}",
        "rejected": prefix + f"rejected-{suffix}",
    }


def _raw_sources(tmp_path, config):
    raw = tmp_path / "raw"
    files = []
    for subset_index, subset in enumerate(config["data"]["subsets"]):
        for split in ("train", "test"):
            path = raw / subset / f"{split}.jsonl.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            count = 300 if split == "train" else 130
            rows = [
                _pair(
                    f"{subset}-{split}-prompt-{index}",
                    f"{subset_index}-{split}-{index}",
                )
                for index in range(count)
            ]
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row) + "\n")
            files.append({
                "subset": subset, "split": split,
                "path": path.relative_to(raw).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
    manifest = {
        "protocol": "hh_pinned_sources_v1",
        "source_id": config["data"]["source_id"],
        "revision": config["data"]["revision"],
        "files": files,
    }
    path = raw / "source.manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def config():
    return load_config(CONFIG)


@pytest.fixture()
def prepared(tmp_path, config):
    source = _raw_sources(tmp_path, config)
    training = tmp_path / "training-prompts"
    science.prepare_prompt_pool(
        config, source, training, tokenizer=FakeTokenizer(),
    )
    heldout = tmp_path / "evaluation-prompts"
    evaluation.prepare_evaluation_prompts(
        config, source, training, heldout, tokenizer=FakeTokenizer(),
    )
    return tmp_path, heldout


def _ifeval_assets(tmp_path):
    files = []
    for name in (
        "input.jsonl", "source.manifest.json", "nltk.manifest.json",
        "evaluation-assets.manifest.json",
    ):
        path = tmp_path / name
        path.write_text(name, encoding="utf-8")
        files.append(path)
    prompts = [{
        "id": str(index), "key": index,
        "prompt": f"official prompt {index}",
        "messages": [{"role": "user", "content": f"official prompt {index}"}],
        "instruction_id_list": ["fake"], "kwargs": [{}],
    } for index in range(evaluation.IFEVAL_PROMPTS)]
    settings = {
        "choices": {"benchmark": {
            "kind": "ifeval", "path": str(files[0]),
            "official_source_path": str(files[1]),
            "official_source_revision": "a" * 40,
        }},
        "benchmark": {
            "max_new_tokens": 2048, "max_prompt_tokens": 2047,
            "temperature": 0, "nltk_data_path": str(files[2]),
        },
    }

    def loader(*_):
        return settings, prompts, files

    def scorer(_settings, records):
        assert len(records) == evaluation.IFEVAL_PROMPTS
        return {"metrics": {
            "prompt_level_strict": 0.5,
            "instruction_level_strict": 0.6,
            "prompt_level_loose": 0.7,
            "instruction_level_loose": 0.8,
        }, "details": []}

    return files, loader, scorer


def _completed_through(plan, final_stage):
    receipts = {}
    for stage in plan["topological_order"]:
        receipts[stage] = make_stage_receipt(
            plan, stage, receipts,
            input_sha256={},
            output_sha256={f"test://{stage}": "0" * 64},
        )
        if stage == final_stage:
            return receipts
    raise AssertionError(f"Unknown stage: {final_stage}")


def test_contract_and_heldout_prompt_selection_are_frozen(prepared, config):
    _, heldout = prepared
    contract = evaluation.evaluation_contract(config)
    assert contract["hh"]["prompts"] == 500
    assert contract["generation"]["max_response_tokens"] == 512
    assert contract["ifeval"]["max_response_tokens"] == 2048
    assert contract["ifeval"]["max_prompt_tokens"] == 2047
    assert contract["ifeval"]["input_sha256"] == evaluation.IFEVAL_INPUT_SHA256
    assert contract["ifeval"]["nltk_version"] == "3.9.1"
    assert contract["judge"]["paid_dispatch_authorized"] is False
    assert contract["judge"]["evaluation_budget_usd"] is None
    dag = evaluation.evaluation_dag(config)
    assert dag["methods"] == list(evaluation.METHODS)
    assert dag["paid_dispatch_implemented"] is False
    assert not any("dispatch" in stage["name"] for stage in dag["stages"])
    manifest = science._read_json(heldout / "manifest.json")
    rows = science._read_rows(heldout / "prompts.jsonl")
    assert manifest["subset_counts"] == {
        subset: 125 for subset in config["data"]["subsets"]
    }
    assert manifest["training_graph_disjoint"] is True
    assert len(rows) == len({row["id"] for row in rows}) == 500
    assert all(row["source"]["split"] == "test" for row in rows)
    assert evaluation.hh_generation_seed(7) == evaluation.hh_generation_seed(7)


def test_generation_ifeval_judge_and_aggregate_are_offline_and_hash_bound(
        prepared, config, monkeypatch):
    tmp_path, heldout = prepared
    output = tmp_path / "evaluation"
    for method in evaluation.METHODS:
        backend = FakeEvaluationBackend(method)
        for shard in range(evaluation.DEFAULT_SHARDS):
            evaluation.generate_hh_shard(
                config, method, heldout, output, shard,
                backend=backend,
            )
        metrics = evaluation.merge_hh(config, method, heldout, output)
        assert metrics["prompts"] == 500
        assert metrics["mean_response_tokens"] == 2
        assert metrics["sequence_kl_mc"] == (0 if method == "pi0" else 1)

    assets, loader, scorer = _ifeval_assets(tmp_path)
    for method in evaluation.METHODS:
        backend = FakeEvaluationBackend(method)
        for shard in range(evaluation.DEFAULT_SHARDS):
            evaluation.generate_ifeval_shard(
                config, method, *assets, output, shard,
                backend=backend, benchmark_loader=loader,
            )
        report = evaluation.merge_ifeval(
            config, method, *assets, output,
            benchmark_loader=loader, scorer=scorer,
        )
        assert report["prompts"] == 541
        assert report["metrics"]["prompt_level_strict"] == 0.5

    packet_report = evaluation.export_judge_packet(
        config, heldout, output,
    )
    assert packet_report["tasks"] == 500 * 5 * 2
    assert packet_report["http_requests_sent"] == 0
    packet_path = Path(packet_report["packet"])
    dry = evaluation.validate_evaluation_dispatch_gate(packet_path)
    assert dry["http_requests_sent"] == 0
    with pytest.raises(PermissionError, match="no separate evaluation budget"):
        evaluation.validate_evaluation_dispatch_gate(
            packet_path, execute=True,
        )
    offline = evaluation.aggregate_evaluation(
        config, output, summary_namespace="offline",
    )
    assert offline["judge_status"] == "pending"
    assert (output / "summaries" / "offline" / "results.csv").is_file()
    with pytest.raises(RuntimeError, match="win-rate results are incomplete"):
        evaluation.aggregate_evaluation(
            config, output, summary_namespace="final",
        )
    with pytest.raises(ValueError, match="must never consume Judge"):
        evaluation.aggregate_evaluation(
            config, output, require_judge=True,
            summary_namespace="offline",
        )

    packet = science._read_json(packet_path)
    assert len(packet["tasks"]) == 5000
    assert sum(len(task["calls"]) for task in packet["tasks"]) == 15000
    forbidden_results = output / "judge" / "forbidden-results.jsonl"
    with pytest.raises(PermissionError, match="dispatch is unavailable"):
        run_packet(
            packet_path, forbidden_results, execute=True,
            transport=lambda *_: pytest.fail("Graph-DPO must not dispatch"),
        )
    assert not forbidden_results.exists()
    paid_profile = output / "judge" / "forbidden-paid-profile.json"
    paid_profile.write_text(json.dumps({
        "spending_usd": {"user_total": 40, "operational_total": 39},
    }), encoding="utf-8")
    paid_manifest = output / "judge" / "forbidden-paid-manifest.json"
    paid_ledger = output / "judge" / "forbidden-paid-ledger.sqlite"
    with pytest.raises(PermissionError, match="dispatch is unavailable"):
        prepare_manifest(
            [packet_path], paid_profile, paid_ledger, paid_manifest,
        )
    assert not paid_manifest.exists()
    assert not paid_ledger.exists()
    results = output / "judge" / "results.jsonl"
    ledger_path = output / "judge" / "evaluation-ledger.sqlite"
    ledger = USDBudget(
        ledger_path, total_usd=1.0, purposes={"evaluation": 1.0},
    )
    judge = APIJudge(
        {"judges": {"evaluation": packet["settings"]}}, "evaluation",
    )
    dispatch_rows = []
    with results.open("w", encoding="utf-8") as stream:
        for task in packet["tasks"]:
            # Prefer the canonical left method in both presentation orders.
            raw = "A" if task["order"] == "AB" else "B"
            label = 1 if raw == "A" else 0
            call = task["calls"][0]
            identity = f"{packet['packet_id']}/{task['id']}/0/0"
            payload = judge._payload(_messages(
                task["messages"], task["left"], task["right"],
                "evaluation", protocol=packet["judge_protocol"],
            ))
            payload_sha = hashlib.sha256(json.dumps(
                payload, ensure_ascii=False, sort_keys=True,
            ).encode("utf-8")).hexdigest()
            request_id = f"req-{len(dispatch_rows):05d}"
            response_id = f"resp-{len(dispatch_rows):05d}"
            response = {
                "id": response_id, "status": "completed",
                "model": packet["settings"]["model"],
                "service_tier": "default",
                "usage": {"input_tokens": 9, "output_tokens": 1},
            }
            charged = usage_micro_usd(
                packet["settings"]["model"], response["usage"], "default",
            )
            dispatch_rows.append((
                identity, "evaluation", packet["settings"]["model"],
                payload_sha, charged, charged, "completed",
                json.dumps(response), request_id,
            ))
            record = {
                "packet_id": packet["packet_id"],
                "task_id": task["id"], "attempt": 0,
                "result": {
                    "label": label, "raw": raw,
                    "flip": call["flip"], "seed": call["seed"],
                    "judge_protocol": packet["judge_protocol"],
                    "backend": packet["settings"]["backend"],
                    "configured_model": packet["settings"]["model"],
                    "request_endpoint": packet["request_endpoint"],
                    "judge_profile_sha256":
                        packet["graph_dpo"]["judge_profile_sha256"],
                    "model": packet["settings"]["model"],
                    "request_id": request_id, "response_id": response_id,
                    "response_status": "completed",
                    "usage": _usage(response),
                    "budget_transport": {
                        "dispatch_id": identity,
                        "replayed_response": False,
                        "price_date": PRICE_DATE,
                    },
                },
            }
            stream.write(json.dumps(record) + "\n")
    with ledger.transaction() as database:
        database.executemany(
            "INSERT INTO dispatch VALUES (?,?,?,?,?,?,?,?,?)",
            dispatch_rows,
        )
    first = json.loads(results.read_text(encoding="utf-8").splitlines()[0])
    first["result"]["configured_model"] = "wrong-model"
    bad_results = output / "judge" / "bad-identity.jsonl"
    bad_results.write_text(json.dumps(first) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="model/backend/endpoint/profile"):
        evaluation.import_judge_results(
            packet_path, bad_results, tmp_path / "bad-judge-import",
        )
    plan = build_plan(config, run_root=str(tmp_path))
    completed = _completed_through(plan, "evaluation_judge_export")
    authorization = make_execution_authorization(
        plan, stages=["evaluation_judge_import"], scopes=["stage_execute"],
        authority_note="User explicitly authorized this evaluation import",
        nonce="evaluation-import-test-0001",
    )
    budget = {
        "protocol": evaluation.AUTHORIZATION_PROTOCOL,
        "packet_id": packet["packet_id"],
        "purpose": "graph_dpo_final_evaluation",
        "authorized_by_user": True,
        "training_label_budget_reuse": False,
        "budget_usd": 1.0,
        "ledger_path": str(ledger_path.resolve()),
        "ledger_sha256": digest(ledger_path),
        "results_sha256": digest(results),
    }
    with sqlite3.connect(ledger_path) as database:
        contract = database.execute(
            "SELECT value FROM contract WHERE id=1"
        ).fetchone()[0]
    budget["ledger_contract_sha256"] = hashlib.sha256(
        contract.encode("utf-8")
    ).hexdigest()
    budget["authorization_sha256"] = evaluation._hash_json(budget)
    budget_path = output / "judge" / "budget-authorization.json"
    budget_path.write_text(json.dumps(budget), encoding="utf-8")
    with pytest.raises(PermissionError, match="isolated-ledger"):
        evaluation.import_judge_results(packet_path, results, output)
    gate = evaluation.validate_evaluation_dispatch_gate(
        packet_path, budget_path, execute=True, results_path=results,
    )
    tampered_records = [
        json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()
    ]
    tampered_records[0]["result"].pop("request_id")
    missing_evidence = output / "judge" / "missing-request-evidence.jsonl"
    missing_evidence.write_text(
        "\n".join(json.dumps(row) for row in tampered_records) + "\n",
        encoding="utf-8",
    )
    bad_gate = {**gate, "results_sha256": digest(missing_evidence)}
    with pytest.raises(ValueError, match="isolated-ledger evidence"):
        evaluation._audit_judge_result_ledger(
            packet, missing_evidence, bad_gate,
        )
    monkeypatch.setattr(
        evaluation, "_verify_evaluation_dependencies", lambda *_: {},
    )
    with pytest.raises(RuntimeError, match="disabled for v2"):
        evaluation.seal_manual_evaluation_judge_import(
            plan, authorization, budget_path,
            authorization_token=authorization["authorization_sha256"],
            confirm_plan_sha256=plan["plan_sha256"],
            completed_receipts=completed,
        )
    imported = evaluation.import_judge_results(
        packet_path, results, output, budget_gate=gate,
    )
    assert imported["valid_judgments"] == 500 * 5 * 2
    assert all(row["win_rate"] == 1 for row in imported["comparisons"])
    offline_after_judge = evaluation.aggregate_evaluation(
        config, output, summary_namespace="offline",
    )
    assert offline_after_judge["judge_status"] == "pending"
    assert all(
        comparison["win_rate"] is None
        for comparison in offline_after_judge["comparisons"]
    )
    default_after_judge = evaluation.aggregate_evaluation(config, output)
    assert default_after_judge["judge_status"] == "pending"
    summary = evaluation.aggregate_evaluation(
        config, output, summary_namespace="final",
    )
    assert summary["judge_status"] == "complete"
    assert summary["training_label_budget_reused"] is False
    assert [row["method"] for row in summary["rows"]] == list(evaluation.METHODS)
    assert summary["rows"][0]["ifeval_prompt_level_loose"] == 0.7
    assert summary["rows"][0]["ifeval_instruction_level_loose"] == 0.8
    assert (output / "summaries" / "final" / "results.csv").is_file()


def test_generation_receipt_detects_tampering(prepared, config):
    tmp_path, heldout = prepared
    output = tmp_path / "tamper"
    evaluation.generate_hh_shard(
        config, "pi0", heldout, output, 0,
        backend=FakeEvaluationBackend("pi0"),
    )
    shard, receipt = evaluation._shard_paths(
        output, "hh", "pi0", 0, evaluation.DEFAULT_SHARDS,
    )
    shard.write_text(shard.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        science.verify_receipt(receipt, expected_stage="generate_hh_shard")


def test_append_jsonl_recovers_only_one_partial_tail(tmp_path):
    target = tmp_path / "resume.jsonl"
    complete = b'{"index":0}\n{"index":1}\n'
    target.write_bytes(complete + b'{"index":')
    assert evaluation._resume_jsonl_prefix(target) == [
        {"index": 0}, {"index": 1},
    ]
    assert target.read_bytes() == complete

    target.write_bytes(complete + b'{"index":2}')
    with pytest.raises(ValueError, match="complete unterminated"):
        evaluation._resume_jsonl_prefix(target)

    target.write_bytes(b'{"index":0}\nnot-json\n{"index":')
    with pytest.raises(ValueError, match="complete prefix is corrupt"):
        evaluation._resume_jsonl_prefix(target)


def _full_ifeval_asset_bundle(tmp_path, monkeypatch):
    root = tmp_path / "evaluation-assets-v1"

    def publish(relative, payload):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return path

    source_files = {}
    for relative in sorted(evaluation._IFEVAL_SOURCE_PAYLOADS):
        path = publish(f"assets/ifeval/{relative}", relative.encode())
        source_files[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    publish("assets/ifeval/source-manifest.json", json.dumps({
        "repository": "https://github.com/google-research/google-research",
        "revision": "e6890f85757dd84e27ca6df2dd30651dafad28e0",
        "files": source_files,
        "note": "test fixture",
    }).encode())
    nltk_files = {}
    for relative in sorted(evaluation._IFEVAL_NLTK_PAYLOADS):
        path = publish(f"assets/nltk_data/{relative}", relative.encode())
        nltk_files[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    publish("assets/nltk_data/resource-manifest.json", json.dumps({
        "nltk_version": evaluation.IFEVAL_NLTK_VERSION,
        "resources": ["punkt", "punkt_tab"], "files": nltk_files,
    }).encode())
    prepared = publish("data/small/ifeval.jsonl", b"fixture-input\n")
    monkeypatch.setattr(
        evaluation, "IFEVAL_INPUT_SHA256",
        hashlib.sha256(prepared.read_bytes()).hexdigest(),
    )
    publish("raw/ifeval_input_data.jsonl", b"raw-fixture\n")
    publish("asset-audit.json", b"{}\n")
    files = {
        path.relative_to(root).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(root.rglob("*")) if path.is_file()
    }
    assert len(files) == evaluation.IFEVAL_ASSET_PAYLOADS
    manifest = root / "evaluation-assets.manifest.json"
    manifest.write_text(json.dumps({
        "kind": evaluation.IFEVAL_ASSET_MANIFEST_KIND,
        "version": evaluation.IFEVAL_ASSET_MANIFEST_VERSION,
        "checker_revision": "e6890f85757dd84e27ca6df2dd30651dafad28e0",
        "dataset_revision": evaluation.IFEVAL_DATASET_REVISION,
        "nltk_version": evaluation.IFEVAL_NLTK_VERSION,
        "files": files,
    }), encoding="utf-8")
    return (
        prepared, root / "assets" / "ifeval",
        root / "assets" / "nltk_data", manifest,
    )


def test_unified_ifeval_assets_require_exact_132_payloads(
        tmp_path, monkeypatch):
    paths = _full_ifeval_asset_bundle(tmp_path, monkeypatch)
    expected_manifest = digest(paths[3])
    verified = evaluation._validate_evaluation_assets(
        *paths, expected_manifest_sha256=expected_manifest,
    )
    assert len(verified) == evaluation.IFEVAL_ASSET_PAYLOADS + 1
    with pytest.raises(ValueError, match="manifest SHA-256 changed"):
        evaluation._validate_evaluation_assets(
            *paths, expected_manifest_sha256="0" * 64,
        )
    target = paths[2] / "tokenizers" / "punkt_tab" / "english" / "README"
    # The canonical set has no per-language README; one extra payload is fatal.
    target.write_text("extra", encoding="utf-8")
    with pytest.raises(ValueError, match="missing or unlisted"):
        evaluation._validate_evaluation_assets(*paths)

    incomplete = tmp_path / "incomplete-nltk"
    resource = incomplete / "tokenizers" / "punkt" / "english.pickle"
    resource.parent.mkdir(parents=True)
    resource.write_bytes(b"only-one")
    (incomplete / "resource-manifest.json").write_text(json.dumps({
        "nltk_version": evaluation.IFEVAL_NLTK_VERSION,
        "resources": ["punkt", "punkt_tab"],
        "files": {"tokenizers/punkt/english.pickle": hashlib.sha256(
            resource.read_bytes()
        ).hexdigest()},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest changed"):
        evaluation._validate_ifeval_nltk_assets(incomplete)


def test_dependency_outputs_and_training_prompt_source_are_physically_bound(
        tmp_path, config):
    root = tmp_path / "run"
    plan = build_plan(config, run_root=str(root))
    source = _raw_sources(tmp_path / "source-a", config)
    prompts = root / "data" / "prompts"
    science.prepare_prompt_pool(
        config, source, prompts, tokenizer=FakeTokenizer(),
    )
    completed = _completed_through(plan, "preflight")
    receipt = prompts / "receipt.json"
    dag = make_stage_receipt(
        plan, "prompt_pool_prepare", completed,
        input_sha256={str(source): digest(source)},
        output_sha256={str(receipt): digest(receipt)},
    )
    completed["prompt_pool_prepare"] = dag
    dag_path = root / "receipts" / "prompt_pool_prepare.json"
    dag_path.parent.mkdir(parents=True)
    dag_path.write_text(json.dumps(dag), encoding="utf-8")
    bound = evaluation._verify_training_prompt_provenance(
        plan, completed, source,
    )
    assert bound["internal_receipt"] == receipt

    changed_source = tmp_path / "source-b.json"
    changed = json.loads(source.read_text(encoding="utf-8"))
    changed["audit_note"] = "different manifest bytes"
    changed_source.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="source manifest differ"):
        evaluation._verify_training_prompt_provenance(
            plan, completed, changed_source,
        )

    original = receipt.read_bytes()
    receipt.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="DAG output changed"):
        evaluation._verify_dependency_outputs(
            plan, "prompt_pool_prepare", completed,
        )


def test_evaluation_stage_wrapper_uses_one_backend_and_final_adapter(
        tmp_path, config, monkeypatch):
    config = load_config(CONTINUATION_CONFIG)
    run_root = tmp_path / "run"
    plan = build_plan(config, run_root=str(run_root))
    completed = _completed_through(plan, "dpo_ours_continuation")
    stage = "evaluation_generate_pilot_graph"
    authorization = make_execution_authorization(
        plan, stages=[stage], scopes=["stage_execute"],
        authority_note="User explicitly authorized this evaluation stage",
        nonce="evaluation-wrapper-test-0001",
    )
    cache = tmp_path / "hf"
    profile = {
        "hf_cache_dir": str(cache),
        "source_manifest_path": str(cache / "hh" / "source.json"),
        "ifeval_input_path": str(cache / "ifeval" / "input.jsonl"),
        "ifeval_official_source_path": str(cache / "ifeval" / "source"),
        "ifeval_nltk_data_path": str(cache / "ifeval" / "nltk"),
        "ifeval_assets_manifest_path": str(
            cache / "ifeval" / "assets.manifest.json"
        ),
    }
    asset_manifest = Path(profile["ifeval_assets_manifest_path"])
    asset_manifest.parent.mkdir(parents=True)
    asset_manifest.write_text("fixture manifest", encoding="utf-8")
    profile["ifeval_assets_manifest_sha256"] = digest(asset_manifest)
    active = FakeEvaluationBackend("pilot_graph")
    calls = []

    def fake_hh(_config, method, prompt_dir, output, shard_index, *,
                adapter_dir, backend):
        calls.append(("hh", method, prompt_dir, output, shard_index,
                      adapter_dir, backend))
        return {"suite": "hh"}

    def fake_ifeval(_config, method, ifeval_input, official_source,
                    nltk_data, assets_manifest, output, shard_index, *,
                    adapter_dir, backend, benchmark_loader):
        calls.append((
            "ifeval", method, ifeval_input, official_source, nltk_data,
            assets_manifest, output, shard_index, adapter_dir, backend,
            benchmark_loader,
        ))
        return {"suite": "ifeval"}

    finalized = {}

    def fake_finalize(_plan, received_stage, received, output, method, *,
                      inputs, **identity):
        finalized.update(
            stage=received_stage, receipts=received, output=output,
            method=method, inputs=inputs, identity=identity,
        )
        return {"sealed": True}

    monkeypatch.setattr(evaluation, "generate_hh_shard", fake_hh)
    monkeypatch.setattr(evaluation, "generate_ifeval_shard", fake_ifeval)
    monkeypatch.setattr(evaluation, "_finalize_evaluation_array", fake_finalize)
    monkeypatch.setattr(
        evaluation, "_profile_hf_path", lambda value, key: Path(value[key]),
    )
    monkeypatch.setattr(
        evaluation, "_verify_evaluation_dependencies", lambda *_: {},
    )
    training_paths = {
        "dag_receipt": run_root / "receipts" / "dpo_ours_continuation.json",
        "training_receipt": (
            run_root / "training" / "pilot_graph" / "training_receipt.json"
        ),
        "adapter_receipt": (
            run_root / "training" / "pilot_graph"
            / "final_adapter.receipt.json"
        ),
        "adapter": run_root / "training" / "pilot_graph" / "final_adapter",
    }
    monkeypatch.setattr(
        evaluation, "_verify_method_training_artifacts",
        lambda *_: training_paths,
    )
    result = evaluation.execute_evaluation_stage(
        plan, stage, config, profile, authorization,
        authorization_token=authorization["authorization_sha256"],
        confirm_plan_sha256=plan["plan_sha256"],
        completed_receipts=completed, array_index=7, backend=active,
        benchmark_loader="official-loader",
    )

    adapter = run_root / "training" / "pilot_graph" / "final_adapter"
    assert [call[0] for call in calls] == ["hh", "ifeval"]
    assert calls[0][-2:] == (adapter, active)
    assert calls[1][-3:] == (adapter, active, "official-loader")
    assert finalized["method"] == "pilot_graph"
    assert finalized["identity"]["model_binding_sha256"] == (
        evaluation._binding_hash(active.binding)
    )
    assert set(training_paths.values()) - {adapter} <= set(finalized["inputs"])
    assert result["stage_complete"] is True
    assert result["paid_api_calls_started"] is False
    asset_manifest.write_text("self-consistent replacement", encoding="utf-8")
    with pytest.raises(ValueError, match="Profile-bound IFEval"):
        evaluation.execute_evaluation_stage(
            plan, stage, config, profile, authorization,
            authorization_token=authorization["authorization_sha256"],
            confirm_plan_sha256=plan["plan_sha256"],
            completed_receipts=completed, array_index=7, backend=active,
            benchmark_loader="official-loader",
        )


def test_adapter_requires_training_dag_training_and_adapter_receipts(
        tmp_path, config):
    from prism.graph_dpo.dpo_train import artifact_tree_sha256

    root = tmp_path / "run"
    plan = build_plan(config, run_root=str(root))
    completed = _completed_through(plan, "dpo_ours_continuation")
    completed.pop("dpo_ours_continuation")
    output = root / "training" / "pilot_graph"
    adapter = output / "final_adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    weights = adapter / "adapter_model.safetensors"
    weights.write_bytes(b"adapter-weights")
    adapter_receipt = {
        "protocol": "graph_dpo_peft_adapter_save_v1",
        "directory": str(adapter),
        "tree_sha256": artifact_tree_sha256(adapter),
        "files": {
            item.relative_to(adapter).as_posix(): digest(item)
            for item in sorted(adapter.rglob("*")) if item.is_file()
        },
    }
    adapter_receipt_path = output / "final_adapter.receipt.json"
    adapter_receipt_path.write_text(
        json.dumps(adapter_receipt), encoding="utf-8",
    )
    training_receipt = {
        "protocol": "graph_dpo_training_execution_receipt_v1",
        "run": "ours_continuation",
        "training_contract_sha256": "1" * 64,
        "execution_plan_sha256": plan["plan_sha256"],
        "execution_authorization_sha256": "2" * 64,
        "dataset_receipt_sha256": "3" * 64,
        "global_step": 288, "metrics": {},
        "warmup_checkpoint": None, "warmup_checkpoint_sha256": None,
        "adapter_receipt": adapter_receipt,
    }
    training_receipt["receipt_sha256"] = science._hash_json(training_receipt)
    training_receipt_path = output / "training_receipt.json"
    training_receipt_path.write_text(
        json.dumps(training_receipt), encoding="utf-8",
    )
    stage = "dpo_ours_continuation"
    dag = make_stage_receipt(
        plan, stage, completed, input_sha256={},
        output_sha256={str(training_receipt_path): digest(training_receipt_path)},
    )
    completed[stage] = dag
    dag_path = root / "receipts" / f"{stage}.json"
    dag_path.parent.mkdir(parents=True)
    dag_path.write_text(json.dumps(dag), encoding="utf-8")
    authorization = {"authorization_sha256": "2" * 64}

    bound = evaluation._verify_method_training_artifacts(
        plan, "pilot_graph", completed, authorization,
    )
    assert bound == {
        "dag_receipt": dag_path,
        "training_receipt": training_receipt_path,
        "adapter_receipt": adapter_receipt_path,
        "adapter": adapter,
    }

    with pytest.raises(ValueError, match="plan or authorization"):
        evaluation._verify_method_training_artifacts(
            plan, "pilot_graph", completed,
            {"authorization_sha256": "4" * 64},
        )

    original_weights = weights.read_bytes()
    weights.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="LoRA adapter"):
        evaluation._verify_method_training_artifacts(
            plan, "pilot_graph", completed, authorization,
        )
    weights.write_bytes(original_weights)

    original_training = training_receipt_path.read_bytes()
    training_receipt_path.write_bytes(original_training + b" ")
    with pytest.raises(ValueError, match="does not bind its training receipt"):
        evaluation._verify_method_training_artifacts(
            plan, "pilot_graph", completed, authorization,
        )
    training_receipt_path.write_bytes(original_training)

    changed = dict(dag)
    changed["receipt_sha256"] = "f" * 64
    dag_path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from admission"):
        evaluation._verify_method_training_artifacts(
            plan, "pilot_graph", completed, authorization,
        )
