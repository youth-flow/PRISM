from copy import deepcopy
import json
from pathlib import Path

import pytest

from prism.graph_dpo.cli import main
from prism.graph_dpo.api_labeling import canonical_observation_id
from prism.graph_dpo.config import load_config
from prism.graph_dpo.orchestrator import (
    DPO_STAGES,
    EVALUATION_RUNS,
    build_plan,
    make_execution_authorization,
    make_stage_receipt,
    ready_stages,
    stage_admission,
    validate_plan,
    validate_stage_receipt,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiment.graph-dpo.yaml"
SHA = "0" * 64


def _stages(plan):
    return {spec["stage"]: spec for spec in plan["stages"]}


def test_plan_freezes_32_shards_and_saltcity_launchers():
    plan = build_plan(load_config(CONFIG))
    stages = _stages(plan)

    assert plan["dimensions"] == {
        "prompts": 1024,
        "candidates_per_prompt": 6,
        "candidate_edges": 15360,
        "shards": 32,
        "prompts_per_shard": 32,
        "pilot_preferences": 1024,
        "adaptive_main_preferences": 8192,
        "direct_preferences_per_arm": 9216,
    }
    for name in (
        "candidate_rollout_shards",
        "pilot_forward_shards", *[f"evaluation_generate_{run}"
                                   for run in EVALUATION_RUNS],
    ):
        resource = stages[name]["resource"]
        assert resource["gpus_per_task"] == 1
        assert resource["array"] == {
            "first": 0, "last": 31, "count": 32, "max_parallel": 8,
            "slurm_expression": "0-31%8",
            "shard_index_source": "SLURM_ARRAY_TASK_ID",
        }

    assert tuple(plan["dpo_stages"]) == DPO_STAGES
    assert {
        "preflight", "prompt_pool_prepare", "candidate_rollout_shards",
        "candidate_pool_merge", "warmup_manifest", "pilot_label_export",
        "pilot_forward_shards", "pilot_forward_merge", "graph_design_solve",
        "willma_design_solve", "mixed_size_manifests", "main_label_export",
    } <= set(plan["runtime_coverage"]["implemented"])
    assert set(DPO_STAGES) <= set(plan["runtime_coverage"]["implemented"])
    assert set(DPO_STAGES).isdisjoint(plan["runtime_coverage"]["missing_adapters"])
    assert plan["evaluation_runs"] == [
        "pi0", "pilot_graph", "han_goyal_ma_v2_global", "uniform_global",
    ]
    assert plan["runtime_coverage"]["missing_adapters"] == []
    for name in DPO_STAGES:
        resource = stages[name]["resource"]
        assert resource["gpus"] == 4
        assert resource["cpus_per_task"] == 32
        assert resource["memory_gib"] == 256
        assert resource["launcher"]["argv_prefix"] == [
            "torchrun", "--standalone", "--nproc_per_node=4",
        ]
        assert resource["launcher"]["world_size"] == 4


def test_dag_separates_adaptive_and_direct_training_paths():
    plan = build_plan(load_config(CONFIG))
    stages = _stages(plan)

    assert stages["willma_design_solve"]["dependencies"] == ["candidate_pool_merge"]
    assert stages["graph_design_solve"]["dependencies"] == [
        "candidate_pool_merge", "pilot_forward_merge",
    ]
    assert stages["mixed_size_manifests"]["dependencies"] == [
        "candidate_pool_merge", "graph_design_solve", "willma_design_solve",
    ]
    assert stages["dpo_ours_continuation"]["dependencies"] == [
        "dpo_ours_warmup", "mixed_size_manifests", "main_label_import",
    ]
    assert stages["dpo_ours_warmup"]["dependencies"] == [
        "warmup_manifest", "pilot_label_import",
    ]
    assert stages["dpo_willma_direct"]["dependencies"] == [
        "mixed_size_manifests", "main_label_import",
    ]
    assert stages["dpo_uniform_direct"]["dependencies"] == [
        "mixed_size_manifests", "main_label_import",
    ]
    assert "dpo_ours_warmup" not in stages["dpo_willma_direct"]["dependencies"]
    assert plan["fairness"]["adaptive_step_intervals"] == [[0, 32], [32, 288]]
    assert plan["fairness"]["direct_step_interval"] == [0, 288]

    assert stages["evaluation_prompt_prepare"]["dependencies"] == [
        "prompt_pool_prepare",
    ]
    assert stages["evaluation_generate_pi0"]["dependencies"] == [
        "evaluation_prompt_prepare",
    ]
    assert stages["evaluation_generate_pilot_graph"]["dependencies"] == [
        "evaluation_prompt_prepare", "dpo_ours_continuation",
    ]
    assert stages[
        "evaluation_generate_han_goyal_ma_v2_global"
    ]["dependencies"] == [
        "evaluation_prompt_prepare", "dpo_willma_direct",
    ]
    assert stages["evaluation_generate_uniform_global"]["dependencies"] == [
        "evaluation_prompt_prepare", "dpo_uniform_direct",
    ]
    assert not any("warmup" in name for name in plan["evaluation_runs"])

    order = plan["topological_order"]
    for stage, spec in stages.items():
        for dependency in spec["dependencies"]:
            assert order.index(dependency) < order.index(stage)


def test_plan_is_deterministic_and_ignores_local_config_path():
    config = load_config(CONFIG)
    left = build_plan(config)
    moved = deepcopy(config)
    moved["_config_path"] = "D:/different/checkout/experiment.graph-dpo.yaml"
    right = build_plan(moved)
    assert left == right
    assert validate_plan(left) is left

    changed = deepcopy(left)
    changed["dimensions"]["prompts"] += 1
    with pytest.raises(ValueError, match="plan hash"):
        validate_plan(changed)


def test_hash_bound_receipts_unlock_only_dependency_ready_stages():
    plan = build_plan(load_config(CONFIG))
    assert ready_stages(plan, {}) == ["preflight"]

    preflight = make_stage_receipt(
        plan, "preflight", {}, input_sha256={},
        output_sha256={"contracts/preflight.json": SHA},
    )
    receipts = {"preflight": preflight}
    assert ready_stages(plan, receipts) == ["prompt_pool_prepare"]

    prompts = make_stage_receipt(
        plan, "prompt_pool_prepare", receipts,
        input_sha256={"sources.json": SHA},
        output_sha256={"data/prompts/receipt.json": "3" * 64},
    )
    receipts["prompt_pool_prepare"] = prompts
    assert "candidate_rollout_shards" in ready_stages(plan, receipts)
    assert "evaluation_prompt_prepare" in ready_stages(plan, receipts)

    rollout = make_stage_receipt(
        plan, "candidate_rollout_shards", receipts,
        input_sha256={"contracts/preflight.json": SHA},
        output_sha256={"candidate_pool/shards": "1" * 64},
    )
    receipts["candidate_rollout_shards"] = rollout
    assert "candidate_pool_merge" in ready_stages(plan, receipts)
    validate_stage_receipt(
        plan, rollout, expected_stage="candidate_rollout_shards",
        completed_receipts={"preflight": preflight, "prompt_pool_prepare": prompts},
    )

    mutated = deepcopy(rollout)
    mutated["output_sha256"]["candidate_pool/shards"] = "2" * 64
    with pytest.raises(ValueError, match="mutated"):
        validate_stage_receipt(plan, mutated)


def test_stage_admission_is_fail_closed_even_when_ready():
    plan = build_plan(load_config(CONFIG))
    value = stage_admission(plan, "preflight", {})
    assert value["ready"] is True
    assert value["dry_run"] is True
    assert value["execution_supported"] is True
    assert value["jobs_submitted"] is False
    assert value["network_calls_started"] is False
    assert value["models_loaded"] is False
    assert value["gpus_touched"] is False
    with pytest.raises(PermissionError, match="authorization"):
        stage_admission(plan, "preflight", {}, execute=True)

    authorization = make_execution_authorization(
        plan, stages=["preflight", "prompt_pool_prepare"],
        scopes=["stage_execute"],
        authority_note="User explicitly authorized the new graph experiment",
        nonce="unit-test-nonce-0001",
    )
    admitted = stage_admission(
        plan, "preflight", {}, execute=True, authorization=authorization,
        authorization_token=authorization["authorization_sha256"],
        confirm_plan_sha256=plan["plan_sha256"],
    )
    assert admitted["execution_authorized"] is True
    preflight = make_stage_receipt(
        plan, "preflight", {}, input_sha256={},
        output_sha256={"contracts/preflight.json": SHA},
    )
    prompt_admission = stage_admission(
        plan, "prompt_pool_prepare", {"preflight": preflight}, execute=True,
        authorization=authorization,
        authorization_token=authorization["authorization_sha256"],
        confirm_plan_sha256=plan["plan_sha256"],
    )
    assert prompt_admission["execution_supported"] is True
    assert prompt_admission["execution_authorized"] is True


def test_cli_writes_plan_and_rejects_execute(tmp_path, capsys):
    path = tmp_path / "plan.json"
    main(["plan", "--config", str(CONFIG), "--output", str(path)])
    capsys.readouterr()
    value = json.loads(path.read_text(encoding="utf-8"))
    assert value["execution"]["jobs_submitted"] is False
    assert value["execution"]["models_loaded"] is False

    main(["show", "--plan", str(path), "--stage", "dpo_ours_warmup"])
    shown = json.loads(capsys.readouterr().out)
    assert shown["resource"]["launcher"]["kind"] == "torchrun"

    with pytest.raises(SystemExit) as error:
        main(["stage", "--plan", str(path), "--stage", "preflight", "--execute"])
    assert error.value.code == 2


def test_cli_label_export_dispatch_dry_run_and_status(tmp_path, capsys):
    edges = tmp_path / "edges.json"
    observation_ids = tmp_path / "observation-ids.json"
    prompts = tmp_path / "prompts.json"
    packet = tmp_path / "packet.json"
    ledger = tmp_path / "budget.sqlite"
    results = tmp_path / "results.jsonl"
    edges.write_text("[[0,0,1]]", encoding="utf-8")
    observation_ids.write_text(json.dumps([
        canonical_observation_id(
            "a" * 64, [0, 0, 1], phase="pilot",
            namespace_sha256="b" * 64, occurrence_index=0,
        )
    ]), encoding="utf-8")
    prompts.write_text(json.dumps({
        "0": {
            "conversation": [{"role": "user", "content": "Help."}],
            "candidate_responses": {"0": "left", "1": "right"},
        }
    }), encoding="utf-8")
    main([
        "label-export", "--pool-sha256", "a" * 64, "--phase", "pilot",
        "--edges-json", str(edges), "--prompt-records-json", str(prompts),
        "--observation-ids-json", str(observation_ids),
        "--packet", str(packet),
    ])
    exported = json.loads(capsys.readouterr().out)
    assert exported["packet_id"]
    main([
        "label-dispatch", "--packet", str(packet), "--ledger", str(ledger),
        "--results", str(results),
    ])
    dry_run = json.loads(capsys.readouterr().out)
    assert dry_run["network_calls_started"] is False
    assert not ledger.exists() and not results.exists()
    main([
        "label-status", "--packet", str(packet), "--results", str(results),
    ])
    status = json.loads(capsys.readouterr().out)
    assert status["pending_edges"] == 1

    with pytest.raises(SystemExit) as error:
        main([
            "label-dispatch", "--packet", str(packet), "--ledger", str(ledger),
            "--results", str(results), "--execute",
        ])
    assert error.value.code == 2

