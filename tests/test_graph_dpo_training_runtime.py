import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from prism.graph_dpo.api_labeling import (
    canonical_edge_id,
    canonical_observation_id,
)
from prism.graph_dpo.config import load_config
from prism.graph_dpo.dpo_train import (
    OURS_CONTINUATION,
    OURS_WARMUP,
)
from prism.graph_dpo.orchestrator import (
    build_plan,
    make_execution_authorization,
    make_stage_receipt,
)
import prism.graph_dpo.science_runtime as science
import prism.graph_dpo.training_runtime as runtime


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiment.graph-dpo.yaml"
CONTINUATION_CONFIG = ROOT / "configs" / "experiment.graph-dpo-continuation-v3.yaml"


@pytest.fixture
def config():
    return load_config(CONFIG)


def _pool(tmp_path, config, response_factory=None):
    root = tmp_path / "pool"
    root.mkdir()
    rows = []
    for prompt in range(1024):
        messages = [{"role": "user", "content": f"prompt-{prompt}"}]
        for candidate in range(6):
            response = (f"response-{prompt}-{candidate}" if response_factory is None
                        else response_factory(prompt, candidate))
            rows.append({
                "prompt_index": prompt, "candidate_index": candidate,
                "prompt_id": f"p{prompt}", "messages": messages,
                "prompt_tokens": [prompt + 1],
                "response_tokens": [candidate + 10],
                "response": response,
                "forced_feature_eos": False,
                "seed": 11 + prompt * 6 + candidate,
            })
    science._publish_jsonl(root / "pool.jsonl", rows)
    science._publish_npz(
        root / "pool.npz", features=np.zeros((1024, 6, 4), np.float32),
        sequence_logps=-np.ones((1024, 6), np.float64),
    )
    body = {
        "protocol": science.POOL_PROTOCOL,
        "config_sha256": science._hash_json({
            key: value for key, value in config.items() if not key.startswith("_")
        }),
        "model": config["model"], "prompt_pool_sha256": "1" * 64,
        "prompts": 1024, "candidates_per_prompt": 6,
        "candidate_edges": 15360, "feature_dimension": 4, "shards": 32,
        "shard_sha256": [str(index).zfill(64) for index in range(32)],
        "seed_protocol": science.ROLLOUT_SEED_PROTOCOL,
        "rows_sha256": science.digest(root / "pool.jsonl"),
        "arrays_sha256": science.digest(root / "pool.npz"),
    }
    body["pool_sha256"] = science._hash_json(body)
    science._publish_json(root / "manifest.json", body)
    science._receipt(
        root / "receipt.json", stage="merge_candidate_pool", inputs=[],
        outputs=[root / "pool.jsonl", root / "pool.npz", root / "manifest.json"],
        metadata={"pool_sha256": body["pool_sha256"]},
    )
    return root, body


def _labels(path, pool_sha, edges, observation_ids, phase="pilot"):
    assert len(edges) == len(observation_ids)
    labels = []
    for index, (edge, observation_id) in enumerate(zip(edges, observation_ids)):
        prompt, left, right = edge
        labels.append({
            "edge_id": observation_id,
            "observation_id": observation_id,
            "canonical_edge_id": canonical_edge_id(pool_sha, edge, phase=phase),
            "phase": phase, "prompt_index": prompt,
            "canonical_left": left, "canonical_right": right,
            "canonical_left_label": index % 2,
            "base_request_ids": {"AB": "a" * 64, "BA": "b" * 64},
            "adjudication_request_id": None,
        })
    value = {
        "schema_version": 2,
        "protocol": runtime.IMPORT_PROTOCOL,
        "packet_id": "c" * 64,
        "phase": phase,
        "input_sha256": {
            "packet.json": "d" * 64,
            "results.jsonl": "e" * 64,
            "settlement.json": "f" * 64,
        },
        "labels": labels,
    }
    value["artifact_id"] = runtime._hash_json(value)
    path.write_text(json.dumps(value), encoding="utf-8")
    return value


def test_materialize_warmup_maps_binary_labels_to_conversational_dpo(tmp_path, config):
    pool, pool_manifest = _pool(tmp_path, config)
    warmup = tmp_path / "warmup"
    selection = science.make_warmup_artifacts(config, pool, warmup)
    label_path = tmp_path / "labels.json"
    _labels(
        label_path, pool_manifest["pool_sha256"], selection["edges"],
        selection["observation_ids"],
    )
    dataset_dir = tmp_path / "new-training-root" / "dataset"

    result = runtime.materialize_dpo_dataset(
        config, OURS_WARMUP, pool_dir=pool,
        selection_path=warmup / "warmup_manifest.json",
        label_path=label_path, output_dir=dataset_dir,
    )
    rows = runtime._read_rows(result["dataset_path"])
    assert len(rows) == 1024
    assert set(rows[0]) == {"prompt", "chosen", "rejected"}
    # Label zero means canonical right wins; label one means left wins.
    first_edge, second_edge = selection["edges"][:2]
    assert rows[0]["chosen"][0]["content"] == (
        f"response-{first_edge[0]}-{first_edge[2]}"
    )
    assert rows[1]["chosen"][0]["content"] == (
        f"response-{second_edge[0]}-{second_edge[1]}"
    )
    assert result["binding"]["examples"] == 1024
    assert result["contract"]["optimizer_step_end"] == 32
    loaded, binding, contract = runtime.load_trl_dataset(
        dataset_dir, dataset_factory=lambda values: values,
    )
    assert loaded == rows
    assert binding["binding_sha256"] == result["binding"]["binding_sha256"]
    assert contract == result["contract"]
    # Byte-identical replay is accepted.
    assert runtime.materialize_dpo_dataset(
        config, OURS_WARMUP, pool_dir=pool,
        selection_path=warmup / "warmup_manifest.json",
        label_path=label_path, output_dir=dataset_dir,
    )["receipt"] == result["receipt"]


def test_materialization_rejects_missing_or_reidentified_label(tmp_path, config):
    pool, pool_manifest = _pool(tmp_path, config)
    warmup = tmp_path / "warmup"
    selection = science.make_warmup_artifacts(config, pool, warmup)
    label_path = tmp_path / "labels.json"
    value = _labels(
        label_path, pool_manifest["pool_sha256"], selection["edges"],
        selection["observation_ids"],
    )
    value["labels"][0]["edge_id"] = "f" * 64
    value["artifact_id"] = runtime._hash_json({
        key: item for key, item in value.items() if key != "artifact_id"
    })
    label_path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="identity"):
        runtime.materialize_dpo_dataset(
            config, OURS_WARMUP, pool_dir=pool,
            selection_path=warmup / "warmup_manifest.json",
            label_path=label_path, output_dir=tmp_path / "dataset",
        )


def test_warmup_rejects_indistinguishable_duplicate_fixed_pool_completions(
        tmp_path, config):
    pool, _ = _pool(tmp_path, config, lambda prompt, candidate: "")
    warmup = tmp_path / "warmup"
    with pytest.raises(ValueError, match="eligible edge"):
        science.make_warmup_artifacts(config, pool, warmup)


def test_main_occurrence_labels_are_projected_in_manifest_order(tmp_path, config):
    pool, pool_manifest = _pool(tmp_path, config)
    canonical = [
        [prompt, left, right]
        for prompt in range(1024)
        for left in range(6)
        for right in range(left + 1, 6)
    ]
    selected = [canonical[0], canonical[0], *reversed(canonical[2:9216])]
    edge_indices = [0, 0, *reversed(range(2, 9216))]
    selected_indices_sha = hashlib.sha256(b"".join(
        index.to_bytes(8, "little", signed=True) for index in edge_indices
    )).hexdigest()
    joint_sha = "7" * 64
    namespace = science._hash_json({
        "protocol": "graph_dpo_main_arm_observation_namespace_v1",
        "pool_sha256": pool_manifest["pool_sha256"],
        "joint_sha256": joint_sha,
        "method": "uniform_global",
        "selected_indices_sha256": selected_indices_sha,
    })
    observation_ids = [
        canonical_observation_id(
            pool_manifest["pool_sha256"], edge, phase="main",
            namespace_sha256=namespace, occurrence_index=index,
        )
        for index, edge in enumerate(selected)
    ]
    selection = {
        "protocol": science.SELECTION_PROTOCOL,
        "method": "uniform_global",
        "pool_sha256": pool_manifest["pool_sha256"],
        "edge_indices": edge_indices,
        "edges": selected,
        "observation_namespace_sha256": namespace,
        "observation_ids": observation_ids,
        "occurrences": [
            {
                "draw_index": index,
                "occurrence_index": 8192 + 9216 + index,
                "observation_id": observation_id,
                "canonical_edge_id": canonical_edge_id(
                    pool_manifest["pool_sha256"], edge, phase="main",
                ),
                "edge_index": edge_indices[index],
                "edge": edge,
            }
            for index, (observation_id, edge) in enumerate(
                zip(observation_ids, selected)
            )
        ],
        "sampling_receipt": {
            "with_replacement": True,
            "selected_indices_sha256": selected_indices_sha,
        },
    }
    selection["manifest_sha256"] = science._hash_json(selection)
    selection_path = tmp_path / "uniform_global.json"
    science._publish_json(selection_path, selection)
    joint = {
        "joint_sha256": joint_sha,
        "pool_sha256": pool_manifest["pool_sha256"],
        "manifest_sha256_by_method": {
            "uniform_global": selection["manifest_sha256"],
        },
        "observation_namespace_sha256_by_method": {
            "uniform_global": namespace,
        },
    }
    joint["artifact_sha256"] = science._hash_json(joint)
    joint_path = tmp_path / "joint_receipt.json"
    science._publish_json(joint_path, joint)
    science._receipt(
        tmp_path / "receipt.json", stage="sample_main_manifests", inputs=[],
        outputs=[selection_path, joint_path], metadata={},
    )
    label_path = tmp_path / "main_labels.json"
    _labels(
        label_path, pool_manifest["pool_sha256"], selected,
        observation_ids, phase="main",
    )

    result = runtime.materialize_dpo_dataset(
        config, "uniform_global", pool_dir=pool,
        selection_path=selection_path, label_path=label_path,
        output_dir=tmp_path / "direct_dataset",
    )
    rows = runtime._read_rows(result["dataset_path"])
    first = selected[0]
    # Repeated draws of the same edge are independent observations and may
    # legitimately receive opposite labels.
    assert rows[0]["chosen"][0]["content"] == (
        f"response-{first[0]}-{first[2]}"
    )
    assert rows[1]["chosen"][0]["content"] == f"response-{first[0]}-{first[1]}"
    assert result["binding"]["examples"] == 9216
    assert result["binding"]["observation_ids"][:2] == observation_ids[:2]
    assert result["binding"]["canonical_edge_ids"][0] == canonical_edge_id(
        pool_manifest["pool_sha256"], first, phase="main",
    )

    # Even a fully rehashed sibling receipt cannot move occurrences across
    # arms: the opaque arm namespace is derived from the frozen method.
    tampered_root = tmp_path / "cross_arm_reassignment"
    tampered_root.mkdir()
    foreign_namespace = science._hash_json({
        "protocol": "graph_dpo_main_arm_observation_namespace_v1",
        "pool_sha256": pool_manifest["pool_sha256"],
        "joint_sha256": joint_sha,
        "method": "pilot_graph",
        "selected_indices_sha256": selected_indices_sha,
    })
    tampered = json.loads(json.dumps(selection))
    tampered["observation_namespace_sha256"] = foreign_namespace
    tampered["observation_ids"] = [
        canonical_observation_id(
            pool_manifest["pool_sha256"], edge, phase="main",
            namespace_sha256=foreign_namespace, occurrence_index=index,
        )
        for index, edge in enumerate(selected)
    ]
    for occurrence, observation_id in zip(
        tampered["occurrences"], tampered["observation_ids"]
    ):
        occurrence["observation_id"] = observation_id
    tampered["manifest_sha256"] = science._hash_json({
        key: value for key, value in tampered.items()
        if key != "manifest_sha256"
    })
    tampered_selection = tampered_root / "uniform_global.json"
    science._publish_json(tampered_selection, tampered)
    tampered_joint = {
        **joint,
        "manifest_sha256_by_method": {
            "uniform_global": tampered["manifest_sha256"],
        },
        "observation_namespace_sha256_by_method": {
            "uniform_global": foreign_namespace,
        },
    }
    tampered_joint["artifact_sha256"] = science._hash_json({
        key: value for key, value in tampered_joint.items()
        if key != "artifact_sha256"
    })
    tampered_joint_path = tampered_root / "joint_receipt.json"
    science._publish_json(tampered_joint_path, tampered_joint)
    science._receipt(
        tampered_root / "receipt.json", stage="sample_main_manifests",
        inputs=[], outputs=[tampered_selection, tampered_joint_path], metadata={},
    )
    with pytest.raises(ValueError, match="occurrence mapping"):
        runtime.materialize_dpo_dataset(
            config, "uniform_global", pool_dir=pool,
            selection_path=tampered_selection, label_path=label_path,
            output_dir=tmp_path / "tampered_dataset",
        )


class _Parameter:
    def __init__(self, trainable=True):
        self.requires_grad = trainable


class _Model:
    def __init__(self):
        self.config = SimpleNamespace(use_cache=True)
        self._parameters = [_Parameter()]
        self.eval_called = False

    def parameters(self):
        return self._parameters

    def requires_grad_(self, value):
        for parameter in self._parameters:
            parameter.requires_grad = value
        return self

    def eval(self):
        self.eval_called = True
        return self


class _Tokenizer:
    chat_template = "template"
    eos_token_id = 1
    pad_token_id = 2


def test_runtime_loads_independent_trainable_policy_and_frozen_reference(config):
    made = []

    def model_loader():
        value = _Model()
        made.append(value)
        return value

    policy, reference, tokenizer = runtime.load_policy_reference_tokenizer(
        config, OURS_WARMUP, model_loader=model_loader,
        tokenizer_loader=_Tokenizer,
    )
    assert policy is made[0] and reference is made[1] and policy is not reference
    assert any(parameter.requires_grad for parameter in policy.parameters())
    assert not any(parameter.requires_grad for parameter in reference.parameters())
    assert reference.eval_called is True
    assert policy.config.use_cache is reference.config.use_cache is False
    assert isinstance(tokenizer, _Tokenizer)


def test_production_runtime_requires_exactly_four_torchrun_ranks():
    assert runtime.validate_four_rank_runtime({
        "WORLD_SIZE": "4", "RANK": "3", "LOCAL_RANK": "3",
    })["rank"] == 3
    with pytest.raises(RuntimeError, match="world size 4"):
        runtime.validate_four_rank_runtime({
            "WORLD_SIZE": "1", "RANK": "0", "LOCAL_RANK": "0",
        })


def test_bound_trainer_rejects_authorization_before_model_load(tmp_path):
    config = load_config(CONTINUATION_CONFIG)
    plan = build_plan(config, run_root=str((tmp_path / "run").resolve()))
    calls = {"models": 0}

    def model_loader(*args, **kwargs):
        calls["models"] += 1
        raise AssertionError("authorization must precede model loading")

    with pytest.raises((PermissionError, ValueError)):
        runtime.build_bound_trainer(
            config,
            OURS_WARMUP,
            dataset_dir=tmp_path / "missing-dataset",
            output_dir=tmp_path / "output",
            execution_plan=plan,
            execution_authorization={},
            authorization_token="invalid",
            confirm_plan_sha256=plan["plan_sha256"],
            model_loader=model_loader,
        )
    assert calls["models"] == 0


def _dependency_receipts(plan, target):
    table = {row["stage"]: row for row in plan["stages"]}
    required = set()

    def visit(stage):
        for dependency in table[stage]["dependencies"]:
            if dependency not in required:
                required.add(dependency)
                visit(dependency)

    visit(target)
    receipts = {}
    for stage in plan["topological_order"]:
        if stage in required:
            output = Path(plan["run_root"]) / "dependency-test" / f"{stage}.txt"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(stage, encoding="utf-8")
            receipts[stage] = make_stage_receipt(
                plan, stage, receipts, input_sha256={},
                output_sha256={str(output): runtime.digest(output)},
            )
    return receipts


def _fake_final_adapter(output):
    adapter = output / "final_adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    receipt = {
        "protocol": "graph_dpo_peft_adapter_save_v1",
        "directory": str(adapter),
        "tree_sha256": runtime.artifact_tree_sha256(adapter),
        "files": {
            item.relative_to(adapter).as_posix(): runtime.digest(item)
            for item in sorted(adapter.rglob("*")) if item.is_file()
        },
    }
    runtime._publish_json(output / "final_adapter.receipt.json", receipt)
    return receipt


def test_v2_top_level_training_execution_is_audit_only(tmp_path, config):
    plan = build_plan(config, run_root=str((tmp_path / "legacy").resolve()))
    calls = {"materializer": 0}

    def materializer(*args, **kwargs):
        calls["materializer"] += 1

    with pytest.raises(RuntimeError, match="archived r2 source"):
        runtime.execute_training_stage(
            plan, "dpo_uniform_direct", config, {},
            authorization_token="invalid",
            confirm_plan_sha256=plan["plan_sha256"],
            completed_receipts={}, materializer=materializer,
        )
    assert calls["materializer"] == 0


@pytest.mark.parametrize(("stage", "run", "method", "final"), [
    ("dpo_ours_warmup", OURS_WARMUP, "ours_warmup", False),
    ("dpo_ours_continuation", OURS_CONTINUATION, "pilot_graph", True),
    ("dpo_willma_direct", "han_goyal_ma_v2_global",
     "han_goyal_ma_v2_global", True),
    ("dpo_uniform_direct", "uniform_global", "uniform_global", True),
])
def test_training_stage_routes_all_four_runs_and_seals_dag_receipt(
        tmp_path, config, stage, run, method, final):
    config = load_config(CONTINUATION_CONFIG)
    root = tmp_path / stage
    plan = build_plan(config, run_root=root)
    authorization = make_execution_authorization(
        plan, stages=[stage], scopes=["stage_execute"],
        authority_note="User explicitly authorized this graph DPO unit test",
        nonce=f"unit-test-{stage}-0001",
    )
    completed = _dependency_receipts(plan, stage)
    calls = {}

    def materializer(bound_config, bound_run, **kwargs):
        calls["materializer"] = (bound_config, bound_run, kwargs)
        dataset = Path(kwargs["output_dir"])
        dataset.mkdir(parents=True)
        runtime._publish_json(dataset / "receipt.json", {"fake": True})
        return {
            "binding": {"examples": 1024 if not final else 8192,
                        "binding_sha256": "1" * 64},
            "contract": {"contract_sha256": "2" * 64},
        }

    def executor(bound_config, bound_run, **kwargs):
        calls["executor"] = (bound_config, bound_run, kwargs)
        output = Path(kwargs["output_dir"])
        output.mkdir(parents=True, exist_ok=True)
        if final:
            adapter_receipt = _fake_final_adapter(output)
            checkpoint, checkpoint_sha, step = None, None, 288
        else:
            checkpoint_path = output / "checkpoint-32"
            checkpoint_path.mkdir()
            for name in (
                "adapter_config.json", "optimizer.pt", "scheduler.pt",
                "rng_state_0.pth",
            ):
                (checkpoint_path / name).write_bytes(b"state")
            (checkpoint_path / "adapter_model.safetensors").write_bytes(b"weights")
            (checkpoint_path / "trainer_state.json").write_text(
                json.dumps({"global_step": 32, "max_steps": 288}),
                encoding="utf-8",
            )
            checkpoint = str(checkpoint_path)
            checkpoint_sha = runtime.validate_warmup_checkpoint(checkpoint_path)
            adapter_receipt, step = None, 32
        value = {
            "protocol": runtime.TRAINING_RECEIPT_PROTOCOL, "run": bound_run,
            "training_contract_sha256": "3" * 64,
            "execution_plan_sha256": plan["plan_sha256"],
            "execution_authorization_sha256": authorization["authorization_sha256"],
            "dataset_receipt_sha256": runtime.digest(
                Path(kwargs["dataset_dir"]) / "receipt.json"
            ),
            "global_step": step, "metrics": {"train_loss": 0.25},
            "warmup_checkpoint": checkpoint,
            "warmup_checkpoint_sha256": checkpoint_sha,
            "adapter_receipt": adapter_receipt,
        }
        value["receipt_sha256"] = runtime._hash_json(value)
        runtime._publish_json(kwargs["receipt_path"], value)
        return {
            "run": bound_run, "rank": 0, "main_process": True,
            "receipt": value, "artifacts": {"global_step": step},
        }

    barriers = []
    result = runtime.execute_training_stage(
        plan, stage, config, authorization,
        authorization_token=authorization["authorization_sha256"],
        confirm_plan_sha256=plan["plan_sha256"],
        completed_receipts=completed, materializer=materializer,
        dpo_executor=executor, barrier=lambda: barriers.append(True),
    )
    assert result["stage_complete"] is True
    assert result["run"] == run
    assert result["dag_receipt"]["stage"] == stage
    assert barriers == [True]
    assert calls["materializer"][1] == run
    materialized_paths = calls["materializer"][2]
    assert Path(materialized_paths["output_dir"]) == root / "training" / method / "trl_dataset"
    assert Path(materialized_paths["selection_path"]) == (
        root / "selection" / ("pilot" if run == OURS_WARMUP else "main") /
        ("warmup_manifest.json" if run == OURS_WARMUP else f"{method}.json")
    )
    assert Path(materialized_paths["label_path"]) == (
        root / "labels" / ("pilot" if run == OURS_WARMUP else "main") / "labels.json"
    )
    expected_checkpoint = (
        root / "training" / "ours_warmup" / "checkpoint-32"
        if run == OURS_CONTINUATION else None
    )
    assert materialized_paths["warmup_checkpoint_path"] == expected_checkpoint
    assert calls["executor"][2]["enforce_four_ranks"] is True


def test_training_stage_recovers_completed_artifact_without_retraining(
        tmp_path, config):
    config = load_config(CONTINUATION_CONFIG)
    stage, run, method = "dpo_uniform_direct", "uniform_global", "uniform_global"
    root = tmp_path / "recover"
    plan = build_plan(config, run_root=root)
    authorization = make_execution_authorization(
        plan, stages=[stage], scopes=["stage_execute"],
        authority_note="User explicitly authorized recovery unit test",
        nonce="unit-test-recovery-0001",
    )
    completed = _dependency_receipts(plan, stage)
    output, dataset = root / "training" / method, root / "training" / method / "trl_dataset"
    dataset.mkdir(parents=True)
    runtime._publish_json(dataset / "receipt.json", {"fake": True})
    adapter_receipt = _fake_final_adapter(output)
    receipt = {
        "protocol": runtime.TRAINING_RECEIPT_PROTOCOL, "run": run,
        "training_contract_sha256": "3" * 64,
        "execution_plan_sha256": plan["plan_sha256"],
        "execution_authorization_sha256": authorization["authorization_sha256"],
        "dataset_receipt_sha256": runtime.digest(dataset / "receipt.json"),
        "global_step": 288, "metrics": {"train_loss": 0.25},
        "warmup_checkpoint": None, "warmup_checkpoint_sha256": None,
        "adapter_receipt": adapter_receipt,
    }
    receipt["receipt_sha256"] = runtime._hash_json(receipt)
    runtime._publish_json(output / "training_receipt.json", receipt)

    def materializer(*args, **kwargs):
        return {
            "binding": {"examples": 9216, "binding_sha256": "1" * 64},
            "contract": {"contract_sha256": "2" * 64},
        }

    def must_not_train(*args, **kwargs):
        pytest.fail("valid completed training must only recover the DAG receipt")

    barriers = []
    result = runtime.execute_training_stage(
        plan, stage, config, authorization,
        authorization_token=authorization["authorization_sha256"],
        confirm_plan_sha256=plan["plan_sha256"],
        completed_receipts=completed, materializer=materializer,
        dpo_executor=must_not_train, barrier=lambda: barriers.append(True),
    )
    assert result["stage_complete"] is True
    assert result["execution"]["artifacts"] == {
        "recovered_existing_training_receipt": True,
    }
    assert barriers == [True]


def test_training_stage_refuses_unsealed_partial_artifacts(tmp_path, config):
    config = load_config(CONTINUATION_CONFIG)
    stage, method = "dpo_uniform_direct", "uniform_global"
    root = tmp_path / "partial"
    plan = build_plan(config, run_root=root)
    authorization = make_execution_authorization(
        plan, stages=[stage], scopes=["stage_execute"],
        authority_note="User explicitly authorized partial artifact unit test",
        nonce="unit-test-partial-0001",
    )
    completed = _dependency_receipts(plan, stage)

    def materializer(*args, **kwargs):
        dataset = Path(kwargs["output_dir"])
        dataset.mkdir(parents=True)
        runtime._publish_json(dataset / "receipt.json", {"fake": True})
        partial = root / "training" / method / "checkpoint-1"
        partial.mkdir()
        return {"binding": {}, "contract": {}}

    with pytest.raises(RuntimeError, match="Unsealed partial DPO artifacts"):
        runtime.execute_training_stage(
            plan, stage, config, authorization,
            authorization_token=authorization["authorization_sha256"],
            confirm_plan_sha256=plan["plan_sha256"],
            completed_receipts=completed, materializer=materializer,
            dpo_executor=lambda *args, **kwargs: pytest.fail("must not retrain"),
            barrier=lambda: None,
        )

