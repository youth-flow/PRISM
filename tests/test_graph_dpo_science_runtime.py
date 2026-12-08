import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from prism.graph_dpo.api_dispatch import dispatch_label_packet, export_label_packet
from prism.graph_dpo.api_runner import API_KEY_ENV
from prism.graph_dpo.cli import main as cli_main
from prism.graph_dpo.config import load_config
from prism.graph_dpo.orchestrator import (
    build_plan,
    make_execution_authorization,
    make_stage_receipt,
)
import prism.graph_dpo.science_runtime as runtime


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiment.graph-dpo.yaml"


class FakeTokenizer:
    chat_template = "fake-template-v1"
    eos_token_id = 2
    pad_token_id = 0
    padding_side = "left"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is True and add_generation_prompt is True
        return [1, 2, 3, 4 + len(messages)]


class FakeStartPolicy:
    def prompt_tokens(self, messages, maximum):
        assert maximum == 2048
        value = int(messages[-1]["content"].rsplit("-", 1)[-1])
        return [1, value + 10]

    def generate_and_score(self, prompt_tokens, *, maximum, seed):
        assert maximum == 512
        candidate = seed % 6
        tokens = [100 + candidate, 2]
        return {
            "response_tokens": tokens,
            "response": f"response seed={seed}",
            "feature": np.asarray([
                prompt_tokens[-1] / 1000, candidate, candidate ** 2, 1.0,
            ]),
            "sequence_logp": -float(candidate + 1),
            "forced_feature_eos": False,
        }


class FakePilotPolicy:
    def sequence_logp(self, prompt_tokens, response_tokens):
        return -0.9 * float(response_tokens[0] - 99)


class FakeLabelTransport:
    def __init__(self):
        self.outcomes = iter(("A", "B"))
        self.calls = 0

    def __call__(self, url, payload, key, timeout):
        assert url == "https://api.openai.com/v1/responses"
        assert key == "test-only-key"
        preferred = next(self.outcomes)
        number = self.calls
        self.calls += 1
        return {
            "id": f"response-{number}",
            "model": "gpt-6-luna",
            "status": "completed",
            "service_tier": "default",
            "usage": {"input_tokens": 40, "output_tokens": 5},
            "output": [{
                "type": "message", "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": json.dumps({"preferred": preferred}),
                }],
            }],
        }, f"provider-request-{number}"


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
            rows = []
            if split == "train":
                rows = [
                    _pair(f"{subset}-prompt-{index}", f"{subset_index}-{index}")
                    for index in range(300)
                ]
            else:
                # The first row deliberately overlaps train and must therefore
                # be unavailable to the graph-DPO prompt pool.
                rows = [
                    _pair(f"{subset}-prompt-0", f"test-overlap-{subset_index}"),
                    _pair(f"{subset}-test-only", f"test-only-{subset_index}"),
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


def _build_pool(tmp_path, config):
    source_manifest = _raw_sources(tmp_path, config)
    prompts = tmp_path / "prompts"
    report = runtime.prepare_prompt_pool(
        config, source_manifest, prompts, tokenizer=FakeTokenizer(),
    )
    shards = tmp_path / "rollout-shards"
    for index in range(32):
        runtime.rollout_shard(
            config, prompts / "prompts.jsonl", prompts / "manifest.json", shards,
            shard_index=index, backend=FakeStartPolicy(),
        )
    pool = tmp_path / "pool"
    runtime.merge_rollout_shards(
        config, prompts / "prompts.jsonl", prompts / "manifest.json", shards, pool,
    )
    return report, prompts, shards, pool


def test_prepare_prompts_is_balanced_label_blind_and_test_disjoint(tmp_path, config):
    source_manifest = _raw_sources(tmp_path, config)
    output = tmp_path / "prompts"
    report = runtime.prepare_prompt_pool(
        config, source_manifest, output, tokenizer=FakeTokenizer(),
    )
    assert report["prompt_count"] == 1024
    assert report["subset_counts"] == {name: 256 for name in config["data"]["subsets"]}
    assert report["training_split_only"] is True
    assert report["all_test_contexts_excluded"] is True
    rows = runtime._read_rows(output / "prompts.jsonl")
    assert [row["prompt_index"] for row in rows] == list(range(1024))
    assert len({row["id"] for row in rows}) == 1024
    assert all(row["source"]["split"] == "train" for row in rows)
    assert not any(row["messages"][-1]["content"].endswith("-0") for row in rows)
    assert all("chosen" not in row and "rejected" not in row for row in rows)
    assert runtime.prepare_prompt_pool(
        config, source_manifest, output, tokenizer=FakeTokenizer(),
    ) == report
    runtime.verify_receipt(output / "receipt.json", expected_stage="prepare_prompts")


def test_rollout_merge_warmup_and_prompt_records_are_exact(tmp_path, config):
    _, _, shards, pool = _build_pool(tmp_path, config)
    report = json.loads((pool / "manifest.json").read_text(encoding="utf-8"))
    assert report["prompts"] == 1024
    assert report["candidates_per_prompt"] == 6
    assert report["candidate_edges"] == 15360
    assert report["feature_dimension"] == 4
    assert report["seed_protocol"] == (
        "global_prompt_index_times_k_plus_candidate_v1"
    )
    rows = runtime._read_rows(pool / "pool.jsonl")
    assert len(rows) == 6144
    assert [(row["prompt_index"], row["candidate_index"]) for row in rows[:7]] == [
        (0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (1, 0),
    ]
    assert [row["seed"] for row in rows[:7]] == list(range(11, 18))
    with np.load(pool / "pool.npz", allow_pickle=False) as arrays:
        assert arrays["features"].shape == (1024, 6, 4)
        assert arrays["sequence_logps"].shape == (1024, 6)
    warmup = tmp_path / "warmup"
    selection = runtime.make_warmup_artifacts(config, pool, warmup)
    assert len(selection["edges"]) == 1024
    assert [edge[0] for edge in selection["edges"]] == list(range(1024))
    records = runtime._read_rows(warmup / "prompt_records.jsonl")
    assert len(records) == 1024
    assert all(len(row["candidate_responses"]) == 6 for row in records)
    # Every shard receipt remains part of the merge's immutable dependency set.
    runtime.verify_receipt(shards / "part-00031-of-00032.receipt.json")


def test_pilot_forward_design_and_mixed_size_sampling(tmp_path, config, monkeypatch):
    _, _, _, pool = _build_pool(tmp_path, config)
    checkpoint = tmp_path / "checkpoint-32"
    checkpoint.mkdir()
    checkpoint_sha = "a" * 64
    (checkpoint / "test-state.bin").write_bytes(b"bound checkpoint state")
    shards = tmp_path / "pilot-forward-shards"
    for index in range(32):
        runtime.pilot_forward_shard(
            config, pool, checkpoint, checkpoint_sha, shards,
            shard_index=index, backend=FakePilotPolicy(),
            checkpoint_validator=lambda _: checkpoint_sha,
        )
    forward = tmp_path / "pilot-forward"
    runtime.merge_pilot_forward_shards(
        config, pool, shards, forward, checkpoint_sha256=checkpoint_sha,
    )
    with np.load(forward / "pool.npz", allow_pickle=False) as arrays:
        assert arrays["pilot_sequence_logps"].shape == (1024, 6)
    with pytest.raises(ValueError, match="checkpoint tree"):
        runtime.pilot_forward_shard(
            config, pool, checkpoint, checkpoint_sha, shards,
            shard_index=0, backend=FakePilotPolicy(),
            checkpoint_validator=lambda _: "b" * 64,
        )

    def fake_local(arguments):
        utilities, _, _, _, _, _ = arguments
        edges = np.asarray([(i, j) for i in range(6) for j in range(i + 1, 6)])
        weights = np.full(15, 1 / 15)
        return {
            "edges": edges, "conditional_edge_distribution": weights,
            "candidate_probabilities": np.full(6, 1 / 6),
            "policy_edge_weights": weights,
            "preference_curvature": np.full(15, 0.25),
            "objective": 1.0 + float(np.var(utilities)), "fw_gap": 0.0,
            "converged": True, "algebraic_connectivity": 0.1,
            "iterations": 1, "history": [],
        }

    def fake_ma(vectors, information, **kwargs):
        return {
            "weights": np.full(len(vectors), 1 / len(vectors)),
            "objective": 1.0, "initial_objective": 2.0,
            "iterations": 1, "relative_dual_gap": 0.0,
            "objective_history": [2.0, 1.0], "solver": "fake",
            "design_ridge": kwargs["design_ridge"],
        }

    monkeypatch.setattr(runtime, "_solve_prompt_job", fake_local)
    monkeypatch.setattr(runtime, "solve_global_design", fake_ma)
    design = tmp_path / "design"
    report = runtime.solve_designs(config, pool, forward, design, workers=1)
    assert report["pilot_graph"]["all_converged"] is True
    assert report["han_goyal_ma_v2_global"]["relative_dual_gap"] == 0
    main = tmp_path / "main"
    joint = runtime.sample_main_manifests(config, pool, design, main)
    assert joint["sizes_by_method"] == {
        "pilot_graph": 8192,
        "han_goyal_ma_v2_global": 9216,
        "uniform_global": 9216,
    }
    assert 9216 <= joint["main_union_size"] <= 15360
    for method, expected in joint["sizes_by_method"].items():
        manifest = json.loads((main / f"{method}.json").read_text(encoding="utf-8"))
        assert len(manifest["edge_indices"]) == expected
        assert len(set(manifest["edge_indices"])) == expected
    runtime.verify_receipt(main / "receipt.json", expected_stage="sample_main_manifests")


def test_receipt_detects_output_tampering(tmp_path, config):
    source_manifest = _raw_sources(tmp_path, config)
    output = tmp_path / "prompts"
    runtime.prepare_prompt_pool(config, source_manifest, output, tokenizer=FakeTokenizer())
    with (output / "prompts.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError, match="changed"):
        runtime.verify_receipt(output / "receipt.json")


def test_npz_publication_is_byte_deterministic_for_crash_replay(tmp_path):
    path = tmp_path / "arrays.npz"
    arrays = {
        "z": np.arange(12, dtype=np.float32).reshape(3, 4),
        "a": np.asarray([5, 2, 9], dtype=np.int64),
    }
    runtime._publish_npz(path, **arrays)
    first = path.read_bytes()
    runtime._publish_npz(path, **arrays)
    assert path.read_bytes() == first
    with np.load(path, allow_pickle=False) as loaded:
        assert np.array_equal(loaded["z"], arrays["z"])
        assert np.array_equal(loaded["a"], arrays["a"])


def _prior_stage_receipts(plan, target, receipt_root):
    receipt_root.mkdir(parents=True)
    completed = {}
    for stage in plan["topological_order"]:
        if stage == target:
            break
        output_sha = hashlib.sha256(stage.encode("utf-8")).hexdigest()
        receipt = make_stage_receipt(
            plan, stage, completed, input_sha256={},
            output_sha256={f"audit/{stage}": output_sha},
        )
        (receipt_root / f"{stage}.json").write_text(
            json.dumps(receipt), encoding="utf-8",
        )
        completed[stage] = receipt
    return completed


@pytest.mark.parametrize(
    ("stage", "phase"),
    (("pilot_label_import", "pilot"), ("main_label_import", "main")),
)
def test_cli_seals_manual_label_import_with_plan_receipt(
        tmp_path, config, stage, phase):
    run_root = (tmp_path / "run").resolve()
    plan = build_plan(config, run_root=str(run_root))
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    receipts = run_root / "receipts"
    _prior_stage_receipts(plan, stage, receipts)

    label_root = run_root / "labels" / phase
    packet_path = label_root / "packet.json"
    packet = export_label_packet(
        packet_path, pool_sha256="b" * 64, phase=phase,
        edges=[[0, 0, 1]],
        prompt_records={
            0: {
                "conversation": [{"role": "user", "content": "Please help."}],
                "candidate_responses": {0: "left answer", 1: "right answer"},
            },
        },
    )
    results = label_root / "results.jsonl"
    transport = FakeLabelTransport()
    dispatch_label_packet(
        packet_path, label_root / "budget.sqlite", results,
        execute=True, expected_packet_id=packet["packet_id"],
        environ={API_KEY_ENV: "test-only-key"}, transport=transport,
    )
    assert transport.calls == 2

    authorization = make_execution_authorization(
        plan, stages=[stage], scopes=["stage_execute"],
        authority_note="explicit unit test authority",
        nonce=f"manual-import-{phase}-unit-test",
    )
    authorization_path = tmp_path / f"{phase}.authorization.json"
    authorization_path.write_text(json.dumps(authorization), encoding="utf-8")
    command = [
        "seal-manual-import", "--plan", str(plan_path), "--stage", stage,
        "--receipts-dir", str(receipts),
        "--authorization", str(authorization_path),
        "--authorization-token", authorization["authorization_sha256"],
        "--confirm-plan-sha256", plan["plan_sha256"], "--execute",
    ]
    sealed = cli_main(command)
    assert sealed["stage_complete"] is True
    assert sealed["network_calls_started"] is False
    assert sealed["label_count"] == 1
    assert (label_root / "labels.json").is_file()
    receipt_path = receipts / f"{stage}.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["stage"] == stage
    assert str(packet_path) in receipt["input_sha256"]
    assert str(results) in receipt["input_sha256"]
    assert str(label_root / "labels.json") in receipt["output_sha256"]

    # Exact replays are accepted; the immutable label artifact and receipt are
    # revalidated rather than overwritten.
    assert cli_main(command)["dag_receipt"] == receipt

