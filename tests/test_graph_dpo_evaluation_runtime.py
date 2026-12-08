import gzip
import hashlib
import json
from pathlib import Path

import pytest

from prism.graph_dpo.config import load_config
import prism.graph_dpo.evaluation_runtime as evaluation
import prism.graph_dpo.science_runtime as science


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiment.graph-dpo.yaml"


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
        assert max_prompt_tokens == 2048
        assert max_response_tokens == 512
        assert temperature in (0, 1.0)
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
    for name in ("input.jsonl", "source.manifest.json", "nltk.manifest.json"):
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
            "max_new_tokens": 512, "max_prompt_tokens": 2048,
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


def test_contract_and_heldout_prompt_selection_are_frozen(prepared, config):
    _, heldout = prepared
    contract = evaluation.evaluation_contract(config)
    assert contract["hh"]["prompts"] == 500
    assert contract["generation"]["max_response_tokens"] == 512
    assert contract["judge"]["paid_dispatch_authorized"] is False
    assert contract["judge"]["evaluation_budget_usd"] is None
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
        prepared, config):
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

    packet = science._read_json(packet_path)
    results = output / "judge" / "fake-results.jsonl"
    with results.open("w", encoding="utf-8") as stream:
        for task in packet["tasks"]:
            # Prefer the canonical left method in both presentation orders.
            raw = "A" if task["order"] == "AB" else "B"
            label = 1 if raw == "A" else 0
            call = task["calls"][0]
            record = {
                "packet_id": packet["packet_id"],
                "task_id": task["id"], "attempt": 0,
                "result": {
                    "label": label, "raw": raw,
                    "flip": call["flip"], "seed": call["seed"],
                    "judge_protocol": packet["judge_protocol"],
                },
            }
            stream.write(json.dumps(record) + "\n")
    imported = evaluation.import_judge_results(packet_path, results, output)
    assert imported["valid_judgments"] == 500 * 5 * 2
    assert all(row["win_rate"] == 1 for row in imported["comparisons"])
    summary = evaluation.aggregate_evaluation(
        config, output, require_judge=True,
    )
    assert summary["judge_status"] == "complete"
    assert summary["training_label_budget_reused"] is False
    assert [row["method"] for row in summary["rows"]] == list(evaluation.METHODS)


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
