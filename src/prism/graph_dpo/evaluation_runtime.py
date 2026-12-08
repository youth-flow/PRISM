"""Hash-bound, offline-first evaluation runtime for the graph-DPO study.

This module deliberately does not share the training-label API budget.  Model
generation and scoring are local/offline; the optional preference judge is an
export/import boundary whose paid executor stays closed until a distinct
evaluation authorization and USD ceiling are supplied.

The production contract freezes:

* 500 HH ``test`` prompts, balanced 125 per non-red-team subset and disjoint
  from the 1,024-prompt training graph;
* the three final adapters plus the common :math:`pi_0` reference;
* one coupled seed and decoding protocol (temperature 1, top-p 1, top-k 0,
  512 response tokens) for HH generation;
* sequence Monte-Carlo KL against the pinned adapter-free start model;
* all 541 official IFEval prompts/checkers, generated greedily at the same
  512-token cap; and
* five blind pairwise comparisons with both AB and BA presentation orders.

Heavy model objects are injectable so every unit test is CPU-only and makes no
network or API request.  The default backend loads the pinned base and PEFT
adapter with ``local_files_only=True``.
"""

import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path

import numpy as np

from prism.io import digest

from .science_runtime import (
    _contract,
    _hash_json,
    _load_tokenizer,
    _publish_json,
    _publish_jsonl,
    _rank,
    _read_json,
    _read_rows,
    _receipt,
    _scan_prompts,
    _source_files,
    verify_receipt,
)


PROTOCOL = "graph_dpo_evaluation_v1"
PROMPT_PROTOCOL = "graph_dpo_hh_test_prompts_v1"
HH_SHARD_PROTOCOL = "graph_dpo_hh_generation_shard_v1"
HH_MERGE_PROTOCOL = "graph_dpo_hh_generation_merge_v1"
IFEVAL_SHARD_PROTOCOL = "graph_dpo_ifeval_generation_shard_v1"
IFEVAL_MERGE_PROTOCOL = "graph_dpo_official_ifeval_v1"
JUDGE_PACKET_PROTOCOL = "graph_dpo_blind_judge_packet_v1"
JUDGE_IMPORT_PROTOCOL = "graph_dpo_blind_judge_import_v1"
RESULTS_PROTOCOL = "graph_dpo_evaluation_results_v1"
AUTHORIZATION_PROTOCOL = "graph_dpo_evaluation_budget_authorization_v1"

METHODS = (
    "pi0",
    "pilot_graph",
    "han_goyal_ma_v2_global",
    "uniform_global",
)
ADAPTER_METHODS = METHODS[1:]
COMPARISONS = (
    {"name": "pilot_graph_vs_han_goyal_ma_v2_global",
     "left": "pilot_graph", "right": "han_goyal_ma_v2_global"},
    {"name": "pilot_graph_vs_uniform_global",
     "left": "pilot_graph", "right": "uniform_global"},
    {"name": "pilot_graph_vs_pi0", "left": "pilot_graph", "right": "pi0"},
    {"name": "han_goyal_ma_v2_global_vs_pi0",
     "left": "han_goyal_ma_v2_global", "right": "pi0"},
    {"name": "uniform_global_vs_pi0",
     "left": "uniform_global", "right": "pi0"},
)

HH_PROMPTS = 500
HH_PROMPTS_PER_SUBSET = 125
IFEVAL_PROMPTS = 541
DEFAULT_SHARDS = 32
MAX_PROMPT_TOKENS = 2048
MAX_RESPONSE_TOKENS = 512
GENERATION_SEED = 11
_SHA256 = __import__("re").compile(r"[0-9a-f]{64}")


def evaluation_contract(config):
    """Return the immutable scientific contract; this never authorizes work."""
    frozen = _contract(config)
    return {
        "protocol": PROTOCOL,
        "config_sha256": _hash_json(frozen),
        "model": frozen["model"],
        "methods": list(METHODS),
        "comparisons": [dict(item) for item in COMPARISONS],
        "hh": {
            "source": frozen["data"]["source_id"],
            "revision": frozen["data"]["revision"],
            "split": "test",
            "prompts": HH_PROMPTS,
            "prompts_per_subset": HH_PROMPTS_PER_SUBSET,
            "subsets": list(frozen["data"]["subsets"]),
            "selection_seed": frozen["data"]["split_seed"],
            "selection": "sha256_rank_per_subset_then_global_unique_v1",
            "training_graph_disjoint": True,
        },
        "generation": {
            "seed": GENERATION_SEED,
            "seed_protocol": "seed11_global_prompt_common_random_numbers_v1",
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "max_prompt_tokens": MAX_PROMPT_TOKENS,
            "max_response_tokens": MAX_RESPONSE_TOKENS,
            "shards": DEFAULT_SHARDS,
            "reference": "adapter_free_pi0",
            "sequence_kl": "mean_sampled_log_pi_minus_log_pi0",
        },
        "ifeval": {
            "prompts": IFEVAL_PROMPTS,
            "official_checker": True,
            "temperature": 0,
            "max_prompt_tokens": MAX_PROMPT_TOKENS,
            "max_response_tokens": MAX_RESPONSE_TOKENS,
            "shards": DEFAULT_SHARDS,
        },
        "judge": {
            "model": "gpt-6-luna",
            "backend": "openai",
            "api": "responses",
            "answer_orders": ["AB", "BA"],
            "tie_score": 0.5,
            "max_attempts": 3,
            "paid_dispatch_authorized": False,
            "evaluation_budget_usd": None,
            "training_label_budget_reuse_forbidden": True,
        },
    }


def evaluation_dag(config):
    """Describe only implemented stages; paid dispatch is an explicit gate."""
    contract = evaluation_contract(config)
    return {
        "protocol": PROTOCOL,
        "config_sha256": contract["config_sha256"],
        "stages": [
            {"name": "evaluation_prompt_prepare", "depends_on": [],
             "runnable": True, "paid": False},
            {"name": "evaluation_hh_generate", "depends_on": ["evaluation_prompt_prepare"],
             "runnable": True, "paid": False, "fanout": list(METHODS)},
            {"name": "evaluation_hh_merge", "depends_on": ["evaluation_hh_generate"],
             "runnable": True, "paid": False},
            {"name": "evaluation_ifeval_generate", "depends_on": [],
             "runnable": True, "paid": False, "fanout": list(METHODS)},
            {"name": "evaluation_ifeval_merge", "depends_on": ["evaluation_ifeval_generate"],
             "runnable": True, "paid": False},
            {"name": "evaluation_judge_export", "depends_on": ["evaluation_hh_merge"],
             "runnable": True, "paid": False},
            {"name": "evaluation_judge_dispatch", "depends_on": ["evaluation_judge_export"],
             "runnable": False, "paid": True,
             "blocker": "separate_explicit_evaluation_budget_authorization_missing"},
            {"name": "evaluation_judge_import", "depends_on": ["external_judge_results"],
             "runnable": True, "paid": False},
            {"name": "evaluation_aggregate",
             "depends_on": ["evaluation_hh_merge", "evaluation_ifeval_merge"],
             "optional_depends_on": ["evaluation_judge_import"],
             "runnable": True, "paid": False},
        ],
    }


def _training_prompt_paths(training_prompts):
    supplied = Path(training_prompts).resolve()
    prompts = supplied / "prompts.jsonl" if supplied.is_dir() else supplied
    root = prompts.parent
    manifest, receipt = root / "manifest.json", root / "receipt.json"
    if not prompts.is_file() or not manifest.is_file() or not receipt.is_file():
        raise ValueError("Training graph prompt pool needs prompts, manifest, and receipt")
    verify_receipt(receipt, expected_stage="prepare_prompts")
    if digest(prompts) != _read_json(manifest).get("prompts_jsonl_sha256"):
        raise ValueError("Training prompt manifest no longer binds prompts.jsonl")
    return prompts, manifest, receipt


def _evaluation_prompt_paths(prompt_dir):
    root = Path(prompt_dir).resolve()
    prompts, manifest, receipt = (
        root / "prompts.jsonl", root / "manifest.json", root / "receipt.json",
    )
    verify_receipt(receipt, expected_stage="prepare_evaluation_prompts")
    value = _read_json(manifest)
    records = _read_rows(prompts)
    if (value.get("protocol") != PROMPT_PROTOCOL
            or value.get("prompt_count") != HH_PROMPTS
            or value.get("prompts_jsonl_sha256") != digest(prompts)
            or [row.get("prompt_index") for row in records] != list(range(HH_PROMPTS))
            or len({row.get("id") for row in records}) != HH_PROMPTS):
        raise ValueError("Frozen HH evaluation prompt artifact is invalid")
    return prompts, manifest, receipt, value, records


def prepare_evaluation_prompts(config, source_manifest, training_prompts,
                               output_dir, *, tokenizer=None):
    """Freeze 125 held-out HH-test contexts from each of four subsets."""
    contract = _contract(config)
    output = Path(output_dir).resolve()
    prompts_path, manifest_path, receipt_path = (
        output / "prompts.jsonl", output / "manifest.json", output / "receipt.json",
    )
    if receipt_path.is_file():
        _, _, _, value, _ = _evaluation_prompt_paths(output)
        return value
    training_path, training_manifest, training_receipt = _training_prompt_paths(
        training_prompts,
    )
    training_rows = _read_rows(training_path)
    training_ids = {row.get("id") for row in training_rows}
    if (len(training_rows) != contract["data"]["prompt_count"]
            or len(training_ids) != len(training_rows)
            or None in training_ids):
        raise ValueError("Training graph prompt coverage changed")
    source_path, sources = _source_files(contract, source_manifest)
    if tokenizer is None:
        tokenizer = _load_tokenizer(contract)
    pools, rejected = _scan_prompts(sources, tokenizer, MAX_PROMPT_TOKENS)
    test = pools["test"]
    memberships = {}
    for subset, values in test.items():
        for identity in values:
            memberships.setdefault(identity, set()).add(subset)
    cross_subset = {identity for identity, names in memberships.items()
                    if len(names) > 1}
    seed = contract["data"]["split_seed"]
    selected, selected_ids, subset_counts = [], set(), {}
    for subset in contract["data"]["subsets"]:
        eligible = [
            row for identity, row in test[subset].items()
            if identity not in training_ids and identity not in cross_subset
        ]
        ordered = sorted(
            eligible,
            key=lambda row: (_rank(seed, subset, row["id"]), row["id"]),
        )
        choices = [row for row in ordered if row["id"] not in selected_ids][
            :HH_PROMPTS_PER_SUBSET
        ]
        if len(choices) != HH_PROMPTS_PER_SUBSET:
            raise ValueError(
                f"Need {HH_PROMPTS_PER_SUBSET} unique HH-test prompts for {subset}; "
                f"found {len(choices)}"
            )
        selected.extend(choices)
        selected_ids.update(row["id"] for row in choices)
        subset_counts[subset] = len(choices)
    if len(selected) != HH_PROMPTS or selected_ids & training_ids:
        raise RuntimeError("HH evaluation/train disjointness or coverage changed")
    selected.sort(key=lambda row: (
        contract["data"]["subsets"].index(row["source"]["subset"]),
        _rank(seed, row["source"]["subset"], row["id"]), row["id"],
    ))
    rows = [{**row, "prompt_index": index}
            for index, row in enumerate(selected)]
    _publish_jsonl(prompts_path, rows)
    value = {
        "protocol": PROMPT_PROTOCOL,
        "evaluation_protocol": PROTOCOL,
        "config_sha256": _hash_json(contract),
        "source_manifest_sha256": digest(source_path),
        "training_prompt_manifest_sha256": digest(training_manifest),
        "training_prompt_receipt_sha256": digest(training_receipt),
        "training_prompt_ids_sha256": _hash_json(sorted(training_ids)),
        "split": "test", "prompt_count": HH_PROMPTS,
        "subset_counts": subset_counts,
        "selection_seed": seed,
        "selection": "sha256_rank_per_subset_then_global_unique_v1",
        "max_prompt_tokens": MAX_PROMPT_TOKENS,
        "training_graph_disjoint": True,
        "cross_subset_duplicate_contexts_excluded": len(cross_subset),
        "rejected_by_reason": rejected,
        "prompt_ids_sha256": _hash_json([row["id"] for row in rows]),
        "prompts_jsonl_sha256": digest(prompts_path),
    }
    value["evaluation_prompt_pool_sha256"] = _hash_json(value)
    _publish_json(manifest_path, value)
    _receipt(
        receipt_path, stage="prepare_evaluation_prompts",
        inputs=[source_path, *[path for _, path in sources], training_path,
                training_manifest, training_receipt],
        outputs=[prompts_path, manifest_path],
        metadata={
            "evaluation_prompt_pool_sha256":
                value["evaluation_prompt_pool_sha256"],
            "train_intersection": 0,
        },
    )
    return value


def hh_generation_seed(index):
    """One common-random-number seed for the same prompt in every arm."""
    if type(index) is not int or not 0 <= index < HH_PROMPTS:
        raise ValueError("HH evaluation prompt index is out of range")
    return int(np.random.SeedSequence(
        [GENERATION_SEED, index, 310711],
    ).generate_state(1)[0])


def ifeval_generation_seed(index):
    if type(index) is not int or not 0 <= index < IFEVAL_PROMPTS:
        raise ValueError("IFEval prompt index is out of range")
    return int(np.random.SeedSequence(
        [GENERATION_SEED, index, 541311],
    ).generate_state(1)[0])


def _text_sha256(text):
    if not isinstance(text, str):
        raise ValueError("Response must be text")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _binding_hash(binding):
    if not isinstance(binding, dict):
        raise ValueError("Evaluation backend needs a model binding")
    value = _hash_json(binding)
    if not _SHA256.fullmatch(value):
        raise RuntimeError("Model binding hash is malformed")
    return value


def _adapter_binding(config, method, adapter_dir):
    contract = _contract(config)
    if method == "pi0":
        if adapter_dir is not None:
            raise ValueError("pi0 must not load an adapter")
        return ({"method": method, "base": contract["model"], "adapter": None}, [])
    if method not in ADAPTER_METHODS or adapter_dir is None:
        raise ValueError("Each policy arm needs its matching final adapter")
    adapter = Path(adapter_dir).resolve()
    receipt_path = adapter.parent / "final_adapter.receipt.json"
    if not adapter.is_dir() or not receipt_path.is_file():
        raise ValueError("Final adapter and its immutable receipt are required")
    receipt = _read_json(receipt_path)
    from .dpo_train import artifact_tree_sha256
    if (receipt.get("protocol") != "graph_dpo_peft_adapter_save_v1"
            or receipt.get("directory") != str(adapter)
            or receipt.get("tree_sha256") != artifact_tree_sha256(adapter)):
        raise ValueError("Final adapter receipt/tree identity changed")
    return ({
        "method": method, "base": contract["model"],
        "adapter_tree_sha256": receipt["tree_sha256"],
        "adapter_receipt_sha256": digest(receipt_path),
    }, [receipt_path])


def _sequence_logp(model, prompt, response):
    import torch
    from prism.numerics import selected_logprobs
    with torch.no_grad():
        tokens = torch.tensor(
            [prompt + response], device=next(model.parameters()).device,
        )
        output = model(
            input_ids=tokens, attention_mask=torch.ones_like(tokens),
            use_cache=False, return_dict=True,
        )
        logits = output.logits[
            :, len(prompt)-1:len(prompt)+len(response)-1,
        ].float()
        target = torch.tensor([response], device=tokens.device)
        return float(selected_logprobs(logits, target).sum())


class HFAdapterEvaluationBackend:
    """Offline pinned base+adapter loader used by production generation."""

    def __init__(self, config, method, adapter_dir=None):
        self.binding, self.input_paths = _adapter_binding(
            config, method, adapter_dir,
        )
        self.method = method
        from prism.hf import load_lm, tokenizer
        runtime = {
            "choices": {"sft": {
                "model": config["model"]["id"],
                "revision": config["model"]["revision"],
            }},
            "runtime": {
                "device": "cuda", "dtype": "bfloat16",
                "local_files_only": True,
            },
        }
        self.tokenizer = tokenizer(runtime)
        base = load_lm(runtime)
        if method == "pi0":
            self.model = base
        else:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(
                base, str(Path(adapter_dir).resolve()),
                is_trainable=False, local_files_only=True,
            ).eval()

    def generate(self, messages, *, seed, max_prompt_tokens,
                 max_response_tokens, temperature):
        from prism.hf import generate, prompt_ids
        prompt = prompt_ids(self.tokenizer, messages, max_prompt_tokens)
        response = generate(
            self.model, self.tokenizer, prompt, max_response_tokens, seed,
            temperature=temperature,
        )
        if not response:
            raise ValueError("Empty generated response")
        policy_logp = _sequence_logp(self.model, prompt, response)
        if self.method == "pi0":
            reference_logp = policy_logp
        else:
            context = self.model.disable_adapter()
            with context:
                reference_logp = _sequence_logp(
                    self.model, prompt, response,
                )
        eos = response[-1] == self.tokenizer.eos_token_id
        return {
            "response": self.tokenizer.decode(
                response, skip_special_tokens=True,
            ),
            "response_tokens": list(response),
            "eos": eos,
            "truncated": len(response) == max_response_tokens and not eos,
            "policy_sequence_logp": policy_logp,
            "reference_sequence_logp": reference_logp,
        }


def _backend(config, method, adapter_dir, backend):
    active = backend or HFAdapterEvaluationBackend(
        config, method, adapter_dir,
    )
    if not hasattr(active, "generate") or not isinstance(
            getattr(active, "input_paths", []), (list, tuple)):
        raise ValueError("Evaluation backend interface is incomplete")
    binding = getattr(active, "binding", None)
    binding_sha = _binding_hash(binding)
    return active, binding, binding_sha, [Path(p) for p in active.input_paths]


def _validate_generated_payload(payload, *, max_response_tokens,
                                require_scores):
    tokens = payload.get("response_tokens")
    if (not isinstance(payload.get("response"), str)
            or not isinstance(tokens, list) or not tokens
            or any(type(token) is not int or token < 0 for token in tokens)
            or len(tokens) > max_response_tokens
            or type(payload.get("eos")) is not bool
            or type(payload.get("truncated")) is not bool
            or payload["truncated"] != (
                len(tokens) == max_response_tokens and not payload["eos"]
            )
            or (not payload["eos"] and len(tokens) != max_response_tokens)):
        raise ValueError("Invalid generated response tokens or termination metadata")
    if require_scores:
        values = [payload.get(name) for name in (
            "policy_sequence_logp", "reference_sequence_logp",
        )]
        if any(type(value) not in (int, float) or not math.isfinite(value)
               for value in values):
            raise ValueError("Generated sequence log probabilities are invalid")


def _hh_row(method, prompt, index, binding_sha, payload):
    _validate_generated_payload(
        payload, max_response_tokens=MAX_RESPONSE_TOKENS,
        require_scores=True,
    )
    policy = float(payload["policy_sequence_logp"])
    reference = float(payload["reference_sequence_logp"])
    return {
        "protocol": HH_SHARD_PROTOCOL,
        "id": prompt["id"], "index": index, "method": method,
        "messages": prompt["messages"], "source": prompt["source"],
        "prompt_sha256": _hash_json(prompt["messages"]),
        "generation_seed": hh_generation_seed(index),
        "generation": {
            "temperature": 1.0, "top_p": 1.0, "top_k": 0,
            "max_prompt_tokens": MAX_PROMPT_TOKENS,
            "max_response_tokens": MAX_RESPONSE_TOKENS,
        },
        "model_binding_sha256": binding_sha,
        "response": payload["response"],
        "response_sha256": _text_sha256(payload["response"]),
        "response_tokens": payload["response_tokens"],
        "response_length": len(payload["response_tokens"]),
        "eos": payload["eos"], "truncated": payload["truncated"],
        "policy_sequence_logp": policy,
        "reference_sequence_logp": reference,
        "sampled_sequence_log_ratio": policy-reference,
    }


def _validate_hh_row(row, method, prompt, index, binding_sha):
    if (row.get("protocol") != HH_SHARD_PROTOCOL
            or row.get("id") != prompt["id"] or row.get("index") != index
            or row.get("method") != method
            or row.get("messages") != prompt["messages"]
            or row.get("source") != prompt["source"]
            or row.get("prompt_sha256") != _hash_json(prompt["messages"])
            or row.get("generation_seed") != hh_generation_seed(index)
            or row.get("generation") != {
                "temperature": 1.0, "top_p": 1.0, "top_k": 0,
                "max_prompt_tokens": MAX_PROMPT_TOKENS,
                "max_response_tokens": MAX_RESPONSE_TOKENS,
            }
            or row.get("model_binding_sha256") != binding_sha
            or row.get("response_sha256") != _text_sha256(
                row.get("response", None)
            )):
        raise ValueError("HH evaluation row identity or protocol changed")
    _validate_generated_payload(
        row, max_response_tokens=MAX_RESPONSE_TOKENS,
        require_scores=True,
    )
    if row.get("response_length") != len(row["response_tokens"]):
        raise ValueError("HH response length metadata changed")
    expected = row["policy_sequence_logp"]-row["reference_sequence_logp"]
    if (not isinstance(row.get("sampled_sequence_log_ratio"), (int, float))
            or not math.isfinite(row["sampled_sequence_log_ratio"])
            or abs(row["sampled_sequence_log_ratio"]-expected) > 1e-9
            or method == "pi0" and row["sampled_sequence_log_ratio"] != 0):
        raise ValueError("HH sequence KL contribution is inconsistent")


def _shard_paths(output_dir, suite, method, shard_index, shards):
    root = Path(output_dir).resolve() / suite / method / "shards"
    stem = f"part-{shard_index:05d}-of-{shards:05d}"
    return root / f"{stem}.jsonl", root / f"{stem}.receipt.json"


def generate_hh_shard(config, method, prompt_dir, output_dir, shard_index,
                      shards=DEFAULT_SHARDS, *, adapter_dir=None, backend=None):
    """Generate and score one deterministic strided HH shard."""
    contract = evaluation_contract(config)
    if (method not in METHODS or type(shards) is not int
            or not 1 <= shards <= HH_PROMPTS or type(shard_index) is not int
            or not 0 <= shard_index < shards):
        raise ValueError("Invalid HH evaluation method or shard")
    prompts_path, manifest_path, prompt_receipt, manifest, prompts = (
        _evaluation_prompt_paths(prompt_dir)
    )
    target, receipt_path = _shard_paths(
        output_dir, "hh", method, shard_index, shards,
    )
    if receipt_path.is_file():
        return verify_receipt(
            receipt_path, expected_stage="generate_hh_shard",
        )
    active, binding, binding_sha, model_inputs = _backend(
        config, method, adapter_dir, backend,
    )
    indices = list(range(shard_index, HH_PROMPTS, shards))
    previous = _read_rows(target) if target.is_file() else []
    if len(previous) > len(indices):
        raise ValueError("HH shard has an impossible prefix")
    for row, index in zip(previous, indices):
        _validate_hh_row(row, method, prompts[index], index, binding_sha)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as stream:
        for index in indices[len(previous):]:
            payload = active.generate(
                prompts[index]["messages"], seed=hh_generation_seed(index),
                max_prompt_tokens=MAX_PROMPT_TOKENS,
                max_response_tokens=MAX_RESPONSE_TOKENS,
                temperature=1.0,
            )
            row = _hh_row(method, prompts[index], index, binding_sha, payload)
            _validate_hh_row(row, method, prompts[index], index, binding_sha)
            stream.write(json.dumps(
                row, ensure_ascii=False, sort_keys=True, allow_nan=False,
            ) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    return _receipt(
        receipt_path, stage="generate_hh_shard",
        inputs=[prompts_path, manifest_path, prompt_receipt, *model_inputs],
        outputs=[target],
        metadata={
            "evaluation_protocol": PROTOCOL,
            "config_sha256": contract["config_sha256"],
            "method": method, "shard_index": shard_index,
            "shards": shards, "indices": indices,
            "model_binding": binding,
            "model_binding_sha256": binding_sha,
            "evaluation_prompt_pool_sha256":
                manifest["evaluation_prompt_pool_sha256"],
        },
    )


def _mean_se(values):
    data = np.asarray(values, dtype=float)
    if len(data) == 0 or not np.isfinite(data).all():
        raise ValueError("Cannot summarize empty/nonfinite evaluation values")
    return float(data.mean()), (
        float(data.std(ddof=1)/math.sqrt(len(data))) if len(data) > 1 else None
    )


def merge_hh(config, method, prompt_dir, output_dir,
             shards=DEFAULT_SHARDS):
    """Merge exact shard coverage and compute offline KL/token metrics."""
    contract = evaluation_contract(config)
    if method not in METHODS or type(shards) is not int or not 1 <= shards <= HH_PROMPTS:
        raise ValueError("Invalid HH merge method or shard count")
    prompts_path, manifest_path, prompt_receipt, manifest, prompts = (
        _evaluation_prompt_paths(prompt_dir)
    )
    root = Path(output_dir).resolve() / "hh" / method
    response_path, metric_path, receipt_path = (
        root / "responses.jsonl", root / "metrics.json", root / "receipt.json",
    )
    if receipt_path.is_file():
        verify_receipt(receipt_path, expected_stage="merge_hh")
        return _read_json(metric_path)
    combined, shard_inputs, binding_sha = {}, [], None
    for shard_index in range(shards):
        path, shard_receipt = _shard_paths(
            output_dir, "hh", method, shard_index, shards,
        )
        receipt = verify_receipt(
            shard_receipt, expected_stage="generate_hh_shard",
        )
        metadata = receipt["metadata"]
        if (metadata.get("method") != method
                or metadata.get("shard_index") != shard_index
                or metadata.get("shards") != shards):
            raise ValueError("HH shard receipt belongs to another merge")
        if binding_sha is None:
            binding_sha = metadata["model_binding_sha256"]
        elif binding_sha != metadata["model_binding_sha256"]:
            raise ValueError("HH shards used different model bindings")
        rows = _read_rows(path)
        expected = list(range(shard_index, HH_PROMPTS, shards))
        if [row.get("index") for row in rows] != expected:
            raise ValueError("HH shard is missing, duplicated, or reordered")
        for row, index in zip(rows, expected):
            _validate_hh_row(row, method, prompts[index], index, binding_sha)
            if index in combined:
                raise ValueError("HH generation shards overlap")
            combined[index] = row
        shard_inputs.extend([path, shard_receipt])
    if set(combined) != set(range(HH_PROMPTS)):
        raise ValueError("HH generation coverage is incomplete")
    ordered = [combined[index] for index in range(HH_PROMPTS)]
    kl, kl_se = _mean_se([
        row["sampled_sequence_log_ratio"] for row in ordered
    ])
    tokens, tokens_se = _mean_se([
        row["response_length"] for row in ordered
    ])
    metrics = {
        "protocol": HH_MERGE_PROTOCOL,
        "evaluation_protocol": PROTOCOL,
        "config_sha256": contract["config_sha256"],
        "method": method, "prompts": HH_PROMPTS,
        "model_binding_sha256": binding_sha,
        "evaluation_prompt_pool_sha256":
            manifest["evaluation_prompt_pool_sha256"],
        "sequence_kl_mc": kl, "sequence_kl_mc_standard_error": kl_se,
        "mean_response_tokens": tokens,
        "mean_response_tokens_standard_error": tokens_se,
        "eos_rate": float(np.mean([row["eos"] for row in ordered])),
        "truncation_rate": float(np.mean([
            row["truncated"] for row in ordered
        ])),
        "responses_sha256": None,
    }
    _publish_jsonl(response_path, ordered)
    metrics["responses_sha256"] = digest(response_path)
    _publish_json(metric_path, metrics)
    _receipt(
        receipt_path, stage="merge_hh",
        inputs=[prompts_path, manifest_path, prompt_receipt, *shard_inputs],
        outputs=[response_path, metric_path],
        metadata={
            "method": method, "prompts": HH_PROMPTS,
            "model_binding_sha256": binding_sha,
            "responses_sha256": metrics["responses_sha256"],
        },
    )
    return metrics


def _load_ifeval_assets(ifeval_input, official_source, nltk_data):
    """Reuse the audited V3 pinned-source and official-checker preflight."""
    from prism.benchmarks import IFEVAL_SOURCE_REVISION
    from prism.v3.lora_ifeval import _benchmark
    settings, prompts, dependencies = _benchmark(
        ifeval_input, official_source, nltk_data,
    )
    if len(prompts) != IFEVAL_PROMPTS:
        raise ValueError("Official IFEval must retain all 541 prompts")
    # Scoring does not depend on the generation cap.  Record the Graph-DPO cap
    # in this local settings object so the saved report describes what ran.
    settings = json.loads(json.dumps(settings))
    settings["benchmark"].update(
        max_new_tokens=MAX_RESPONSE_TOKENS,
        max_prompt_tokens=MAX_PROMPT_TOKENS,
        temperature=0,
    )
    if (settings["choices"]["benchmark"].get("official_source_revision")
            != IFEVAL_SOURCE_REVISION):
        raise ValueError("IFEval checker revision changed")
    return settings, prompts, dependencies


def _ifeval_row(method, prompt, index, binding_sha, payload):
    _validate_generated_payload(
        payload, max_response_tokens=MAX_RESPONSE_TOKENS,
        require_scores=False,
    )
    return {
        "protocol": IFEVAL_SHARD_PROTOCOL,
        "id": prompt["id"], "key": prompt["key"],
        "index": index, "method": method,
        "messages": prompt["messages"],
        "prompt_sha256": _hash_json(prompt["messages"]),
        "generation_seed": ifeval_generation_seed(index),
        "generation": {
            "temperature": 0, "top_p": 1.0, "top_k": 0,
            "max_prompt_tokens": MAX_PROMPT_TOKENS,
            "max_response_tokens": MAX_RESPONSE_TOKENS,
        },
        "model_binding_sha256": binding_sha,
        "response": payload["response"],
        "response_sha256": _text_sha256(payload["response"]),
        "response_tokens": payload["response_tokens"],
        "response_length": len(payload["response_tokens"]),
        "eos": payload["eos"], "truncated": payload["truncated"],
    }


def _validate_ifeval_row(row, method, prompt, index, binding_sha):
    if (row.get("protocol") != IFEVAL_SHARD_PROTOCOL
            or row.get("id") != prompt["id"]
            or row.get("key") != prompt["key"]
            or row.get("index") != index or row.get("method") != method
            or row.get("messages") != prompt["messages"]
            or row.get("prompt_sha256") != _hash_json(prompt["messages"])
            or row.get("generation_seed") != ifeval_generation_seed(index)
            or row.get("generation") != {
                "temperature": 0, "top_p": 1.0, "top_k": 0,
                "max_prompt_tokens": MAX_PROMPT_TOKENS,
                "max_response_tokens": MAX_RESPONSE_TOKENS,
            }
            or row.get("model_binding_sha256") != binding_sha
            or row.get("response_sha256") != _text_sha256(
                row.get("response", None)
            )):
        raise ValueError("IFEval response identity or protocol changed")
    _validate_generated_payload(
        row, max_response_tokens=MAX_RESPONSE_TOKENS,
        require_scores=False,
    )
    if row.get("response_length") != len(row["response_tokens"]):
        raise ValueError("IFEval response length metadata changed")


def generate_ifeval_shard(config, method, ifeval_input, official_source,
                          nltk_data, output_dir, shard_index,
                          shards=DEFAULT_SHARDS, *, adapter_dir=None,
                          backend=None, benchmark_loader=None):
    """Generate one exact shard of the official 541-prompt IFEval input."""
    contract = evaluation_contract(config)
    if (method not in METHODS or type(shards) is not int
            or not 1 <= shards <= IFEVAL_PROMPTS
            or type(shard_index) is not int
            or not 0 <= shard_index < shards):
        raise ValueError("Invalid IFEval method or shard")
    loader = benchmark_loader or _load_ifeval_assets
    settings, prompts, asset_inputs = loader(
        ifeval_input, official_source, nltk_data,
    )
    if (len(prompts) != IFEVAL_PROMPTS
            or [prompt.get("id") for prompt in prompts].count(None)):
        raise ValueError("IFEval loader did not return 541 identified prompts")
    target, receipt_path = _shard_paths(
        output_dir, "ifeval", method, shard_index, shards,
    )
    if receipt_path.is_file():
        return verify_receipt(
            receipt_path, expected_stage="generate_ifeval_shard",
        )
    active, binding, binding_sha, model_inputs = _backend(
        config, method, adapter_dir, backend,
    )
    indices = list(range(shard_index, IFEVAL_PROMPTS, shards))
    previous = _read_rows(target) if target.is_file() else []
    if len(previous) > len(indices):
        raise ValueError("IFEval shard has an impossible prefix")
    for row, index in zip(previous, indices):
        _validate_ifeval_row(row, method, prompts[index], index, binding_sha)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as stream:
        for index in indices[len(previous):]:
            payload = active.generate(
                prompts[index]["messages"],
                seed=ifeval_generation_seed(index),
                max_prompt_tokens=MAX_PROMPT_TOKENS,
                max_response_tokens=MAX_RESPONSE_TOKENS,
                temperature=0,
            )
            row = _ifeval_row(
                method, prompts[index], index, binding_sha, payload,
            )
            _validate_ifeval_row(
                row, method, prompts[index], index, binding_sha,
            )
            stream.write(json.dumps(
                row, ensure_ascii=False, sort_keys=True, allow_nan=False,
            ) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    return _receipt(
        receipt_path, stage="generate_ifeval_shard",
        inputs=[*asset_inputs, *model_inputs], outputs=[target],
        metadata={
            "evaluation_protocol": PROTOCOL,
            "config_sha256": contract["config_sha256"],
            "method": method, "shard_index": shard_index,
            "shards": shards, "indices": indices,
            "model_binding": binding,
            "model_binding_sha256": binding_sha,
            "official_source_revision": settings["choices"]["benchmark"].get(
                "official_source_revision"
            ),
            "cap": MAX_RESPONSE_TOKENS, "temperature": 0,
        },
    )


def merge_ifeval(config, method, ifeval_input, official_source, nltk_data,
                 output_dir, shards=DEFAULT_SHARDS, *, benchmark_loader=None,
                 scorer=None):
    """Merge exact coverage and score with the pinned official checker."""
    contract = evaluation_contract(config)
    if (method not in METHODS or type(shards) is not int
            or not 1 <= shards <= IFEVAL_PROMPTS):
        raise ValueError("Invalid IFEval merge method or shard count")
    loader = benchmark_loader or _load_ifeval_assets
    settings, prompts, asset_inputs = loader(
        ifeval_input, official_source, nltk_data,
    )
    if len(prompts) != IFEVAL_PROMPTS:
        raise ValueError("IFEval coverage changed")
    root = Path(output_dir).resolve() / "ifeval" / method
    response_path, metric_path, receipt_path = (
        root / "responses.jsonl", root / "metrics.json", root / "receipt.json",
    )
    if receipt_path.is_file():
        verify_receipt(receipt_path, expected_stage="merge_ifeval")
        return _read_json(metric_path)
    combined, shard_inputs, binding_sha = {}, [], None
    for shard_index in range(shards):
        path, shard_receipt = _shard_paths(
            output_dir, "ifeval", method, shard_index, shards,
        )
        receipt = verify_receipt(
            shard_receipt, expected_stage="generate_ifeval_shard",
        )
        metadata = receipt["metadata"]
        if (metadata.get("method") != method
                or metadata.get("shard_index") != shard_index
                or metadata.get("shards") != shards):
            raise ValueError("IFEval shard receipt belongs to another merge")
        if binding_sha is None:
            binding_sha = metadata["model_binding_sha256"]
        elif binding_sha != metadata["model_binding_sha256"]:
            raise ValueError("IFEval shards used different model bindings")
        rows = _read_rows(path)
        expected = list(range(shard_index, IFEVAL_PROMPTS, shards))
        if [row.get("index") for row in rows] != expected:
            raise ValueError("IFEval shard is incomplete or reordered")
        for row, index in zip(rows, expected):
            _validate_ifeval_row(
                row, method, prompts[index], index, binding_sha,
            )
            if index in combined:
                raise ValueError("IFEval generation shards overlap")
            combined[index] = row
        shard_inputs.extend([path, shard_receipt])
    if set(combined) != set(range(IFEVAL_PROMPTS)):
        raise ValueError("IFEval generation coverage is incomplete")
    ordered = [combined[index] for index in range(IFEVAL_PROMPTS)]
    if scorer is None:
        from prism.benchmarks import score_benchmark
        score = score_benchmark(settings, ordered)
    else:
        score = scorer(settings, ordered)
    required = (
        "prompt_level_strict", "instruction_level_strict",
        "prompt_level_loose", "instruction_level_loose",
    )
    metrics = score.get("metrics", {}) if isinstance(score, dict) else {}
    if any(type(metrics.get(name)) not in (int, float)
           or not 0 <= metrics[name] <= 1 for name in required):
        raise ValueError("IFEval scorer did not return the official metric set")
    report = {
        "protocol": IFEVAL_MERGE_PROTOCOL,
        "evaluation_protocol": PROTOCOL,
        "config_sha256": contract["config_sha256"],
        "method": method, "prompts": IFEVAL_PROMPTS,
        "model_binding_sha256": binding_sha,
        "official_source_revision": settings["choices"]["benchmark"].get(
            "official_source_revision"
        ),
        "generation": {
            "temperature": 0, "top_p": 1.0, "top_k": 0,
            "max_prompt_tokens": MAX_PROMPT_TOKENS,
            "max_response_tokens": MAX_RESPONSE_TOKENS,
        },
        "metrics": {name: float(metrics[name]) for name in required},
        "responses_sha256": None,
        "checker_output_sha256": _hash_json(score),
    }
    _publish_jsonl(response_path, ordered)
    report["responses_sha256"] = digest(response_path)
    _publish_json(metric_path, report)
    _receipt(
        receipt_path, stage="merge_ifeval",
        inputs=[*asset_inputs, *shard_inputs],
        outputs=[response_path, metric_path],
        metadata={
            "method": method, "prompts": IFEVAL_PROMPTS,
            "model_binding_sha256": binding_sha,
            "responses_sha256": report["responses_sha256"],
            "prompt_level_strict": report["metrics"]["prompt_level_strict"],
        },
    )
    return report


def _merged_hh(output_dir, method, prompts):
    root = Path(output_dir).resolve() / "hh" / method
    response_path, metric_path, receipt_path = (
        root / "responses.jsonl", root / "metrics.json", root / "receipt.json",
    )
    verify_receipt(receipt_path, expected_stage="merge_hh")
    metrics, records = _read_json(metric_path), _read_rows(response_path)
    if (metrics.get("protocol") != HH_MERGE_PROTOCOL
            or metrics.get("method") != method
            or metrics.get("responses_sha256") != digest(response_path)
            or len(records) != HH_PROMPTS):
        raise ValueError("Merged HH artifact is invalid")
    binding_sha = metrics["model_binding_sha256"]
    for index, (row, prompt) in enumerate(zip(records, prompts)):
        _validate_hh_row(row, method, prompt, index, binding_sha)
    return records, metrics, [response_path, metric_path, receipt_path]


def _judge_settings():
    return {
        "backend": "openai", "api": "responses",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-6-luna", "api_key_env": "OPENAI_API_KEY",
        "reasoning_effort": "medium", "service_tier": "default",
        "max_output_tokens": 128, "max_attempts": 3,
        "timeout_seconds": 120,
    }


def export_judge_packet(config, prompt_dir, output_dir, destination=None):
    """Export hash-bound blind AB/BA tasks; never dispatch an API call."""
    from prism.judges import APIJudge, judge_protocol
    contract = evaluation_contract(config)
    prompts_path, prompt_manifest, prompt_receipt, manifest, prompts = (
        _evaluation_prompt_paths(prompt_dir)
    )
    sources, dependencies = {}, [
        prompts_path, prompt_manifest, prompt_receipt,
    ]
    for method in METHODS:
        sources[method], _, inputs = _merged_hh(
            output_dir, method, prompts,
        )
        dependencies.extend(inputs)
    settings = _judge_settings()
    endpoint = APIJudge(
        {"judges": {"evaluation": settings}}, "evaluation",
    ).url
    tasks = []
    for comparison_index, comparison in enumerate(COMPARISONS):
        left_records = sources[comparison["left"]]
        right_records = sources[comparison["right"]]
        for index, prompt in enumerate(prompts):
            canonical = {
                "left_response_sha256":
                    left_records[index]["response_sha256"],
                "right_response_sha256":
                    right_records[index]["response_sha256"],
            }
            for order_index, order in enumerate(("AB", "BA")):
                if order == "AB":
                    shown_left, shown_right = (
                        left_records[index], right_records[index],
                    )
                else:
                    shown_left, shown_right = (
                        right_records[index], left_records[index],
                    )
                calls = [{
                    "seed": int(np.random.SeedSequence([
                        GENERATION_SEED, comparison_index, index,
                        order_index, attempt, 197,
                    ]).generate_state(1)[0]),
                    # Responses are already materialized in display order.
                    "flip": False,
                } for attempt in range(settings["max_attempts"])]
                tasks.append({
                    "id": f"{comparison['name']}:{index}:{order}",
                    "comparison": comparison["name"], "index": index,
                    "order": order, "prompt_id": prompt["id"],
                    "messages": prompt["messages"],
                    "prompt_sha256": _hash_json(prompt["messages"]),
                    "left": shown_left["response"],
                    "right": shown_right["response"],
                    "left_response_sha256":
                        shown_left["response_sha256"],
                    "right_response_sha256":
                        shown_right["response_sha256"],
                    "canonical_response_sha256": canonical,
                    "calls": calls,
                })
    packet = {
        "kind": "prism_local_judge", "version": 1,
        "stage": "evaluate-judge", "method": "graph-dpo-final",
        "role": "evaluation", "budget": "separate-evaluation-unset",
        "seed": GENERATION_SEED,
        "judge_protocol": judge_protocol("evaluation", "openai"),
        "settings": settings, "request_endpoint": endpoint,
        "config_sha256": contract["config_sha256"],
        "input_sha256": {str(path): digest(path) for path in dependencies},
        "tasks": tasks, "prior_calls": [],
        "graph_dpo": {
            "protocol": JUDGE_PACKET_PROTOCOL,
            "evaluation_protocol": PROTOCOL,
            "evaluation_prompt_pool_sha256":
                manifest["evaluation_prompt_pool_sha256"],
            "prompts": HH_PROMPTS,
            "comparisons": [dict(item) for item in COMPARISONS],
            "answer_orders": ["AB", "BA"],
            "valid_judgments": len(tasks),
            "blind_payload_fields": [
                "conversation", "response_A", "response_B",
            ],
            "paid_execution": {
                "authorized": False,
                "evaluation_budget_usd": None,
                "authorization_protocol": AUTHORIZATION_PROTOCOL,
                "training_label_budget_reuse_forbidden": True,
            },
        },
    }
    from prism.local_judge import _hash
    packet["packet_id"] = _hash(packet)
    target = (Path(destination).resolve() if destination is not None else
              Path(output_dir).resolve() / "judge" / "packet.json")
    _publish_json(target, packet)
    return {
        "packet": str(target), "packet_id": packet["packet_id"],
        "tasks": len(tasks), "prompts": HH_PROMPTS,
        "comparisons": len(COMPARISONS), "orders": 2,
        "http_requests_sent": 0,
        "paid_dispatch_authorized": False,
        "evaluation_budget_usd": None,
    }


def validate_evaluation_dispatch_gate(packet_path, authorization_path=None,
                                      *, execute=False):
    """Fail closed until a separate user-issued evaluation budget exists.

    This function only validates the gate.  It never calls a provider.  A paid
    executor may consume the returned contract together with an isolated
    ``evaluation``-only :class:`~prism.api_budget.USDBudget` ledger.
    """
    from prism.local_judge import _load_packet
    packet = _load_packet(packet_path)
    graph = packet.get("graph_dpo", {})
    if (graph.get("protocol") != JUDGE_PACKET_PROTOCOL
            or packet.get("role") != "evaluation"):
        raise ValueError("Expected a Graph-DPO evaluation Judge packet")
    if not execute:
        return {
            "packet_id": packet["packet_id"],
            "tasks": len(packet["tasks"]), "http_requests_sent": 0,
            "requires": (
                "execute=True plus a separate explicit evaluation-budget "
                "authorization; training-label USD is forbidden"
            ),
        }
    if authorization_path is None:
        raise PermissionError(
            "Paid evaluation is blocked: no separate evaluation budget "
            "authorization was supplied"
        )
    path = Path(authorization_path).resolve()
    authorization = _read_json(path)
    budget = authorization.get("budget_usd")
    unsigned = {key: value for key, value in authorization.items()
                if key != "authorization_sha256"}
    if (authorization.get("protocol") != AUTHORIZATION_PROTOCOL
            or authorization.get("packet_id") != packet["packet_id"]
            or authorization.get("purpose") != "graph_dpo_final_evaluation"
            or authorization.get("authorized_by_user") is not True
            or authorization.get("training_label_budget_reuse") is not False
            or type(budget) not in (int, float) or not math.isfinite(budget)
            or budget <= 0
            or authorization.get("authorization_sha256") != _hash_json(unsigned)):
        raise PermissionError(
            "Paid evaluation authorization is absent, invalid, or attempts "
            "to reuse the training-label budget"
        )
    return {
        "packet_id": packet["packet_id"], "authorization": str(path),
        "authorization_sha256": digest(path),
        "budget_usd": float(budget), "purpose": "evaluation",
        "requires_isolated_ledger": True,
        "http_requests_sent": 0,
    }


def import_judge_results(packet_path, results_path, output_dir):
    """Verify local-judge records and aggregate AB/BA canonical scores."""
    from prism.local_judge import _load_packet, _records
    packet_path, results_path = (
        Path(packet_path).resolve(), Path(results_path).resolve(),
    )
    packet = _load_packet(packet_path)
    graph = packet.get("graph_dpo", {})
    if (graph.get("protocol") != JUDGE_PACKET_PROTOCOL
            or graph.get("answer_orders") != ["AB", "BA"]
            or graph.get("valid_judgments") != 2*HH_PROMPTS*len(COMPARISONS)):
        raise ValueError("Judge packet is not the frozen Graph-DPO contract")
    tasks, interpreted, accounting = _records(
        packet, results_path, with_accounting=True,
    )
    labels = {}
    for task_id, task in tasks.items():
        successful = [
            interpreted[(task_id, attempt)]["label"]
            for attempt in range(len(task["calls"]))
            if (task_id, attempt) in interpreted
            and interpreted[(task_id, attempt)]["label"] is not None
        ]
        if len(successful) != 1:
            raise ValueError(
                "Final Graph-DPO evaluation requires one valid result per "
                "AB/BA task"
            )
        shown_left_score = float(successful[0])
        canonical_left_score = (
            shown_left_score if task["order"] == "AB"
            else 1.0-shown_left_score
        )
        labels[task_id] = canonical_left_score
    comparisons = []
    for comparison_index, comparison in enumerate(COMPARISONS):
        per_prompt = []
        raw = []
        for index in range(HH_PROMPTS):
            order_scores = {
                order: labels[f"{comparison['name']}:{index}:{order}"]
                for order in ("AB", "BA")
            }
            raw.extend(order_scores.values())
            per_prompt.append(float(np.mean(list(order_scores.values()))))
        values = np.asarray(per_prompt, dtype=float)
        rng = np.random.default_rng(np.random.SeedSequence([
            GENERATION_SEED, comparison_index, 7781,
        ]))
        boot = values[rng.integers(
            len(values), size=(2000, len(values)),
        )].mean(axis=1)
        comparisons.append({
            **comparison, "prompts": HH_PROMPTS,
            "win_rate": float(values.mean()),
            "standard_error": float(
                values.std(ddof=1)/math.sqrt(len(values))
            ),
            "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
            "raw_judgment_win_fraction": raw.count(1.0)/len(raw),
            "raw_judgment_tie_fraction": raw.count(0.5)/len(raw),
            "raw_judgment_loss_fraction": raw.count(0.0)/len(raw),
            "position_disagreement_rate": float(np.mean([
                labels[f"{comparison['name']}:{index}:AB"]
                != labels[f"{comparison['name']}:{index}:BA"]
                for index in range(HH_PROMPTS)
            ])),
            "per_prompt_scores_sha256": _hash_json(per_prompt),
        })
    value = {
        "protocol": JUDGE_IMPORT_PROTOCOL,
        "evaluation_protocol": PROTOCOL,
        "packet_id": packet["packet_id"],
        "packet_sha256": digest(packet_path),
        "results_sha256": digest(results_path),
        "valid_judgments": len(labels),
        "comparisons": comparisons,
        "accounting": accounting,
        "uncertainty_scope": (
            "prompt bootstrap conditional on one training seed; not "
            "across-seed uncertainty"
        ),
    }
    root = Path(output_dir).resolve() / "judge"
    target, receipt_path = root / "results.import.json", root / "receipt.json"
    _publish_json(target, value)
    _receipt(
        receipt_path, stage="import_evaluation_judge",
        inputs=[packet_path, results_path], outputs=[target],
        metadata={
            "packet_id": packet["packet_id"],
            "valid_judgments": len(labels),
            "comparisons": len(comparisons),
        },
    )
    return value


def aggregate_evaluation(config, output_dir, *, require_judge=False):
    """Build the advisor/paper table without mutating archived V1--V6."""
    contract = evaluation_contract(config)
    root = Path(output_dir).resolve()
    generations, ifeval, inputs = {}, {}, []
    for method in METHODS:
        hh_root, ifeval_root = root / "hh" / method, root / "ifeval" / method
        verify_receipt(hh_root / "receipt.json", expected_stage="merge_hh")
        verify_receipt(
            ifeval_root / "receipt.json", expected_stage="merge_ifeval",
        )
        generations[method] = _read_json(hh_root / "metrics.json")
        ifeval[method] = _read_json(ifeval_root / "metrics.json")
        inputs.extend([
            hh_root / "metrics.json", hh_root / "receipt.json",
            ifeval_root / "metrics.json", ifeval_root / "receipt.json",
        ])
    judge_path, judge_receipt = (
        root / "judge" / "results.import.json",
        root / "judge" / "receipt.json",
    )
    judge = None
    if judge_path.is_file() or judge_receipt.is_file():
        verify_receipt(
            judge_receipt, expected_stage="import_evaluation_judge",
        )
        judge = _read_json(judge_path)
        if judge.get("protocol") != JUDGE_IMPORT_PROTOCOL:
            raise ValueError("Imported Judge summary protocol changed")
        inputs.extend([judge_path, judge_receipt])
    elif require_judge:
        raise RuntimeError(
            "Blind win-rate results are incomplete; export/import Judge "
            "results under a separate evaluation budget"
        )
    comparisons = judge["comparisons"] if judge is not None else [
        {**comparison, "prompts": HH_PROMPTS, "win_rate": None,
         "standard_error": None, "ci95": None,
         "status": "pending_separate_evaluation_budget"}
        for comparison in COMPARISONS
    ]
    by_comparison = {item["name"]: item for item in comparisons}
    rows = []
    for method in METHODS:
        baseline_name = None if method == "pi0" else f"{method}_vs_pi0"
        rows.append({
            "method": method,
            "win_rate_vs_pi0": (
                None if baseline_name is None
                else by_comparison[baseline_name]["win_rate"]
            ),
            "sequence_kl_mc": generations[method]["sequence_kl_mc"],
            "sequence_kl_mc_standard_error":
                generations[method]["sequence_kl_mc_standard_error"],
            "mean_response_tokens":
                generations[method]["mean_response_tokens"],
            "mean_response_tokens_standard_error":
                generations[method]["mean_response_tokens_standard_error"],
            "ifeval_prompt_level_strict":
                ifeval[method]["metrics"]["prompt_level_strict"],
            "ifeval_instruction_level_strict":
                ifeval[method]["metrics"]["instruction_level_strict"],
            "hh_prompts": HH_PROMPTS,
            "ifeval_prompts": IFEVAL_PROMPTS,
        })
    value = {
        "protocol": RESULTS_PROTOCOL,
        "evaluation_protocol": PROTOCOL,
        "config_sha256": contract["config_sha256"],
        "methods": list(METHODS), "rows": rows,
        "comparisons": comparisons,
        "judge_status": "complete" if judge is not None else "pending",
        "judge_budget_scope": "separate_evaluation_only",
        "training_label_budget_reused": False,
    }
    summary_root = root / "summaries"
    json_path, csv_path, receipt_path = (
        summary_root / "results.json", summary_root / "results.csv",
        summary_root / "receipt.json",
    )
    _publish_json(json_path, value)
    fields = list(rows[0])
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fields)
    writer.writeheader()
    writer.writerows(rows)
    from .science_runtime import _publish_bytes
    _publish_bytes(
        csv_path, stream.getvalue().replace("\r\n", "\n").encode("utf-8"),
    )
    _receipt(
        receipt_path, stage="aggregate_evaluation",
        inputs=inputs, outputs=[json_path, csv_path],
        metadata={
            "methods": list(METHODS),
            "judge_status": value["judge_status"],
            "results_sha256": digest(json_path),
        },
    )
    return value


__all__ = [
    "ADAPTER_METHODS", "COMPARISONS", "DEFAULT_SHARDS", "HH_PROMPTS",
    "HH_PROMPTS_PER_SUBSET", "HFAdapterEvaluationBackend", "IFEVAL_PROMPTS",
    "MAX_RESPONSE_TOKENS", "METHODS", "PROTOCOL", "aggregate_evaluation",
    "evaluation_contract", "evaluation_dag", "export_judge_packet",
    "generate_hh_shard", "generate_ifeval_shard", "hh_generation_seed",
    "ifeval_generation_seed", "import_judge_results", "merge_hh",
    "merge_ifeval", "prepare_evaluation_prompts",
    "validate_evaluation_dispatch_gate",
]
