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
* all 541 official IFEval prompts/checkers, generated greedily with the
  established 2,048-token response cap and 2,047-token prompt gate; and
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
import sqlite3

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


PROTOCOL = "graph_dpo_evaluation_v2"
PROMPT_PROTOCOL = "graph_dpo_hh_test_prompts_v1"
HH_SHARD_PROTOCOL = "graph_dpo_hh_generation_shard_v1"
HH_MERGE_PROTOCOL = "graph_dpo_hh_generation_merge_v1"
IFEVAL_SHARD_PROTOCOL = "graph_dpo_ifeval_generation_shard_v1"
IFEVAL_MERGE_PROTOCOL = "graph_dpo_official_ifeval_v1"
JUDGE_PACKET_PROTOCOL = "graph_dpo_blind_judge_packet_v1"
JUDGE_IMPORT_PROTOCOL = "graph_dpo_blind_judge_import_v1"
RESULTS_PROTOCOL = "graph_dpo_evaluation_results_v2"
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
IFEVAL_MAX_PROMPT_TOKENS = 2047
IFEVAL_MAX_RESPONSE_TOKENS = 2048
IFEVAL_INPUT_SHA256 = (
    "5e180e38c95f64e28bd0796e0469509b884aff83973990b2683b12be062dbf1c"
)
IFEVAL_NLTK_VERSION = "3.9.1"
IFEVAL_DATASET_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
IFEVAL_ASSET_MANIFEST_KIND = "prism_graph_dpo_ifeval_assets"
IFEVAL_ASSET_MANIFEST_VERSION = 1
IFEVAL_ASSET_PAYLOADS = 132
_IFEVAL_LANGUAGES = (
    "czech", "danish", "dutch", "english", "estonian", "finnish",
    "french", "german", "greek", "italian", "malayalam", "norwegian",
    "polish", "portuguese", "russian", "slovene", "spanish", "swedish",
    "turkish",
)
_IFEVAL_SOURCE_PAYLOADS = {
    "LICENSE",
    "instruction_following_eval/README.md",
    "instruction_following_eval/evaluation_lib.py",
    "instruction_following_eval/instructions.py",
    "instruction_following_eval/instructions_registry.py",
    "instruction_following_eval/instructions_util.py",
    "instruction_following_eval/requirements.txt",
}


def _ifeval_nltk_payloads():
    punkt = {
        "tokenizers/punkt.zip", "tokenizers/punkt/.DS_Store",
        "tokenizers/punkt/README", "tokenizers/punkt/PY3/README",
    }
    punkt.update(
        f"tokenizers/punkt/{language}.pickle"
        for language in _IFEVAL_LANGUAGES
    )
    punkt.update(
        f"tokenizers/punkt/PY3/{language}.pickle"
        for language in _IFEVAL_LANGUAGES
    )
    punkt_tab = {
        "tokenizers/punkt_tab.zip", "tokenizers/punkt_tab/README",
    }
    punkt_tab.update(
        f"tokenizers/punkt_tab/{language}/{filename}"
        for language in _IFEVAL_LANGUAGES
        for filename in (
            "abbrev_types.txt", "collocations.tab", "ortho_context.tab",
            "sent_starters.txt",
        )
    )
    result = frozenset(punkt | punkt_tab)
    if len(result) != 120:
        raise RuntimeError("Frozen IFEval NLTK file set changed")
    return result


_IFEVAL_NLTK_PAYLOADS = _ifeval_nltk_payloads()
GENERATION_SEED = 11
_SHA256 = __import__("re").compile(r"[0-9a-f]{64}")


def evaluation_contract(config):
    """Return the immutable scientific contract; this never authorizes work."""
    from prism.benchmarks import IFEVAL_SOURCE_REVISION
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
            "input_sha256": IFEVAL_INPUT_SHA256,
            "dataset_revision": IFEVAL_DATASET_REVISION,
            "official_checker": True,
            "official_source_revision": IFEVAL_SOURCE_REVISION,
            "nltk_version": IFEVAL_NLTK_VERSION,
            "temperature": 0,
            "max_prompt_tokens": IFEVAL_MAX_PROMPT_TOKENS,
            "max_response_tokens": IFEVAL_MAX_RESPONSE_TOKENS,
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
    """Describe the offline evaluation stages; paid dispatch is absent."""
    experiment = _contract(config)
    contract = evaluation_contract(config)
    training = {
        "pilot_graph": "dpo_ours_continuation",
        "han_goyal_ma_v2_global": "dpo_willma_direct",
        "uniform_global": "dpo_uniform_direct",
    }
    prompt_dependency = (
        "candidate_pool_handoff_import"
        if experiment.get("protocol") == "hh_fixed_pool_graph_dpo_continuation_v3"
        else "prompt_pool_prepare"
    )
    stages = [{
        "name": "evaluation_prompt_prepare",
        "depends_on": [prompt_dependency],
        "runnable": True, "paid": False,
    }]
    merges = []
    for method in METHODS:
        dependencies = ["evaluation_prompt_prepare"]
        if method != "pi0":
            dependencies.append(training[method])
        generate = f"evaluation_generate_{method}"
        merge = f"evaluation_merge_{method}"
        stages.extend([
            {
                "name": generate, "depends_on": dependencies,
                "runnable": True, "paid": False, "shards": DEFAULT_SHARDS,
                "suites": ["hh", "ifeval"],
            },
            {
                "name": merge, "depends_on": [generate],
                "runnable": True, "paid": False,
            },
        ])
        merges.append(merge)
    stages.extend([
        {
            "name": "evaluation_judge_export", "depends_on": merges,
            "runnable": True, "paid": False,
        },
        {
            "name": "evaluation_offline_aggregate", "depends_on": merges,
            "runnable": True, "paid": False,
        },
        {
            "name": "evaluation_judge_import",
            "depends_on": ["evaluation_judge_export", "external_judge_results"],
            "runnable": True, "paid": False, "manual": True,
            "gate": "separate_explicit_evaluation_budget_authorization",
        },
        {
            "name": "evaluation_final_aggregate",
            "depends_on": [*merges, "evaluation_judge_import"],
            "runnable": True, "paid": False,
        },
    ])
    return {
        "protocol": PROTOCOL,
        "config_sha256": contract["config_sha256"],
        "methods": list(METHODS), "paid_dispatch_implemented": False,
        "stages": stages,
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


def _handoff_training_prompt_paths(training_prompts, config):
    """Load v3 prompts through the new-run handoff receipt, never an old receipt."""
    supplied = Path(training_prompts).resolve()
    prompts = supplied / "prompts.jsonl" if supplied.is_dir() else supplied
    prompt_root = prompts.parent
    manifest = prompt_root / "manifest.json"
    forbidden = prompt_root / "receipt.json"
    if not prompts.is_file() or not manifest.is_file():
        raise ValueError("Continuation training prompts need prompts and manifest")
    if forbidden.exists():
        raise ValueError("Continuation training prompts contain an archived receipt")
    run_root = prompt_root.parent.parent
    candidate_pool = run_root / "candidate_pool"
    from .continuation import verify_handoff_pool

    verify_handoff_pool(candidate_pool, config)
    if digest(prompts) != _read_json(manifest).get("prompts_jsonl_sha256"):
        raise ValueError("Training prompt manifest no longer binds prompts.jsonl")
    return prompts, manifest, candidate_pool / "receipt.json"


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
    if contract.get("protocol") == "hh_fixed_pool_graph_dpo_continuation_v3":
        training_path, training_manifest, training_receipt = (
            _handoff_training_prompt_paths(training_prompts, contract)
        )
    else:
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


def _backend_binding(config, method, adapter_dir, backend):
    if backend is None:
        binding, input_paths = _adapter_binding(config, method, adapter_dir)
        return binding, _binding_hash(binding), input_paths
    active = backend
    if not hasattr(active, "generate") or not isinstance(
            getattr(active, "input_paths", []), (list, tuple)):
        raise ValueError("Evaluation backend interface is incomplete")
    binding = getattr(active, "binding", None)
    binding_sha = _binding_hash(binding)
    return binding, binding_sha, [Path(p) for p in active.input_paths]


def _backend(config, method, adapter_dir, backend):
    active = backend or HFAdapterEvaluationBackend(
        config, method, adapter_dir,
    )
    binding, binding_sha, input_paths = _backend_binding(
        config, method, adapter_dir, active,
    )
    return active, binding, binding_sha, input_paths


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


def _resume_jsonl_prefix(path):
    """Recover one interrupted final JSONL write, never interior corruption."""
    target = Path(path)
    if not target.is_file():
        return []
    payload = target.read_bytes()
    if not payload:
        return []
    boundary = payload.rfind(b"\n") + 1
    prefix, tail = payload[:boundary], payload[boundary:]
    records = []
    for number, encoded in enumerate(prefix.splitlines(), start=1):
        if not encoded.strip():
            raise ValueError(f"JSONL contains an empty complete line: {number}")
        try:
            records.append(json.loads(encoded.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(
                f"JSONL complete prefix is corrupt at line {number}"
            ) from error
    if tail:
        try:
            json.loads(tail.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            with target.open("r+b") as stream:
                stream.truncate(boundary)
                stream.flush()
                os.fsync(stream.fileno())
        else:
            raise ValueError(
                "JSONL has a complete unterminated row; refusing to discard it"
            )
    return records


def _verify_generation_shard_receipt(path, suite, method, shard_index,
                                     shards, *, config_sha256=None,
                                     model_binding_sha256=None,
                                     required_inputs=()):
    if suite not in {"hh", "ifeval"}:
        raise ValueError("Unknown evaluation suite")
    receipt = verify_receipt(
        path, expected_stage=f"generate_{suite}_shard",
    )
    metadata = receipt.get("metadata", {})
    expected = {
        "evaluation_protocol": PROTOCOL,
        "method": method, "shard_index": shard_index, "shards": shards,
        "cap": (
            MAX_RESPONSE_TOKENS
            if suite == "hh" else IFEVAL_MAX_RESPONSE_TOKENS
        ),
        "temperature": 1.0 if suite == "hh" else 0,
    }
    if config_sha256 is not None:
        expected["config_sha256"] = config_sha256
    if model_binding_sha256 is not None:
        expected["model_binding_sha256"] = model_binding_sha256
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(
            f"{suite} shard receipt belongs to another evaluation contract"
        )
    input_hashes = receipt.get("input_sha256", {})
    if any(
            input_hashes.get(str(Path(item))) != digest(item)
            for item in required_inputs):
        raise ValueError(
            f"{suite} shard receipt omits a required immutable input"
        )
    return receipt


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
        _, binding_sha, _ = _backend_binding(
            config, method, adapter_dir, backend,
        )
        return _verify_generation_shard_receipt(
            receipt_path, "hh", method, shard_index, shards,
            config_sha256=contract["config_sha256"],
            model_binding_sha256=binding_sha,
        )
    active, binding, binding_sha, model_inputs = _backend(
        config, method, adapter_dir, backend,
    )
    indices = list(range(shard_index, HH_PROMPTS, shards))
    previous = _resume_jsonl_prefix(target)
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
            "cap": MAX_RESPONSE_TOKENS, "temperature": 1.0,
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
        value = _read_json(metric_path)
        _validate_hh_metrics(value, contract, method)
        return value
    combined, shard_inputs, binding_sha = {}, [], None
    for shard_index in range(shards):
        path, shard_receipt = _shard_paths(
            output_dir, "hh", method, shard_index, shards,
        )
        receipt = _verify_generation_shard_receipt(
            shard_receipt, "hh", method, shard_index, shards,
            config_sha256=contract["config_sha256"],
        )
        metadata = receipt["metadata"]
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
        "generation": {
            "temperature": 1.0, "top_p": 1.0, "top_k": 0,
            "max_prompt_tokens": MAX_PROMPT_TOKENS,
            "max_response_tokens": MAX_RESPONSE_TOKENS,
        },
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


def _validate_ifeval_nltk_assets(nltk_data):
    root = Path(nltk_data).resolve()
    manifest_path = root / "resource-manifest.json"
    if not manifest_path.is_file():
        raise ValueError("IFEval NLTK resource manifest is missing")
    manifest = _read_json(manifest_path)
    files = manifest.get("files")
    if (set(manifest) != {"nltk_version", "resources", "files"}
            or manifest.get("nltk_version") != IFEVAL_NLTK_VERSION
            or manifest.get("resources") != ["punkt", "punkt_tab"]
            or not isinstance(files, dict)
            or set(files) != _IFEVAL_NLTK_PAYLOADS):
        raise ValueError("IFEval NLTK resource manifest changed")
    for relative, expected in files.items():
        if (not isinstance(relative, str)
                or not _SHA256.fullmatch(str(expected))):
            raise ValueError("IFEval NLTK resource manifest is malformed")
        path = (root / relative.replace("\\", "/")).resolve()
        if (not path.is_relative_to(root) or not path.is_file()
                or digest(path) != expected):
            raise ValueError(f"IFEval NLTK resource changed: {relative}")
    try:
        import nltk
    except ImportError as error:
        raise RuntimeError("The pinned IFEval NLTK runtime is unavailable") from error
    if nltk.__version__ != IFEVAL_NLTK_VERSION:
        raise ValueError("IFEval NLTK runtime version changed")
    return manifest_path


def _validate_evaluation_assets(ifeval_input, official_source, nltk_data,
                                assets_manifest, *,
                                expected_manifest_sha256=None):
    manifest_path = Path(assets_manifest).resolve()
    root = manifest_path.parent
    input_path = Path(ifeval_input).resolve()
    source = Path(official_source).resolve()
    nltk = Path(nltk_data).resolve()
    if (manifest_path.name != "evaluation-assets.manifest.json"
            or input_path != root / "data" / "small" / "ifeval.jsonl"
            or source != root / "assets" / "ifeval"
            or nltk != root / "assets" / "nltk_data"):
        raise ValueError("IFEval asset paths do not match the unified manifest")
    if (expected_manifest_sha256 is not None
            and (not _SHA256.fullmatch(str(expected_manifest_sha256))
                 or digest(manifest_path) != expected_manifest_sha256)):
        raise ValueError("IFEval unified asset manifest SHA-256 changed")
    value = _read_json(manifest_path)
    expected_keys = {
        "kind", "version", "checker_revision", "dataset_revision",
        "nltk_version", "files",
    }
    from prism.benchmarks import IFEVAL_SOURCE_REVISION, IFEVAL_REPOSITORY
    if (set(value) != expected_keys
            or value.get("kind") != IFEVAL_ASSET_MANIFEST_KIND
            or value.get("version") != IFEVAL_ASSET_MANIFEST_VERSION
            or value.get("checker_revision") != IFEVAL_SOURCE_REVISION
            or value.get("dataset_revision") != IFEVAL_DATASET_REVISION
            or value.get("nltk_version") != IFEVAL_NLTK_VERSION):
        raise ValueError("IFEval unified asset manifest protocol changed")
    files = value.get("files")
    fixed = {
        "asset-audit.json", "assets/ifeval/source-manifest.json",
        "assets/nltk_data/resource-manifest.json",
        "data/small/ifeval.jsonl", "raw/ifeval_input_data.jsonl",
        *{f"assets/ifeval/{name}" for name in _IFEVAL_SOURCE_PAYLOADS},
    }
    expected_files = fixed | {
        f"assets/nltk_data/{name}" for name in _IFEVAL_NLTK_PAYLOADS
    }
    if (not isinstance(files, dict)
            or len(files) != IFEVAL_ASSET_PAYLOADS
            or set(files) != expected_files):
        raise ValueError("IFEval unified asset file set changed")
    payloads = []
    for relative, expected in files.items():
        if (not isinstance(relative, str)
                or not _SHA256.fullmatch(str(expected))):
            raise ValueError("IFEval unified asset manifest is malformed")
        path = (root / relative).resolve()
        if (not path.is_relative_to(root) or not path.is_file()
                or digest(path) != expected):
            raise ValueError(f"IFEval unified asset changed: {relative}")
        payloads.append(path)
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*") if path.is_file() and path != manifest_path
    }
    if actual != expected_files:
        raise ValueError("IFEval asset root has missing or unlisted files")
    source_manifest = _read_json(source / "source-manifest.json")
    if (source_manifest.get("repository") != IFEVAL_REPOSITORY
            or source_manifest.get("revision") != IFEVAL_SOURCE_REVISION
            or set(source_manifest.get("files", {})) != _IFEVAL_SOURCE_PAYLOADS):
        raise ValueError("IFEval official source manifest changed")
    for relative, expected in source_manifest["files"].items():
        if files[f"assets/ifeval/{relative}"] != expected:
            raise ValueError("IFEval source and unified manifests disagree")
    nltk_manifest = _read_json(_validate_ifeval_nltk_assets(nltk))
    for relative, expected in nltk_manifest["files"].items():
        if files[f"assets/nltk_data/{relative}"] != expected:
            raise ValueError("IFEval NLTK and unified manifests disagree")
    if digest(input_path) != IFEVAL_INPUT_SHA256:
        raise ValueError("Official IFEval input JSONL changed")
    return [manifest_path, *sorted(payloads)]


def _load_ifeval_assets(ifeval_input, official_source, nltk_data,
                        assets_manifest, *, expected_manifest_sha256=None):
    """Reuse the audited V3 pinned-source and official-checker preflight."""
    from prism.benchmarks import IFEVAL_SOURCE_REVISION
    from prism.v3.lora_ifeval import _benchmark
    payloads = _validate_evaluation_assets(
        ifeval_input, official_source, nltk_data, assets_manifest,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    settings, prompts, dependencies = _benchmark(
        ifeval_input, official_source, nltk_data,
    )
    if len(prompts) != IFEVAL_PROMPTS:
        raise ValueError("Official IFEval must retain all 541 prompts")
    # Scoring does not depend on the generation cap.  Record the Graph-DPO cap
    # in this local settings object so the saved report describes what ran.
    settings = json.loads(json.dumps(settings))
    settings["benchmark"].update(
        max_new_tokens=IFEVAL_MAX_RESPONSE_TOKENS,
        max_prompt_tokens=IFEVAL_MAX_PROMPT_TOKENS,
        temperature=0,
    )
    if (settings["choices"]["benchmark"].get("official_source_revision")
            != IFEVAL_SOURCE_REVISION):
        raise ValueError("IFEval checker revision changed")
    return settings, prompts, list(dict.fromkeys([*payloads, *dependencies]))


def _ifeval_row(method, prompt, index, binding_sha, payload):
    _validate_generated_payload(
        payload, max_response_tokens=IFEVAL_MAX_RESPONSE_TOKENS,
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
            "max_prompt_tokens": IFEVAL_MAX_PROMPT_TOKENS,
            "max_response_tokens": IFEVAL_MAX_RESPONSE_TOKENS,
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
                "max_prompt_tokens": IFEVAL_MAX_PROMPT_TOKENS,
                "max_response_tokens": IFEVAL_MAX_RESPONSE_TOKENS,
            }
            or row.get("model_binding_sha256") != binding_sha
            or row.get("response_sha256") != _text_sha256(
                row.get("response", None)
            )):
        raise ValueError("IFEval response identity or protocol changed")
    _validate_generated_payload(
        row, max_response_tokens=IFEVAL_MAX_RESPONSE_TOKENS,
        require_scores=False,
    )
    if row.get("response_length") != len(row["response_tokens"]):
        raise ValueError("IFEval response length metadata changed")


def generate_ifeval_shard(config, method, ifeval_input, official_source,
                          nltk_data, assets_manifest, output_dir, shard_index,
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
        ifeval_input, official_source, nltk_data, assets_manifest,
    )
    if (len(prompts) != IFEVAL_PROMPTS
            or [prompt.get("id") for prompt in prompts].count(None)):
        raise ValueError("IFEval loader did not return 541 identified prompts")
    target, receipt_path = _shard_paths(
        output_dir, "ifeval", method, shard_index, shards,
    )
    if receipt_path.is_file():
        _, binding_sha, _ = _backend_binding(
            config, method, adapter_dir, backend,
        )
        return _verify_generation_shard_receipt(
            receipt_path, "ifeval", method, shard_index, shards,
            config_sha256=contract["config_sha256"],
            model_binding_sha256=binding_sha,
            required_inputs=asset_inputs,
        )
    active, binding, binding_sha, model_inputs = _backend(
        config, method, adapter_dir, backend,
    )
    indices = list(range(shard_index, IFEVAL_PROMPTS, shards))
    previous = _resume_jsonl_prefix(target)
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
                max_prompt_tokens=IFEVAL_MAX_PROMPT_TOKENS,
                max_response_tokens=IFEVAL_MAX_RESPONSE_TOKENS,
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
            "cap": IFEVAL_MAX_RESPONSE_TOKENS, "temperature": 0,
        },
    )


def merge_ifeval(config, method, ifeval_input, official_source, nltk_data,
                 assets_manifest, output_dir, shards=DEFAULT_SHARDS, *,
                 benchmark_loader=None, scorer=None):
    """Merge exact coverage and score with the pinned official checker."""
    contract = evaluation_contract(config)
    if (method not in METHODS or type(shards) is not int
            or not 1 <= shards <= IFEVAL_PROMPTS):
        raise ValueError("Invalid IFEval merge method or shard count")
    loader = benchmark_loader or _load_ifeval_assets
    settings, prompts, asset_inputs = loader(
        ifeval_input, official_source, nltk_data, assets_manifest,
    )
    if len(prompts) != IFEVAL_PROMPTS:
        raise ValueError("IFEval coverage changed")
    root = Path(output_dir).resolve() / "ifeval" / method
    response_path, metric_path, receipt_path = (
        root / "responses.jsonl", root / "metrics.json", root / "receipt.json",
    )
    if receipt_path.is_file():
        verify_receipt(receipt_path, expected_stage="merge_ifeval")
        value = _read_json(metric_path)
        _validate_ifeval_metrics(value, contract, method)
        return value
    combined, shard_inputs, binding_sha = {}, [], None
    for shard_index in range(shards):
        path, shard_receipt = _shard_paths(
            output_dir, "ifeval", method, shard_index, shards,
        )
        receipt = _verify_generation_shard_receipt(
            shard_receipt, "ifeval", method, shard_index, shards,
            config_sha256=contract["config_sha256"],
            required_inputs=asset_inputs,
        )
        metadata = receipt["metadata"]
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
            "max_prompt_tokens": IFEVAL_MAX_PROMPT_TOKENS,
            "max_response_tokens": IFEVAL_MAX_RESPONSE_TOKENS,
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


def _validate_hh_metrics(value, contract, method):
    if (not isinstance(value, dict)
            or value.get("protocol") != HH_MERGE_PROTOCOL
            or value.get("evaluation_protocol") != PROTOCOL
            or value.get("config_sha256") != contract["config_sha256"]
            or value.get("method") != method
            or value.get("prompts") != HH_PROMPTS
            or value.get("generation") != {
                "temperature": 1.0, "top_p": 1.0, "top_k": 0,
                "max_prompt_tokens": MAX_PROMPT_TOKENS,
                "max_response_tokens": MAX_RESPONSE_TOKENS,
            }):
        raise ValueError("HH merged metrics belong to another contract")
    return value


def _validate_ifeval_metrics(value, contract, method):
    required = (
        "prompt_level_strict", "instruction_level_strict",
        "prompt_level_loose", "instruction_level_loose",
    )
    metrics = value.get("metrics", {}) if isinstance(value, dict) else {}
    if (not isinstance(value, dict)
            or value.get("protocol") != IFEVAL_MERGE_PROTOCOL
            or value.get("evaluation_protocol") != PROTOCOL
            or value.get("config_sha256") != contract["config_sha256"]
            or value.get("method") != method
            or value.get("prompts") != IFEVAL_PROMPTS
            or value.get("generation") != {
                "temperature": 0, "top_p": 1.0, "top_k": 0,
                "max_prompt_tokens": IFEVAL_MAX_PROMPT_TOKENS,
                "max_response_tokens": IFEVAL_MAX_RESPONSE_TOKENS,
            }
            or any(type(metrics.get(name)) not in (int, float)
                   or not 0 <= metrics[name] <= 1 for name in required)):
        raise ValueError("IFEval merged metrics belong to another contract")
    return value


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
            "judge_profile_sha256": _hash_json(settings),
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
                                      *, execute=False, results_path=None):
    """Fail closed until a separate user-issued evaluation budget exists.

    This function only validates the gate.  It never calls a provider.  A paid
    executor may consume the returned contract together with an isolated
    ``evaluation``-only :class:`~prism.api_budget.USDBudget` ledger.
    """
    from prism.local_judge import _load_packet
    packet = _load_packet(packet_path)
    graph = packet.get("graph_dpo", {})
    if (graph.get("protocol") != JUDGE_PACKET_PROTOCOL
            or packet.get("role") != "evaluation"
            or packet.get("settings", {}).get("backend") != "openai"
            or packet.get("request_endpoint")
            != "https://api.openai.com/v1/responses"):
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
    ledger = Path(str(authorization.get("ledger_path", "")))
    results = None if results_path is None else Path(results_path).resolve()
    unsigned = {key: value for key, value in authorization.items()
                if key != "authorization_sha256"}
    if (authorization.get("protocol") != AUTHORIZATION_PROTOCOL
            or authorization.get("packet_id") != packet["packet_id"]
            or authorization.get("purpose") != "graph_dpo_final_evaluation"
            or authorization.get("authorized_by_user") is not True
            or authorization.get("training_label_budget_reuse") is not False
            or type(budget) not in (int, float) or not math.isfinite(budget)
            or budget <= 0
            or not ledger.is_absolute() or not ledger.is_file()
            or not _SHA256.fullmatch(str(authorization.get("ledger_sha256")))
            or digest(ledger) != authorization.get("ledger_sha256")
            or not _SHA256.fullmatch(str(
                authorization.get("ledger_contract_sha256")
            ))
            or results is None or not results.is_file()
            or authorization.get("results_sha256") != digest(results)
            or authorization.get("authorization_sha256") != _hash_json(unsigned)):
        raise PermissionError(
            "Paid evaluation authorization is absent, invalid, or attempts "
            "to reuse the training-label budget"
        )
    ledger_summary = _validate_isolated_evaluation_ledger(
        ledger, packet, float(budget),
        authorization["ledger_contract_sha256"],
    )
    return {
        "packet_id": packet["packet_id"], "authorization": str(path),
        "authorization_sha256": digest(path),
        "budget_usd": float(budget), "purpose": "evaluation",
        "ledger_path": str(ledger.resolve()),
        "ledger_sha256": authorization["ledger_sha256"],
        "ledger_contract_sha256": authorization["ledger_contract_sha256"],
        "results_sha256": authorization["results_sha256"],
        "ledger": ledger_summary,
        "requires_isolated_ledger": True,
        "http_requests_sent": 0,
    }


def _readonly_ledger(path):
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    return connection


def _validate_isolated_evaluation_ledger(path, packet, budget_usd,
                                         contract_sha256):
    """Validate the immutable, evaluation-only USD ledger contract."""
    before = digest(path)
    with _readonly_ledger(path) as database:
        row = database.execute(
            "SELECT value FROM contract WHERE id=1"
        ).fetchone()
        dispatches = database.execute(
            "SELECT id,purpose,model,payload_sha,reserved,charged,status,"
            "response,request_id FROM dispatch ORDER BY id"
        ).fetchall()
    if digest(path) != before or row is None:
        raise ValueError("Evaluation budget ledger changed during audit")
    encoded = row[0]
    if hashlib.sha256(encoded.encode("utf-8")).hexdigest() != contract_sha256:
        raise ValueError("Evaluation budget ledger contract changed")
    contract = json.loads(encoded)
    from prism.api_budget import PRICE_DATE, PRICES, micro_usd
    limits = contract.get("limits", {})
    ceiling = micro_usd(budget_usd)
    if (set(contract) != {"limits", "prices", "price_date"}
            or contract.get("prices") != json.loads(json.dumps(PRICES))
            or contract.get("price_date") != PRICE_DATE
            or set(limits) != {"total", "evaluation"}
            or limits["total"] != ceiling
            or limits["evaluation"] != ceiling):
        raise ValueError("Judge ledger is not an isolated authorized evaluation budget")
    prefix = packet["packet_id"] + "/"
    if (not dispatches
            or any(row[1] != "evaluation"
                   or row[2] != packet["settings"]["model"]
                   or not row[0].startswith(prefix)
                   or row[5] is None or row[6] != "completed"
                   or row[7] is None or not isinstance(row[8], str)
                   or not row[8]
                   for row in dispatches)):
        raise ValueError("Evaluation ledger contains foreign or unsettled dispatches")
    charged = sum(row[5] for row in dispatches)
    if charged > ceiling:
        raise ValueError("Evaluation Judge charges exceed the authorized budget")
    return {
        "dispatches": len(dispatches),
        "charged_micro_usd": charged,
        "charged_usd": charged / 1_000_000,
        "ceiling_usd": budget_usd,
    }


def _audit_judge_result_ledger(packet, results_path, gate):
    """Cross-check every imported result against its settled API dispatch."""
    ledger = Path(gate["ledger_path"])
    if (digest(ledger) != gate["ledger_sha256"]
            or digest(results_path) != gate["results_sha256"]):
        raise ValueError("Judge ledger or results changed after authorization")
    with _readonly_ledger(ledger) as database:
        rows = database.execute(
            "SELECT id,purpose,model,payload_sha,reserved,charged,status,"
            "response,request_id FROM dispatch ORDER BY id"
        ).fetchall()
    dispatches = {row[0]: row for row in rows}
    records = _read_rows(results_path)
    if packet.get("prior_calls"):
        raise ValueError("Graph-DPO final Judge forbids unledgered prior calls")
    from prism.api_budget import PRICE_DATE, usage_micro_usd
    from prism.judges import APIJudge, _messages, _usage
    judge = APIJudge(
        {"judges": {"evaluation": packet["settings"]}}, "evaluation",
    )
    tasks_by_id = {task["id"]: task for task in packet["tasks"]}
    observed = set()
    charged = 0
    for row in records:
        task = tasks_by_id.get(row.get("task_id"))
        attempt = row.get("attempt")
        retry = row.get("transport_retry", 0)
        if (task is None or type(attempt) is not int
                or not 0 <= attempt < len(task["calls"])
                or type(retry) is not int or retry < 0):
            raise ValueError("Judge result cannot be mapped to a ledger dispatch")
        identity = (
            f"{packet['packet_id']}/{task['id']}/{attempt}/{retry}"
        )
        if identity in observed or identity not in dispatches:
            raise ValueError("Judge result dispatch identity is missing or duplicated")
        observed.add(identity)
        call = task["calls"][attempt]
        left, right = task["left"], task["right"]
        if call["flip"]:
            left, right = right, left
        payload = judge._payload(_messages(
            task["messages"], left, right, "evaluation",
            protocol=packet["judge_protocol"],
        ))
        payload_sha = hashlib.sha256(json.dumps(
            payload, ensure_ascii=False, sort_keys=True,
        ).encode("utf-8")).hexdigest()
        ledger_row = dispatches[identity]
        result = row.get("result", {})
        transport = result.get("budget_transport", {})
        raw_response = json.loads(ledger_row[7])
        usage = _usage(raw_response)
        if (ledger_row[1] != "evaluation"
                or ledger_row[2] != packet["settings"]["model"]
                or ledger_row[3] != payload_sha
                or ledger_row[6] != "completed"
                or transport.get("dispatch_id") != identity
                or type(transport.get("replayed_response")) is not bool
                or transport.get("price_date") != PRICE_DATE
                or result.get("request_id") != ledger_row[8]
                or not isinstance(result.get("request_id"), str)
                or not result["request_id"]
                or result.get("response_id") != raw_response.get("id")
                or not isinstance(result.get("response_id"), str)
                or not result["response_id"]
                or result.get("usage") != usage or not usage
                or result.get("response_status") != "completed"
                or raw_response.get("status") != "completed"
                or raw_response.get("model") != ledger_row[2]
                or result.get("model") != ledger_row[2]
                or ledger_row[5] != usage_micro_usd(
                    ledger_row[2], raw_response["usage"],
                    raw_response.get("service_tier"),
                )):
            raise ValueError(
                "Judge result lacks matching OpenAI and isolated-ledger evidence"
            )
        charged += ledger_row[5]
    if observed != set(dispatches):
        raise ValueError("Evaluation ledger and result dispatch sets differ")
    if charged != gate["ledger"]["charged_micro_usd"]:
        raise ValueError("Evaluation ledger charge accounting changed")
    return {
        "ledger_sha256": gate["ledger_sha256"],
        "ledger_contract_sha256": gate["ledger_contract_sha256"],
        "dispatches": len(observed), "charged_micro_usd": charged,
        "charged_usd": charged / 1_000_000,
    }


def import_judge_results(packet_path, results_path, output_dir, *,
                         budget_gate=None):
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
    if not isinstance(budget_gate, dict):
        raise PermissionError(
            "Graph-DPO Judge import requires isolated-ledger budget evidence"
        )
    budget_audit = _audit_judge_result_ledger(
        packet, results_path, budget_gate,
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
        "budget_audit": budget_audit,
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


def aggregate_evaluation(config, output_dir, *, require_judge=False,
                         summary_namespace=None):
    """Build the advisor/paper table without mutating archived V1--V6."""
    if summary_namespace is None:
        summary_namespace = "offline"
    if summary_namespace not in ("offline", "final"):
        raise ValueError("summary_namespace must be offline or final")
    if summary_namespace == "offline" and require_judge:
        raise ValueError("The offline aggregate must never consume Judge data")
    if summary_namespace == "final":
        require_judge = True
    contract = evaluation_contract(config)
    root = Path(output_dir).resolve()
    generations, ifeval, inputs = {}, {}, []
    for method in METHODS:
        hh_root, ifeval_root = root / "hh" / method, root / "ifeval" / method
        verify_receipt(hh_root / "receipt.json", expected_stage="merge_hh")
        verify_receipt(
            ifeval_root / "receipt.json", expected_stage="merge_ifeval",
        )
        generations[method] = _validate_hh_metrics(
            _read_json(hh_root / "metrics.json"), contract, method,
        )
        ifeval[method] = _validate_ifeval_metrics(
            _read_json(ifeval_root / "metrics.json"), contract, method,
        )
        inputs.extend([
            hh_root / "metrics.json", hh_root / "receipt.json",
            ifeval_root / "metrics.json", ifeval_root / "receipt.json",
        ])
    judge_path, judge_receipt = (
        root / "judge" / "results.import.json",
        root / "judge" / "receipt.json",
    )
    judge = None
    include_judge = summary_namespace == "final"
    if include_judge and (judge_path.is_file() or judge_receipt.is_file()):
        verify_receipt(
            judge_receipt, expected_stage="import_evaluation_judge",
        )
        judge = _read_json(judge_path)
        if judge.get("protocol") != JUDGE_IMPORT_PROTOCOL:
            raise ValueError("Imported Judge summary protocol changed")
        inputs.extend([judge_path, judge_receipt])
    elif include_judge and require_judge:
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
            "ifeval_prompt_level_loose":
                ifeval[method]["metrics"]["prompt_level_loose"],
            "ifeval_instruction_level_loose":
                ifeval[method]["metrics"]["instruction_level_loose"],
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
    receipt_stage = "aggregate_evaluation"
    summary_root /= summary_namespace
    receipt_stage += f"_{summary_namespace}"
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
        receipt_path, stage=receipt_stage,
        inputs=inputs, outputs=[json_path, csv_path],
        metadata={
            "methods": list(METHODS),
            "judge_status": value["judge_status"],
            "results_sha256": digest(json_path),
        },
    )
    return value


def _profile_hf_path(profile, key):
    host = Path(profile[key])
    cache = Path(profile["hf_cache_dir"])
    try:
        relative = host.relative_to(cache)
    except ValueError as error:
        raise ValueError(f"{key} must stay inside the bound HF cache") from error
    return Path("/hf") / relative


def _method_adapter(root, method):
    if method == "pi0":
        return None
    if method not in ADAPTER_METHODS:
        raise ValueError(f"Unknown evaluation method: {method}")
    return Path(root) / "training" / method / "final_adapter"


def _verify_dependency_outputs(plan, stage, completed_receipts):
    """Verify one persisted DAG receipt and every physical output it binds."""
    from .orchestrator import validate_stage_receipt

    root = Path(plan["run_root"]).resolve()
    path = root / "receipts" / f"{stage}.json"
    supplied = completed_receipts.get(stage)
    if not path.is_file() or not isinstance(supplied, dict):
        raise ValueError(f"Missing persisted dependency DAG receipt: {stage}")
    persisted = _read_json(path)
    if persisted != supplied:
        raise ValueError(f"Persisted dependency DAG receipt changed: {stage}")
    validate_stage_receipt(
        plan, persisted, expected_stage=stage,
        completed_receipts=completed_receipts,
    )
    outputs = persisted.get("output_sha256", {})
    if not outputs:
        raise ValueError(f"Dependency DAG receipt has no outputs: {stage}")
    verified = []
    for filename, expected in outputs.items():
        artifact = Path(filename)
        if (not artifact.is_absolute()
                or not artifact.resolve().is_relative_to(root)
                or not artifact.is_file()
                or digest(artifact) != expected):
            raise ValueError(
                f"Dependency DAG output changed or escaped the run root: {stage}"
            )
        verified.append(artifact.resolve())
    return {"path": path, "receipt": persisted, "outputs": verified}


def _verify_evaluation_dependencies(plan, stage, completed_receipts):
    matches = [spec for spec in plan["stages"] if spec["stage"] == stage]
    if len(matches) != 1:
        raise ValueError(f"Unknown evaluation stage: {stage}")
    return {
        dependency: _verify_dependency_outputs(
            plan, dependency, completed_receipts,
        )
        for dependency in matches[0]["dependencies"]
    }


def _verify_training_prompt_provenance(plan, completed_receipts,
                                       source_manifest, config=None):
    """Bind held-out selection to the exact same-plan training prompt pool."""
    continuation_v3 = (
        plan.get("experiment_protocol")
        == "hh_fixed_pool_graph_dpo_continuation_v3"
    )
    dependency_stage = (
        "candidate_pool_handoff_import" if continuation_v3
        else "prompt_pool_prepare"
    )
    dependency = _verify_dependency_outputs(
        plan, dependency_stage, completed_receipts,
    )
    root = Path(plan["run_root"]).resolve()
    prompt_root = root / "data" / "prompts"
    if continuation_v3:
        if config is None:
            raise ValueError("Continuation prompt provenance requires the v3 config")
        contract = _contract(config)
        if (_hash_json(contract) != plan.get("config_sha256")
                or contract.get("protocol")
                   != "hh_fixed_pool_graph_dpo_continuation_v3"):
            raise ValueError("Continuation prompt config does not match the plan")
        prompts, manifest_path, receipt_path = _handoff_training_prompt_paths(
            prompt_root, contract,
        )
    else:
        prompts, manifest_path, receipt_path = _training_prompt_paths(prompt_root)
    expected_outputs = {str(receipt_path): digest(receipt_path)}
    if dependency["receipt"].get("output_sha256") != expected_outputs:
        raise ValueError("Training-prompt DAG does not bind its internal receipt")
    manifest = _read_json(manifest_path)
    if manifest.get("source_manifest_sha256") != digest(source_manifest):
        raise ValueError(
            "Training prompt pool and evaluation HH source manifest differ"
        )
    return {
        "prompts": prompts, "manifest": manifest_path,
        "internal_receipt": receipt_path, "dag_receipt": dependency["path"],
    }


_FINAL_TRAINING_BY_METHOD = {
    "pilot_graph": ("dpo_ours_continuation", "ours_continuation"),
    "han_goyal_ma_v2_global": (
        "dpo_willma_direct", "han_goyal_ma_v2_global",
    ),
    "uniform_global": ("dpo_uniform_direct", "uniform_global"),
}


def _verify_method_training_artifacts(plan, method, completed_receipts,
                                      authorization):
    """Bind an evaluated adapter to its same-plan completed DPO stage."""
    if method not in _FINAL_TRAINING_BY_METHOD:
        raise ValueError(f"No final training stage for evaluation method: {method}")
    from .orchestrator import validate_stage_receipt
    from .training_runtime import verify_training_execution_receipt

    stage, run = _FINAL_TRAINING_BY_METHOD[method]
    root = Path(plan["run_root"])
    dag_path = root / "receipts" / f"{stage}.json"
    supplied = completed_receipts.get(stage)
    if not dag_path.is_file() or not isinstance(supplied, dict):
        raise ValueError("Final adapter lacks its completed training DAG receipt")
    dag = _read_json(dag_path)
    if dag != supplied:
        raise ValueError("Persisted training DAG receipt differs from admission")
    validate_stage_receipt(
        plan, dag, expected_stage=stage,
        completed_receipts=completed_receipts,
    )
    output = root / "training" / method
    training_receipt_path = output / "training_receipt.json"
    expected_output = {str(training_receipt_path): digest(training_receipt_path)}
    if dag.get("output_sha256") != expected_output:
        raise ValueError("Training DAG receipt does not bind its training receipt")
    training = verify_training_execution_receipt(
        training_receipt_path, expected_run=run, output_dir=output,
    )
    if (training.get("execution_plan_sha256") != plan["plan_sha256"]
            or training.get("execution_authorization_sha256")
            != authorization.get("authorization_sha256")):
        raise ValueError(
            "Training receipt belongs to another plan or authorization"
        )
    adapter_receipt = output / "final_adapter.receipt.json"
    return {
        "dag_receipt": dag_path,
        "training_receipt": training_receipt_path,
        "adapter_receipt": adapter_receipt,
        "adapter": output / "final_adapter",
    }


def _evaluation_stage_method(stage, prefix):
    if not stage.startswith(prefix):
        raise ValueError(f"Evaluation stage does not start with {prefix}")
    method = stage[len(prefix):]
    if method not in METHODS:
        raise ValueError(f"Unknown evaluation method in stage: {stage}")
    return method


def _evaluation_array_receipts(output, method, shards=DEFAULT_SHARDS):
    result = []
    for suite in ("hh", "ifeval"):
        for index in range(shards):
            _, receipt = _shard_paths(output, suite, method, index, shards)
            result.append((suite, index, receipt))
    return result


def _finalize_evaluation_array(plan, stage, completed_receipts, output,
                               method, *, inputs, model_binding_sha256=None,
                               ifeval_inputs=()):
    from filelock import FileLock
    from .science_runtime import _dag_receipt_path, _publish_dag_receipt

    receipts = _evaluation_array_receipts(output, method)
    if not all(path.is_file() for _, _, path in receipts):
        return None
    lock = _dag_receipt_path(plan, stage).with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock)):
        for suite, index, path in receipts:
            _verify_generation_shard_receipt(
                path, suite, method, index, DEFAULT_SHARDS,
                config_sha256=plan["config_sha256"],
                model_binding_sha256=model_binding_sha256,
                required_inputs=(ifeval_inputs if suite == "ifeval" else ()),
            )
        return _publish_dag_receipt(
            plan, stage, completed_receipts,
            inputs=inputs,
            outputs=[path for _, _, path in receipts],
        )


def execute_evaluation_stage(plan, stage, config, profile, authorization, *,
                             authorization_token, confirm_plan_sha256,
                             completed_receipts, array_index=None,
                             backend=None, benchmark_loader=None,
                             scorer=None):
    """Execute one offline evaluation DAG stage; never dispatch a Judge."""
    from .orchestrator import stage_admission
    from .protocol_guard import require_continuation_execution
    from .science_runtime import _publish_dag_receipt

    require_continuation_execution(
        plan=plan, config=config, operation="evaluation stage execution",
    )
    admission = stage_admission(
        plan, stage, completed_receipts, execute=True,
        authorization=authorization,
        authorization_token=authorization_token,
        confirm_plan_sha256=confirm_plan_sha256,
    )
    contract = _contract(config)
    if _hash_json(contract) != plan.get("config_sha256"):
        raise ValueError("Evaluation config does not match the execution plan")
    root = Path(plan["run_root"])
    if not root.is_absolute():
        raise ValueError("Executable evaluation plan needs an absolute run_root")
    output = root / "evaluation"
    prompt_dir = output / "prompts"
    source_manifest = _profile_hf_path(profile, "source_manifest_path")
    ifeval_input = _profile_hf_path(profile, "ifeval_input_path")
    official_source = _profile_hf_path(
        profile, "ifeval_official_source_path",
    )
    nltk_data = _profile_hf_path(profile, "ifeval_nltk_data_path")
    assets_manifest = _profile_hf_path(
        profile, "ifeval_assets_manifest_path",
    )
    expected_assets_sha256 = profile.get("ifeval_assets_manifest_sha256")
    if (not _SHA256.fullmatch(str(expected_assets_sha256))
            or not assets_manifest.is_file()
            or digest(assets_manifest) != expected_assets_sha256):
        raise ValueError("Profile-bound IFEval asset manifest changed")
    _verify_evaluation_dependencies(plan, stage, completed_receipts)

    if stage == "evaluation_prompt_prepare":
        prompt_inputs = _verify_training_prompt_provenance(
            plan, completed_receipts, source_manifest, contract,
        )
        value = prepare_evaluation_prompts(
            contract, source_manifest, root / "data" / "prompts", prompt_dir,
        )
        internal = prompt_dir / "receipt.json"
        dag = _publish_dag_receipt(
            plan, stage, completed_receipts,
            inputs=[
                source_manifest, prompt_inputs["dag_receipt"],
                prompt_inputs["internal_receipt"], prompt_inputs["prompts"],
                prompt_inputs["manifest"],
            ],
            outputs=[internal],
        )
    elif stage.startswith("evaluation_generate_"):
        method = _evaluation_stage_method(stage, "evaluation_generate_")
        if type(array_index) is not int or not 0 <= array_index < DEFAULT_SHARDS:
            raise ValueError("Evaluation generation requires the Slurm array index")
        adapter = _method_adapter(root, method)
        training_inputs = None
        if adapter is not None:
            training_inputs = _verify_method_training_artifacts(
                plan, method, completed_receipts, authorization,
            )
        active_loader = benchmark_loader
        ifeval_inputs = ()
        if active_loader is None:
            loaded_assets = _load_ifeval_assets(
                ifeval_input, official_source, nltk_data,
                assets_manifest,
                expected_manifest_sha256=expected_assets_sha256,
            )
            ifeval_inputs = loaded_assets[2]

            def preloaded_loader(*_):
                return loaded_assets
            active_loader = preloaded_loader
        _, expected_binding_sha, _ = _backend_binding(
            contract, method, adapter, backend,
        )
        _, hh_receipt = _shard_paths(
            output, "hh", method, array_index, DEFAULT_SHARDS,
        )
        _, ifeval_receipt = _shard_paths(
            output, "ifeval", method, array_index, DEFAULT_SHARDS,
        )
        if hh_receipt.is_file() and ifeval_receipt.is_file():
            hh = _verify_generation_shard_receipt(
                hh_receipt, "hh", method, array_index, DEFAULT_SHARDS,
                config_sha256=plan["config_sha256"],
                model_binding_sha256=expected_binding_sha,
            )
            ifeval = _verify_generation_shard_receipt(
                ifeval_receipt, "ifeval", method, array_index,
                DEFAULT_SHARDS, config_sha256=plan["config_sha256"],
                model_binding_sha256=expected_binding_sha,
                required_inputs=ifeval_inputs,
            )
        else:
            active = backend or HFAdapterEvaluationBackend(
                contract, method, adapter,
            )
            hh = generate_hh_shard(
                contract, method, prompt_dir, output, array_index,
                adapter_dir=adapter, backend=active,
            )
            ifeval = generate_ifeval_shard(
                contract, method, ifeval_input, official_source, nltk_data,
                assets_manifest, output, array_index, adapter_dir=adapter,
                backend=active,
                benchmark_loader=active_loader,
            )
        inputs = [prompt_dir / "receipt.json", assets_manifest]
        if training_inputs is not None:
            inputs.extend([
                training_inputs["dag_receipt"],
                training_inputs["training_receipt"],
                training_inputs["adapter_receipt"],
            ])
        dag = _finalize_evaluation_array(
            plan, stage, completed_receipts, output, method, inputs=inputs,
            model_binding_sha256=expected_binding_sha,
            ifeval_inputs=ifeval_inputs,
        )
        value = {"hh": hh, "ifeval": ifeval, "method": method}
    elif stage.startswith("evaluation_merge_"):
        method = _evaluation_stage_method(stage, "evaluation_merge_")
        hh = merge_hh(contract, method, prompt_dir, output)
        ifeval = merge_ifeval(
            contract, method, ifeval_input, official_source, nltk_data,
            assets_manifest, output, benchmark_loader=benchmark_loader,
            scorer=scorer,
        )
        hh_receipt = output / "hh" / method / "receipt.json"
        ifeval_receipt = output / "ifeval" / method / "receipt.json"
        dag = _publish_dag_receipt(
            plan, stage, completed_receipts,
            inputs=[root / "receipts" / f"evaluation_generate_{method}.json"],
            outputs=[hh_receipt, ifeval_receipt],
        )
        value = {"hh": hh, "ifeval": ifeval, "method": method}
    elif stage == "evaluation_judge_export":
        value = export_judge_packet(contract, prompt_dir, output)
        packet = output / "judge" / "packet.json"
        dag = _publish_dag_receipt(
            plan, stage, completed_receipts,
            inputs=[
                root / "receipts" / f"evaluation_merge_{method}.json"
                for method in METHODS
            ],
            outputs=[packet],
        )
    elif stage == "evaluation_offline_aggregate":
        value = aggregate_evaluation(
            contract, output, require_judge=False,
            summary_namespace="offline",
        )
        internal = output / "summaries" / "offline" / "receipt.json"
        dag = _publish_dag_receipt(
            plan, stage, completed_receipts,
            inputs=[
                root / "receipts" / f"evaluation_merge_{method}.json"
                for method in METHODS
            ],
            outputs=[internal],
        )
    elif stage == "evaluation_final_aggregate":
        value = aggregate_evaluation(
            contract, output, require_judge=True,
            summary_namespace="final",
        )
        internal = output / "summaries" / "final" / "receipt.json"
        dag = _publish_dag_receipt(
            plan, stage, completed_receipts,
            inputs=[
                *[
                    root / "receipts" / f"evaluation_merge_{method}.json"
                    for method in METHODS
                ],
                root / "receipts" / "evaluation_judge_import.json",
            ],
            outputs=[internal],
        )
    else:
        raise NotImplementedError(f"No evaluation runtime adapter for {stage}")
    return {
        "admission": admission, "stage": stage, "result": value,
        "dag_receipt": dag, "stage_complete": dag is not None,
        "paid_api_calls_started": False,
    }


def seal_manual_evaluation_judge_import(
        plan, authorization, evaluation_budget_authorization, *,
        authorization_token, confirm_plan_sha256, completed_receipts):
    """Import externally produced Judge results after a separate budget gate."""
    from .orchestrator import (
        stage_admission,
        validate_execution_authorization,
        validate_stage_receipt,
    )
    from .protocol_guard import require_continuation_execution
    from .science_runtime import _publish_dag_receipt

    require_continuation_execution(
        plan=plan, operation="evaluation Judge import",
    )
    stage = "evaluation_judge_import"
    admission = stage_admission(plan, stage, completed_receipts, execute=False)
    if stage in completed_receipts:
        validate_stage_receipt(
            plan, completed_receipts[stage], expected_stage=stage,
            completed_receipts=completed_receipts,
        )
    elif not admission["ready"]:
        raise PermissionError(
            f"Stage prerequisites are incomplete: {admission['missing_dependencies']}"
        )
    validate_execution_authorization(
        plan, authorization, token=authorization_token,
        confirm_plan_sha256=confirm_plan_sha256, stage=stage,
        required_scope="stage_execute",
    )
    root = Path(plan["run_root"])
    if not root.is_absolute():
        raise ValueError("Executable evaluation plan needs an absolute run_root")
    _verify_evaluation_dependencies(plan, stage, completed_receipts)
    judge = root / "evaluation" / "judge"
    packet, results = judge / "packet.json", judge / "results.jsonl"
    budget_path = Path(evaluation_budget_authorization).resolve()
    gate = validate_evaluation_dispatch_gate(
        packet, budget_path, execute=True, results_path=results,
    )
    value = import_judge_results(
        packet, results, root / "evaluation", budget_gate=gate,
    )
    internal = judge / "receipt.json"
    dag = _publish_dag_receipt(
        plan, stage, completed_receipts,
        inputs=[packet, results, budget_path, gate["ledger_path"]],
        outputs=[internal],
    )
    return {
        "stage": stage, "gate": gate, "result": value,
        "dag_receipt": dag, "stage_complete": True,
        "paid_api_calls_started": False,
    }


__all__ = [
    "ADAPTER_METHODS", "COMPARISONS", "DEFAULT_SHARDS", "HH_PROMPTS",
    "HH_PROMPTS_PER_SUBSET", "HFAdapterEvaluationBackend", "IFEVAL_PROMPTS",
    "IFEVAL_INPUT_SHA256", "IFEVAL_MAX_PROMPT_TOKENS",
    "IFEVAL_MAX_RESPONSE_TOKENS", "IFEVAL_NLTK_VERSION",
    "MAX_RESPONSE_TOKENS", "METHODS", "PROTOCOL", "aggregate_evaluation",
    "evaluation_contract", "evaluation_dag", "export_judge_packet",
    "generate_hh_shard", "generate_ifeval_shard", "hh_generation_seed",
    "ifeval_generation_seed", "import_judge_results", "merge_hh",
    "merge_ifeval", "prepare_evaluation_prompts",
    "execute_evaluation_stage", "seal_manual_evaluation_judge_import",
    "validate_evaluation_dispatch_gate",
]
