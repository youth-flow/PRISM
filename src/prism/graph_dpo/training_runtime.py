"""Executable, hash-bound LoRA-DPO runtime for the graph experiment.

This module is intentionally separate from the acquisition runtime.  It turns
one immutable edge selection plus one imported binary-label artifact into the
three-column conversational preference dataset consumed by TRL 0.15.2, loads
the pinned policy/reference pair offline, and delegates the exact optimizer
interval to :mod:`prism.graph_dpo.dpo_train`.

No function reads an API credential or performs network I/O.  Production
execution requires the external plan authorization enforced by ``dpo_train``.
"""

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

from filelock import FileLock

from prism.io import digest

from .api_dispatch import IMPORT_PROTOCOL
from .api_labeling import canonical_edge_id, canonical_observation_id
from .config import validate
from .dpo_train import (
    DPO_STAGE_BY_RUN,
    DIRECT_METHODS,
    OURS_CONTINUATION,
    OURS_WARMUP,
    RUNS,
    artifact_tree_sha256,
    create_dpo_trainer,
    instantiate_runtime_configs,
    train_bound_run,
    training_contract,
    validate_dpo_execution_authorization,
    validate_warmup_checkpoint,
)
from .orchestrator import (
    hash_json as plan_hash_json,
    make_stage_receipt,
    stage_admission,
    validate_stage_receipt,
)
from .science_runtime import (
    POOL_PROTOCOL,
    SELECTION_PROTOCOL,
    verify_receipt as verify_science_receipt,
)


DATASET_PROTOCOL = "graph_dpo_trl_preference_dataset_v1"
TRAINING_RECEIPT_PROTOCOL = "graph_dpo_training_execution_receipt_v1"
TRAINING_STAGE_TO_RUN = {stage: run for run, stage in DPO_STAGE_BY_RUN.items()}
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _json_bytes(value):
    return (json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ) + "\n").encode("utf-8")


def _hash_json(value):
    return hashlib.sha256(_json_bytes(value).rstrip(b"\n")).hexdigest()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _publish(path, payload):
    """Publish bytes once, accepting only an identical replay."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != payload:
            raise FileExistsError(f"Refusing to replace immutable artifact: {target}")
        return target
    descriptor, name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent,
    )
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def _publish_json(path, value):
    return _publish(path, _json_bytes(value))


def _publish_jsonl(path, values):
    return _publish(path, b"".join(_json_bytes(value) for value in values))


def _contract(config):
    validate(config)
    return {key: deepcopy(value) for key, value in config.items()
            if not key.startswith("_")}


def _artifact_identity(value, identity_key):
    if not isinstance(value, dict):
        raise ValueError("Artifact must be a mapping")
    identity = value.get(identity_key)
    if not isinstance(identity, str) or not _SHA256.fullmatch(identity):
        raise ValueError(f"Artifact lacks a valid {identity_key}")
    body = {key: item for key, item in value.items() if key != identity_key}
    if _hash_json(body) != identity:
        raise ValueError(f"Artifact {identity_key} changed")
    return identity


def _run_phase_method(run):
    if run == OURS_WARMUP:
        return "pilot", "pilot_graph"
    if run == OURS_CONTINUATION:
        return "main", "pilot_graph"
    if run in DIRECT_METHODS:
        return "main", run
    raise ValueError(f"run must be one of {RUNS}")


def _load_pool(config, pool_dir):
    root = Path(pool_dir)
    is_continuation = (
        config.get("protocol") == "hh_fixed_pool_graph_dpo_continuation_v3"
    )
    if is_continuation:
        from .continuation import verify_handoff_pool

        verify_handoff_pool(root, config)
    else:
        verify_science_receipt(
            root / "receipt.json", expected_stage="merge_candidate_pool",
        )
    manifest = _read_json(root / "manifest.json")
    if (manifest.get("protocol") != POOL_PROTOCOL
            or manifest.get("model") != config["model"]
            or not _SHA256.fullmatch(str(manifest.get("pool_sha256", "")))
            or (
                is_continuation
                and manifest["pool_sha256"]
                != config["continuation"]["source_pool_sha256"]
            )):
        raise ValueError("Candidate pool identity changed")
    _artifact_identity(manifest, "pool_sha256")
    rows = _read_rows(root / "pool.jsonl")
    prompts = config["data"]["prompt_count"]
    candidates = config["candidate_pool"]["candidates_per_prompt"]
    if len(rows) != prompts * candidates:
        raise ValueError("Candidate pool row count changed")
    for offset, row in enumerate(rows):
        prompt, candidate = divmod(offset, candidates)
        if (row.get("prompt_index"), row.get("candidate_index")) != (prompt, candidate):
            raise ValueError("Candidate pool is not prompt-major and complete")
        messages = row.get("messages")
        tokens = row.get("response_tokens")
        if (not isinstance(messages, list) or not messages
                or any(not isinstance(message, dict)
                       or set(message) != {"role", "content"}
                       or message["role"] not in {"user", "assistant"}
                       or not isinstance(message["content"], str)
                       for message in messages)
                or not isinstance(row.get("response"), str)
                or not isinstance(tokens, list) or not tokens
                or any(type(token) is not int or token < 0 for token in tokens)):
            raise ValueError("Candidate pool contains an invalid DPO row")
        if candidate and row["messages"] != rows[offset - candidate]["messages"]:
            raise ValueError("Candidates for one prompt have different conversations")
    return root, manifest, rows


def _load_selection(config, run, selection_path, pool_sha256):
    phase, method = _run_phase_method(run)
    path = Path(selection_path)
    receipt_stage = (
        "warmup_manifest"
        if phase == "pilot"
        else "sample_main_occurrence_manifests"
        if config.get("protocol") == "hh_fixed_pool_graph_dpo_continuation_v3"
        else "sample_main_manifests"
    )
    verify_science_receipt(
        path.parent / "receipt.json", expected_stage=receipt_stage,
    )
    value = _read_json(path)
    if value.get("pool_sha256") != pool_sha256:
        raise ValueError("Selection belongs to another candidate pool")
    if phase == "pilot":
        # Warmup manifests use the sampling protocol as their top-level kind.
        if value.get("sampling_receipt", {}).get("one_edge_per_prompt") is not True:
            raise ValueError("Warmup selection is not one edge per prompt")
        identity = _artifact_identity(value, "manifest_sha256")
    else:
        if value.get("protocol") != SELECTION_PROTOCOL or value.get("method") != method:
            raise ValueError("Main selection method/protocol changed")
        identity = _artifact_identity(value, "manifest_sha256")
    edges = value.get("edges")
    expected = (config["dpo"]["adaptive_ours"]["warmup_examples"]
                if phase == "pilot" else
                config["dpo"]["adaptive_ours"]["continuation_examples"]
                if run == OURS_CONTINUATION else
                config["dpo"]["direct_baselines"]["examples"])
    if not isinstance(edges, list) or len(edges) != expected:
        raise ValueError("Selection edge count differs from the frozen run budget")
    normalized = []
    for edge in edges:
        if (not isinstance(edge, list) or len(edge) != 3
                or any(type(item) is not int for item in edge)):
            raise ValueError("Selection contains a malformed edge")
        prompt, left, right = edge
        if (not 0 <= prompt < config["data"]["prompt_count"]
                or not 0 <= left < right < config["candidate_pool"]["candidates_per_prompt"]):
            raise ValueError("Selection contains an out-of-domain edge")
        normalized.append(tuple(edge))
    observation_ids = value.get("observation_ids")
    if (
        not isinstance(observation_ids, list)
        or len(observation_ids) != expected
        or len(set(observation_ids)) != expected
        or any(not _SHA256.fullmatch(str(item)) for item in observation_ids)
    ):
        raise ValueError("Selection needs one unique observation_id per draw")
    edge_indices = value.get("edge_indices")
    candidate_count = config["candidate_pool"]["candidates_per_prompt"]
    pairs = [
        (left, right)
        for left in range(candidate_count)
        for right in range(left + 1, candidate_count)
    ]
    pool_edge_count = config["data"]["prompt_count"] * len(pairs)
    if (
        not isinstance(edge_indices, list)
        or len(edge_indices) != expected
        or any(type(index) is not int or not 0 <= index < pool_edge_count
               for index in edge_indices)
        or any(
            normalized[offset]
            != (
                edge_index // len(pairs),
                *pairs[edge_index % len(pairs)],
            )
            for offset, edge_index in enumerate(edge_indices)
        )
    ):
        raise ValueError("Selection edge indices no longer match canonical edges")
    selected_indices_sha256 = hashlib.sha256(b"".join(
        index.to_bytes(8, "little", signed=True) for index in edge_indices
    )).hexdigest()
    if phase == "main":
        occurrences = value.get("occurrences")
        namespace = value.get("observation_namespace_sha256")
        joint = _read_json(path.parent / "joint_receipt.json")
        _artifact_identity(joint, "artifact_sha256")
        expected_namespace = _hash_json({
            "protocol": "graph_dpo_main_arm_observation_namespace_v1",
            "pool_sha256": pool_sha256,
            "joint_sha256": joint.get("joint_sha256"),
            "method": method,
            "selected_indices_sha256": selected_indices_sha256,
        })
        method_offsets = {
            "pilot_graph": 0,
            "han_goyal_ma_v2_global": config["budget"]["acquisition_preferences"],
            "uniform_global": (
                config["budget"]["acquisition_preferences"]
                + config["budget"]["direct_preferences"]
            ),
        }
        if (
            not isinstance(occurrences, list)
            or len(occurrences) != expected
            or namespace != expected_namespace
            or value.get("sampling_receipt", {}).get("selected_indices_sha256")
            != selected_indices_sha256
            or joint.get("pool_sha256") != pool_sha256
            or joint.get("manifest_sha256_by_method", {}).get(method) != identity
            or joint.get("observation_namespace_sha256_by_method", {}).get(method)
            != namespace
            or any(
                not isinstance(row, dict)
                or set(row) != {
                    "draw_index", "occurrence_index", "observation_id",
                    "canonical_edge_id", "edge_index", "edge",
                }
                for row in occurrences
            )
            or [row.get("draw_index") for row in occurrences]
            != list(range(expected))
            or [row.get("occurrence_index") for row in occurrences]
            != [method_offsets[method] + index for index in range(expected)]
            or [row.get("observation_id") for row in occurrences]
            != observation_ids
            or [tuple(row.get("edge", ())) for row in occurrences] != normalized
            or [row.get("edge_index") for row in occurrences] != edge_indices
            or [row.get("canonical_edge_id") for row in occurrences]
            != [
                canonical_edge_id(pool_sha256, edge, phase="main")
                for edge in normalized
            ]
            or observation_ids != [
                canonical_observation_id(
                    pool_sha256, edge, phase="main",
                    namespace_sha256=namespace, occurrence_index=index,
                )
                for index, edge in enumerate(normalized)
            ]
        ):
            raise ValueError("Main occurrence mapping changed")
    if phase == "pilot":
        namespace = value.get("observation_namespace_sha256")
        expected_namespace = _hash_json({
            "protocol": "graph_dpo_pilot_observation_namespace_v1",
            "pool_sha256": pool_sha256,
            "eligibility_mask_sha256": value.get("eligibility_mask_sha256"),
            "edge_indices": edge_indices,
        })
        if (
            {edge[0] for edge in normalized}
            != set(range(config["data"]["prompt_count"]))
            or namespace != expected_namespace
            or observation_ids != [
                canonical_observation_id(
                    pool_sha256, edge, phase="pilot",
                    namespace_sha256=namespace, occurrence_index=index,
                )
                for index, edge in enumerate(normalized)
            ]
        ):
            raise ValueError("Warmup selection identity or coverage changed")
    return path, value, normalized, observation_ids, phase, identity


def _load_labels(label_path, *, phase, pool_sha256):
    path = Path(label_path)
    value = _read_json(path)
    expected_keys = {
        "schema_version", "protocol", "packet_id", "phase",
        "input_sha256", "labels", "artifact_id",
    }
    sources = value.get("input_sha256")
    if (set(value) != expected_keys or value.get("schema_version") != 2
            or value.get("protocol") != IMPORT_PROTOCOL
            or value.get("phase") != phase
            or not _SHA256.fullmatch(str(value.get("packet_id", "")))
            or not isinstance(sources, dict) or len(sources) != 3
            or any(not isinstance(filename, str) or not filename
                   or not _SHA256.fullmatch(str(sha))
                   for filename, sha in sources.items())):
        raise ValueError("Imported label phase/protocol changed")
    _artifact_identity(value, "artifact_id")
    labels = value.get("labels")
    if not isinstance(labels, list) or not labels:
        raise ValueError("Imported label artifact is empty")
    by_observation = {}
    for row in labels:
        required = {
            "edge_id", "observation_id", "canonical_edge_id", "phase",
            "prompt_index", "canonical_left",
            "canonical_right", "canonical_left_label", "base_request_ids",
            "adjudication_request_id",
        }
        if not isinstance(row, dict) or set(row) != required:
            raise ValueError("Imported label row keys changed")
        edge = (row["prompt_index"], row["canonical_left"], row["canonical_right"])
        expected_canonical_id = canonical_edge_id(pool_sha256, edge, phase=phase)
        base_ids = row["base_request_ids"]
        adjudication_id = row["adjudication_request_id"]
        observation_id = row["observation_id"]
        if (row["edge_id"] != observation_id
                or not _SHA256.fullmatch(str(observation_id))
                or row["canonical_edge_id"] != expected_canonical_id
                or row["phase"] != phase
                or type(row["canonical_left_label"]) is not int
                or row["canonical_left_label"] not in (0, 1)
                or not isinstance(base_ids, dict) or set(base_ids) != {"AB", "BA"}
                or any(not _SHA256.fullmatch(str(request_id))
                       for request_id in base_ids.values())
                or (adjudication_id is not None
                    and not _SHA256.fullmatch(str(adjudication_id)))
                or observation_id in by_observation):
            raise ValueError("Imported label identity/value changed")
        by_observation[observation_id] = row
    return path, value, by_observation


def materialize_dpo_dataset(config, run, *, pool_dir, selection_path,
                            label_path, output_dir,
                            warmup_checkpoint_path=None):
    """Materialize one immutable conversational TRL preference dataset.

    Main-label imports contain method-blind occurrence records.  Only the
    requested method's occurrences are projected, in draw order.  Repeated
    draws of one canonical edge retain distinct observation identities and
    may therefore carry independent labels.
    """
    config = _contract(config)
    if run not in RUNS:
        raise ValueError(f"run must be one of {RUNS}")
    output = Path(output_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(output.with_name(output.name + ".materialize.lock")))
    with lock:
        dataset_path = output / "dataset.jsonl"
        binding_path = output / "binding.json"
        contract_path = output / "training_contract.json"
        receipt_path = output / "receipt.json"
        if receipt_path.is_file():
            receipt = _read_json(receipt_path)
            verify_training_dataset_receipt(receipt_path)
            return {
                "dataset_path": str(dataset_path),
                "binding": _read_json(binding_path),
                "contract": _read_json(contract_path),
                "receipt": receipt,
            }

        pool_root, pool, candidates = _load_pool(config, pool_dir)
        (
            selection_file,
            selection,
            edges,
            observation_ids,
            phase,
            selection_identity,
        ) = _load_selection(
            config, run, selection_path, pool["pool_sha256"],
        )
        label_file, label_artifact, labels = _load_labels(
            label_path, phase=phase, pool_sha256=pool["pool_sha256"],
        )
        count = config["candidate_pool"]["candidates_per_prompt"]
        rows, canonical_edge_ids = [], []
        for (prompt, left, right), observation_id in zip(edges, observation_ids):
            canonical_id = canonical_edge_id(
                pool["pool_sha256"], [prompt, left, right], phase=phase,
            )
            label = labels.get(observation_id)
            if label is None:
                raise ValueError(
                    f"Imported labels omit selected observation {observation_id}"
                )
            if (label["prompt_index"], label["canonical_left"],
                    label["canonical_right"]) != (prompt, left, right):
                raise ValueError("Imported label edge metadata changed")
            group = candidates[prompt * count:(prompt + 1) * count]
            chosen_index = left if label["canonical_left_label"] == 1 else right
            rejected_index = right if chosen_index == left else left
            chosen, rejected = group[chosen_index]["response"], group[rejected_index]["response"]
            # TRL's conversational preference format applies the pinned chat
            # template to the prompt and each one-turn assistant completion.
            # Empty or duplicate decoded completions remain in place: both are
            # valid fixed-pool outcomes and dropping them would change budgets.
            rows.append({
                "prompt": deepcopy(group[0]["messages"]),
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rejected}],
            })
            if label["canonical_edge_id"] != canonical_id:
                raise ValueError("Imported label canonical edge identity changed")
            canonical_edge_ids.append(canonical_id)

        _publish_jsonl(dataset_path, rows)
        warmup_sha = None
        if run == OURS_CONTINUATION:
            warmup_sha = validate_warmup_checkpoint(warmup_checkpoint_path)
        elif warmup_checkpoint_path is not None:
            raise ValueError("Only continuation may bind a warmup checkpoint")
        contract = training_contract(
            config, run=run, candidate_pool_sha256=pool["pool_sha256"],
            selection_manifest_sha256=digest(selection_file),
            label_ledger_sha256=digest(label_file),
            warmup_checkpoint_sha256=warmup_sha,
        )
        binding = {
            "protocol": DATASET_PROTOCOL,
            "run": run, "phase": phase,
            "candidate_pool_sha256": pool["pool_sha256"],
            "selection_manifest_sha256": digest(selection_file),
            "selection_logical_sha256": selection_identity,
            "label_ledger_sha256": digest(label_file),
            "label_artifact_id": label_artifact["artifact_id"],
            "examples": len(rows),
            "observation_ids": observation_ids,
            "canonical_edge_ids": canonical_edge_ids,
            "dataset_sha256": digest(dataset_path),
            "trl_columns": ["prompt", "chosen", "rejected"],
            "preference_format": "conversational",
        }
        binding["binding_sha256"] = _hash_json(binding)
        _publish_json(binding_path, binding)
        _publish_json(contract_path, contract)
        inputs = [
            pool_root / "receipt.json", pool_root / "manifest.json",
            pool_root / "pool.jsonl", selection_file, label_file,
        ]
        if warmup_checkpoint_path is not None:
            inputs.append(Path(warmup_checkpoint_path) / "trainer_state.json")
        receipt = {
            "protocol": DATASET_PROTOCOL, "run": run,
            "input_sha256": {str(path): digest(path) for path in inputs},
            "output_sha256": {
                str(dataset_path): digest(dataset_path),
                str(binding_path): digest(binding_path),
                str(contract_path): digest(contract_path),
            },
            "binding_sha256": binding["binding_sha256"],
            "contract_sha256": contract["contract_sha256"],
        }
        receipt["receipt_sha256"] = _hash_json(receipt)
        _publish_json(receipt_path, receipt)
        return {
            "dataset_path": str(dataset_path), "binding": binding,
            "contract": contract, "receipt": receipt,
        }


def verify_training_dataset_receipt(path):
    value = _read_json(path)
    if (value.get("protocol") != DATASET_PROTOCOL
            or value.get("receipt_sha256") != _hash_json({
                key: item for key, item in value.items() if key != "receipt_sha256"
            })):
        raise ValueError("Invalid DPO dataset receipt")
    for table in ("input_sha256", "output_sha256"):
        entries = value.get(table)
        if not isinstance(entries, dict) or not entries:
            raise ValueError("DPO dataset receipt lacks bound files")
        for filename, expected in entries.items():
            if not Path(filename).is_file() or digest(filename) != expected:
                raise ValueError(f"DPO dataset receipt-bound file changed: {filename}")
    return value


def load_trl_dataset(dataset_dir, *, dataset_factory=None):
    """Load only the three columns accepted by TRL's preference preprocessor."""
    root = Path(dataset_dir)
    verify_training_dataset_receipt(root / "receipt.json")
    binding = _read_json(root / "binding.json")
    _artifact_identity(binding, "binding_sha256")
    rows = _read_rows(root / "dataset.jsonl")
    if (len(rows) != binding["examples"]
            or any(set(row) != {"prompt", "chosen", "rejected"} for row in rows)):
        raise ValueError("Materialized TRL dataset rows changed")
    if dataset_factory is None:
        from datasets import Dataset
        dataset_factory = Dataset.from_list
    return dataset_factory(rows), binding, _read_json(root / "training_contract.json")


def _distributed_environment(environ=None):
    source = os.environ if environ is None else environ
    values = {}
    for name, default in (("WORLD_SIZE", "1"), ("RANK", "0"), ("LOCAL_RANK", "0")):
        raw = source.get(name, default)
        if not isinstance(raw, str) or not re.fullmatch(r"[0-9]+", raw):
            raise ValueError(f"{name} must be a nonnegative integer")
        values[name.lower()] = int(raw)
    if values["rank"] >= values["world_size"] or values["local_rank"] >= values["world_size"]:
        raise ValueError("Distributed rank is outside WORLD_SIZE")
    return values


def validate_four_rank_runtime(environ=None):
    values = _distributed_environment(environ)
    if values["world_size"] != 4 or not 0 <= values["local_rank"] < 4:
        raise RuntimeError("Frozen Graph-DPO execution requires torchrun world size 4")
    return values


def load_policy_reference_tokenizer(config, run, *, warmup_checkpoint_path=None,
                                    model_loader=None, tokenizer_loader=None,
                                    peft_loader=None):
    """Load independent pinned policy/reference models without network access."""
    config = _contract(config)
    if run not in RUNS:
        raise ValueError(f"run must be one of {RUNS}")
    if model_loader is None or tokenizer_loader is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kwargs = {
            "revision": config["model"]["revision"],
            "local_files_only": True, "trust_remote_code": False,
            "torch_dtype": torch.bfloat16, "attn_implementation": "eager",
        }
        model_loader = (model_loader or
                        (lambda: AutoModelForCausalLM.from_pretrained(
                            config["model"]["id"], **kwargs)))
        tokenizer_loader = (tokenizer_loader or
                            (lambda: AutoTokenizer.from_pretrained(
                                config["model"]["id"],
                                revision=config["model"]["revision"],
                                local_files_only=True, trust_remote_code=False,
                                padding_side="left")))
    tokenizer = tokenizer_loader()
    if (not getattr(tokenizer, "chat_template", None)
            or getattr(tokenizer, "eos_token_id", None) is None
            or getattr(tokenizer, "pad_token_id", None) is None
            or tokenizer.pad_token_id == tokenizer.eos_token_id):
        raise ValueError("Pinned DPO tokenizer needs distinct in-vocabulary pad and EOS")
    policy_base = model_loader()
    reference = model_loader()
    if policy_base is reference:
        raise ValueError("Policy and reference must be independent model objects")
    for model in (policy_base, reference):
        if hasattr(model, "config"):
            model.config.use_cache = False
    reference.requires_grad_(False).eval()
    if run == OURS_CONTINUATION:
        validate_warmup_checkpoint(warmup_checkpoint_path)
        if peft_loader is None:
            from peft import PeftModel

            def peft_loader(base, path):
                return PeftModel.from_pretrained(
                    base, str(path), is_trainable=True,
                )
        policy = peft_loader(policy_base, warmup_checkpoint_path)
    else:
        if warmup_checkpoint_path is not None:
            raise ValueError("Start-policy runs cannot load a warmup adapter")
        policy = policy_base
    if not any(parameter.requires_grad for parameter in policy.parameters()):
        raise ValueError("DPO policy has no trainable parameters")
    if any(parameter.requires_grad for parameter in reference.parameters()):
        raise ValueError("DPO reference model must remain frozen")
    return policy, reference, tokenizer


def build_bound_trainer(config, run, *, dataset_dir, output_dir,
                        execution_plan, execution_authorization,
                        authorization_token, confirm_plan_sha256,
                        warmup_checkpoint_path=None, dataset_factory=None,
                        model_loader=None, tokenizer_loader=None,
                        peft_loader=None):
    from .protocol_guard import require_continuation_execution

    require_continuation_execution(
        plan=execution_plan, config=config, operation="DPO trainer construction",
    )
    validate_dpo_execution_authorization(
        config,
        run,
        execution_plan=execution_plan,
        execution_authorization=execution_authorization,
        authorization_token=authorization_token,
        confirm_plan_sha256=confirm_plan_sha256,
    )
    dataset, binding, contract = load_trl_dataset(
        dataset_dir, dataset_factory=dataset_factory,
    )
    if contract.get("run") != run or binding.get("run") != run:
        raise ValueError("Materialized dataset belongs to another DPO run")
    args, peft_config, recipe = instantiate_runtime_configs(config, run, output_dir)
    policy, reference, tokenizer = load_policy_reference_tokenizer(
        config, run, warmup_checkpoint_path=warmup_checkpoint_path,
        model_loader=model_loader, tokenizer_loader=tokenizer_loader,
        peft_loader=peft_loader,
    )
    dataset_binding = {
        key: binding[key] for key in (
            "candidate_pool_sha256", "selection_manifest_sha256",
            "label_ledger_sha256", "examples",
        )
    }
    trainer = create_dpo_trainer(
        config, run,
        execution_plan=execution_plan,
        execution_authorization=execution_authorization,
        authorization_token=authorization_token,
        confirm_plan_sha256=confirm_plan_sha256,
        contract=contract, dataset_binding=dataset_binding,
        warmup_checkpoint_path=warmup_checkpoint_path,
        model=policy, ref_model=reference, args=args,
        peft_config=peft_config, train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.prism_dataset_receipt_path = str(Path(dataset_dir) / "receipt.json")
    trainer.prism_recipe = recipe
    return trainer


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def write_training_receipt(trainer, result, path):
    """Write the final stage receipt on rank zero after distributed barriers."""
    target = Path(path)
    train_result = result.get("train_result")
    metrics = getattr(train_result, "metrics", {})
    value = {
        "protocol": TRAINING_RECEIPT_PROTOCOL,
        "run": result["run"],
        "training_contract_sha256": trainer.prism_training_contract_sha256,
        "execution_plan_sha256": trainer.prism_execution_plan_sha256,
        "execution_authorization_sha256":
            trainer.prism_execution_authorization_sha256,
        "dataset_receipt_sha256": digest(trainer.prism_dataset_receipt_path),
        "global_step": int(trainer.state.global_step),
        "metrics": _json_safe(metrics),
        "warmup_checkpoint": result.get("warmup_checkpoint"),
        "warmup_checkpoint_sha256": result.get("warmup_checkpoint_sha256"),
        "adapter_receipt": result.get("adapter_receipt"),
    }
    value["receipt_sha256"] = _hash_json(value)
    _publish_json(target, value)
    return value


def verify_training_execution_receipt(path, *, expected_run, output_dir):
    """Verify the rank-zero receipt and the artifact it names."""
    value = _read_json(path)
    expected_identity = _hash_json({
        key: item for key, item in value.items() if key != "receipt_sha256"
    })
    if (value.get("protocol") != TRAINING_RECEIPT_PROTOCOL
            or value.get("receipt_sha256") != expected_identity
            or value.get("run") != expected_run):
        raise ValueError("Invalid graph-DPO training execution receipt")
    for name in (
        "training_contract_sha256", "execution_plan_sha256",
        "execution_authorization_sha256", "dataset_receipt_sha256",
    ):
        if not _SHA256.fullmatch(str(value.get(name, ""))):
            raise ValueError(f"Training receipt lacks a valid {name}")
    expected_step = 32 if expected_run == OURS_WARMUP else 288
    if value.get("global_step") != expected_step or not isinstance(value.get("metrics"), dict):
        raise ValueError("Training receipt has the wrong optimizer step or metrics")

    output = Path(output_dir)
    if expected_run == OURS_WARMUP:
        checkpoint = output / "checkpoint-32"
        tree_sha256 = validate_warmup_checkpoint(checkpoint)
        if (value.get("warmup_checkpoint") != str(checkpoint)
                or value.get("warmup_checkpoint_sha256") != tree_sha256
                or value.get("adapter_receipt") is not None):
            raise ValueError("Warmup training receipt does not bind its full checkpoint")
    else:
        receipt = value.get("adapter_receipt")
        adapter = output / "final_adapter"
        adapter_receipt_path = output / "final_adapter.receipt.json"
        if (value.get("warmup_checkpoint") is not None
                or value.get("warmup_checkpoint_sha256") is not None
                or not isinstance(receipt, dict)
                or receipt.get("protocol") != "graph_dpo_peft_adapter_save_v1"
                or receipt.get("directory") != str(adapter)
                or not adapter_receipt_path.is_file()
                or _read_json(adapter_receipt_path) != receipt
                or artifact_tree_sha256(adapter) != receipt.get("tree_sha256")):
            raise ValueError("Final training receipt does not bind its LoRA adapter")
    return value


def execute_dpo_run(config, run, *, dataset_dir, output_dir,
                    execution_plan, execution_authorization,
                    authorization_token, confirm_plan_sha256,
                    warmup_checkpoint_path=None, receipt_path=None,
                    enforce_four_ranks=True, environ=None, **injected):
    """Execute one exact optimizer interval under torchrun.

    This is the sole heavy entry point.  Dataset materialization is a separate
    CPU/hash stage; this function never calls a network service.
    """
    distributed = (_distributed_environment(environ) if not enforce_four_ranks
                   else validate_four_rank_runtime(environ))
    trainer = build_bound_trainer(
        config, run, dataset_dir=dataset_dir, output_dir=output_dir,
        execution_plan=execution_plan,
        execution_authorization=execution_authorization,
        authorization_token=authorization_token,
        confirm_plan_sha256=confirm_plan_sha256,
        warmup_checkpoint_path=warmup_checkpoint_path, **injected,
    )
    result = train_bound_run(trainer)
    is_main = (trainer.is_world_process_zero()
               if hasattr(trainer, "is_world_process_zero")
               else distributed["rank"] == 0)
    receipt = None
    if is_main:
        receipt = write_training_receipt(
            trainer, result,
            receipt_path or Path(output_dir) / "training_receipt.json",
        )
    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is not None and hasattr(accelerator, "wait_for_everyone"):
        accelerator.wait_for_everyone()
    artifacts = {
        key: _json_safe(item) for key, item in result.items()
        if key != "train_result"
    }
    return {"run": run, "rank": distributed["rank"], "main_process": is_main,
            "receipt": receipt, "artifacts": artifacts}


def _training_stage_paths(plan, stage):
    if stage not in TRAINING_STAGE_TO_RUN:
        raise ValueError(f"Unknown graph-DPO training stage: {stage}")
    root = Path(plan["run_root"])
    if not root.is_absolute():
        raise ValueError("Executable graph-DPO plan needs an absolute run_root")
    run = TRAINING_STAGE_TO_RUN[stage]
    if run == OURS_WARMUP:
        output = root / "training" / "ours_warmup"
        return {
            "root": root, "run": run, "pool": root / "candidate_pool",
            "selection": root / "selection" / "pilot" / "warmup_manifest.json",
            "labels": root / "labels" / "pilot" / "labels.json",
            "dataset": output / "trl_dataset", "output": output,
            "warmup_checkpoint": None,
        }
    method = "pilot_graph" if run == OURS_CONTINUATION else run
    output = root / "training" / method
    return {
        "root": root, "run": run, "pool": root / "candidate_pool",
        "selection": root / "selection" / "main" / f"{method}.json",
        "labels": root / "labels" / "main" / "labels.json",
        "dataset": output / "trl_dataset", "output": output,
        "warmup_checkpoint": (
            root / "training" / "ours_warmup" / "checkpoint-32"
            if run == OURS_CONTINUATION else None
        ),
    }


def _publish_training_stage_receipt(plan, stage, completed_receipts, *,
                                    dataset_receipt, training_receipt):
    target = Path(plan["run_root"]) / "receipts" / f"{stage}.json"
    if target.is_file():
        value = _read_json(target)
        validate_stage_receipt(
            plan, value, expected_stage=stage,
            completed_receipts=completed_receipts,
        )
        return value
    value = make_stage_receipt(
        plan, stage, completed_receipts,
        input_sha256={str(Path(dataset_receipt)): digest(dataset_receipt)},
        output_sha256={str(Path(training_receipt)): digest(training_receipt)},
    )
    _publish_json(target, value)
    return value


def _reject_unsealed_partial_training(paths, training_receipt_path):
    """Do not overwrite any trainer artifact whose completion is unproven."""
    if training_receipt_path.is_file() or not paths["output"].is_dir():
        return
    allowed = {"trl_dataset", "trl_dataset.materialize.lock"}
    unexpected = sorted(
        item.name for item in paths["output"].iterdir()
        if item.name not in allowed
    )
    if unexpected:
        raise RuntimeError(
            "Unsealed partial DPO artifacts require explicit recovery; refusing "
            f"to retrain or overwrite: {unexpected[:8]}"
        )


def _distributed_stage_barrier():
    try:
        import torch.distributed as distributed
    except ImportError as error:
        raise RuntimeError("PyTorch distributed is required for DPO execution") from error
    if not distributed.is_available() or not distributed.is_initialized():
        raise RuntimeError("DPO stage barrier requires an initialized torchrun group")
    distributed.barrier()


def execute_training_stage(plan, stage, config, authorization, *,
                           authorization_token, confirm_plan_sha256,
                           completed_receipts, materializer=None,
                           dpo_executor=None, barrier=None):
    """Materialize and execute one authorized four-rank DPO DAG stage."""
    from .protocol_guard import require_continuation_execution

    require_continuation_execution(
        plan=plan, config=config, operation="DPO stage execution",
    )
    admission = stage_admission(
        plan, stage, completed_receipts, execute=True,
        authorization=authorization,
        authorization_token=authorization_token,
        confirm_plan_sha256=confirm_plan_sha256,
    )
    from .dependency_audit import verify_stage_dependency_outputs

    verify_stage_dependency_outputs(plan, stage, completed_receipts)
    contract = _contract(config)
    if plan.get("config_sha256") != plan_hash_json(contract):
        raise ValueError("Training config does not match the execution plan")
    paths = _training_stage_paths(plan, stage)
    materializer = materialize_dpo_dataset if materializer is None else materializer
    dpo_executor = execute_dpo_run if dpo_executor is None else dpo_executor
    barrier = _distributed_stage_barrier if barrier is None else barrier
    materialized = materializer(
        contract, paths["run"], pool_dir=paths["pool"],
        selection_path=paths["selection"], label_path=paths["labels"],
        output_dir=paths["dataset"],
        warmup_checkpoint_path=paths["warmup_checkpoint"],
    )
    dataset_receipt = paths["dataset"] / "receipt.json"
    training_receipt_path = paths["output"] / "training_receipt.json"
    if not dataset_receipt.is_file():
        raise RuntimeError("DPO materializer did not publish its immutable receipt")
    _reject_unsealed_partial_training(paths, training_receipt_path)
    if training_receipt_path.is_file():
        # A previous four-rank job may have completed the expensive immutable
        # artifact and crashed only while sealing the orchestrator receipt.
        # Validate that artifact first, then publish only the missing DAG edge.
        training_receipt = verify_training_execution_receipt(
            training_receipt_path, expected_run=paths["run"],
            output_dir=paths["output"],
        )
        distributed = _distributed_environment()
        if distributed["rank"] == 0:
            _publish_training_stage_receipt(
                plan, stage, completed_receipts,
                dataset_receipt=dataset_receipt,
                training_receipt=training_receipt_path,
            )
        barrier()
        dag_path = paths["root"] / "receipts" / f"{stage}.json"
        if not dag_path.is_file():
            raise RuntimeError("Rank zero did not recover the DPO DAG receipt")
        dag_receipt = _read_json(dag_path)
        validate_stage_receipt(
            plan, dag_receipt, expected_stage=stage,
            completed_receipts=completed_receipts,
        )
        binding = materialized.get("binding", {}) if isinstance(materialized, dict) else {}
        materialized_contract = (
            materialized.get("contract", {}) if isinstance(materialized, dict) else {}
        )
        return {
            "admission": admission, "stage": stage, "run": paths["run"],
            "dataset": {
                "path": str(paths["dataset"] / "dataset.jsonl"),
                "examples": binding.get("examples"),
                "binding_sha256": binding.get("binding_sha256"),
                "contract_sha256": materialized_contract.get("contract_sha256"),
            },
            "execution": {
                "rank": distributed["rank"],
                "main_process": distributed["rank"] == 0,
                "artifacts": {"recovered_existing_training_receipt": True},
            },
            "training_receipt": training_receipt,
            "dag_receipt": dag_receipt, "stage_complete": True,
        }
    execution = dpo_executor(
        contract, paths["run"], dataset_dir=paths["dataset"],
        output_dir=paths["output"], execution_plan=plan,
        execution_authorization=authorization,
        authorization_token=authorization_token,
        confirm_plan_sha256=confirm_plan_sha256,
        warmup_checkpoint_path=paths["warmup_checkpoint"],
        receipt_path=training_receipt_path, enforce_four_ranks=True,
    )
    if (not isinstance(execution, dict)
            or type(execution.get("main_process")) is not bool):
        raise RuntimeError("DPO executor returned an invalid distributed result")
    if execution["main_process"]:
        verify_training_execution_receipt(
            training_receipt_path, expected_run=paths["run"],
            output_dir=paths["output"],
        )
        _publish_training_stage_receipt(
            plan, stage, completed_receipts,
            dataset_receipt=dataset_receipt,
            training_receipt=training_receipt_path,
        )
    # This fourth synchronization point ensures nonzero ranks never report
    # success before rank zero seals the orchestrator receipt.
    barrier()
    training_receipt = verify_training_execution_receipt(
        training_receipt_path, expected_run=paths["run"],
        output_dir=paths["output"],
    )
    dag_path = paths["root"] / "receipts" / f"{stage}.json"
    if not dag_path.is_file():
        raise RuntimeError("Rank zero did not publish the DPO DAG receipt")
    dag_receipt = _read_json(dag_path)
    validate_stage_receipt(
        plan, dag_receipt, expected_stage=stage,
        completed_receipts=completed_receipts,
    )
    binding = materialized.get("binding", {}) if isinstance(materialized, dict) else {}
    materialized_contract = (
        materialized.get("contract", {}) if isinstance(materialized, dict) else {}
    )
    return {
        "admission": admission, "stage": stage, "run": paths["run"],
        "dataset": {
            "path": str(paths["dataset"] / "dataset.jsonl"),
            "examples": binding.get("examples"),
            "binding_sha256": binding.get("binding_sha256"),
            "contract_sha256": materialized_contract.get("contract_sha256"),
        },
        "execution": {
            "rank": execution.get("rank"),
            "main_process": execution["main_process"],
            "artifacts": execution.get("artifacts"),
        },
        "training_receipt": training_receipt,
        "dag_receipt": dag_receipt, "stage_complete": True,
    }
