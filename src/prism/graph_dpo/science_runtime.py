"""Executable, hash-bound scientific stages for the graph-DPO study.

The functions in this module are deliberately narrower than the scheduler
orchestrator.  They materialize the fixed prompt/candidate pool, model forward
artifacts, convex designs, and selection manifests.  Every public stage writes
its completion receipt last and refuses to replace a different artifact.

Heavy model objects are injected in tests.  The default Hugging Face backends
load only the pinned start model (or a caller-supplied warmup PEFT checkpoint)
and never contact a paid API.
"""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from io import BytesIO
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np

from prism.io import digest
from prism.v3.data import parse_pair, tokenizer_fingerprint

from .config import validate
from .api_labeling import canonical_edge_id, canonical_observation_id
from .eligibility import (
    derive_eligible_edges,
    eligibility_sha256,
    validate_eligible_mask,
)
from .graph_oracle import (
    allocate_prompt_mass,
    implicit_dpo_utilities,
    solve_prompt_graph,
)
from .joint_sampling import sample_three_arms, sample_uniform_warmup
from .uniform import uniform_global_design
from .will_ma import (
    complete_edge_design,
    fit_policy_proxy,
    solve_global_design,
    standardize_pca,
)


PROMPT_PROTOCOL = "graph_dpo_prompt_pool_v1"
ROLLOUT_SHARD_PROTOCOL = "graph_dpo_rollout_shard_v1"
POOL_PROTOCOL = "graph_dpo_candidate_pool_v1"
FORWARD_SHARD_PROTOCOL = "graph_dpo_pilot_forward_shard_v1"
FORWARD_PROTOCOL = "graph_dpo_pilot_forward_v1"
DESIGN_PROTOCOL = "graph_dpo_design_artifacts_v1"
SELECTION_PROTOCOL = "graph_dpo_selection_artifacts_v1"
RECEIPT_PROTOCOL = "graph_dpo_science_stage_receipt_v1"
ROLLOUT_SEED_PROTOCOL = "global_prompt_index_times_k_plus_candidate_v1"
DEFAULT_SHARDS = 32


def _json_bytes(value):
    return (json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ) + "\n").encode("utf-8")


def _hash_json(value):
    return hashlib.sha256(_json_bytes(value).rstrip(b"\n")).hexdigest()


def _contract(config):
    validate(config)
    return {key: deepcopy(value) for key, value in config.items()
            if not key.startswith("_")}


def _publish_bytes(path, payload):
    """Atomically publish bytes without replacing an existing artifact."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != payload:
            raise FileExistsError(f"Refusing to replace immutable artifact: {target}")
        return target
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent,
    )
    temporary = Path(temporary)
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
    return _publish_bytes(path, _json_bytes(value))


def _publish_jsonl(path, values):
    payload = b"".join(_json_bytes(value) for value in values)
    return _publish_bytes(path, payload)


def _publish_npz(path, **arrays):
    """Publish a deterministic NPZ (fixed ZIP metadata and sorted members)."""
    stream = BytesIO()
    with zipfile.ZipFile(
        stream, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6,
    ) as archive:
        for name in sorted(arrays):
            if not isinstance(name, str) or not name or "/" in name or "\\" in name:
                raise ValueError("NPZ member names must be simple nonempty strings")
            array = np.asarray(arrays[name])
            if array.dtype.hasobject:
                raise ValueError("Object arrays are forbidden in graph-DPO artifacts")
            payload = BytesIO()
            np.lib.format.write_array(payload, array, allow_pickle=False)
            member = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            member.compress_type = zipfile.ZIP_DEFLATED
            member.external_attr = 0o100644 << 16
            member.create_system = 3
            archive.writestr(member, payload.getvalue(), compress_type=zipfile.ZIP_DEFLATED,
                             compresslevel=6)
    return _publish_bytes(path, stream.getvalue())


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _receipt(path, *, stage, inputs, outputs, metadata):
    input_hashes = {str(Path(item)): digest(item) for item in inputs}
    output_hashes = {str(Path(item)): digest(item) for item in outputs}
    value = {
        "protocol": RECEIPT_PROTOCOL,
        "stage": stage,
        "input_sha256": input_hashes,
        "output_sha256": output_hashes,
        "metadata": metadata,
    }
    value["receipt_sha256"] = _hash_json(value)
    _publish_json(path, value)
    return value


def verify_receipt(path, *, expected_stage=None):
    value = _read_json(path)
    expected = _hash_json({key: item for key, item in value.items()
                           if key != "receipt_sha256"})
    if (value.get("protocol") != RECEIPT_PROTOCOL
            or value.get("receipt_sha256") != expected
            or (expected_stage is not None and value.get("stage") != expected_stage)):
        raise ValueError("Invalid graph-DPO science-stage receipt")
    for table in ("input_sha256", "output_sha256"):
        values = value.get(table)
        if not isinstance(values, dict) or (table == "output_sha256" and not values):
            raise ValueError("Receipt hash table is missing")
        for filename, expected_hash in values.items():
            if not Path(filename).is_file() or digest(filename) != expected_hash:
                raise ValueError(f"Receipt-bound artifact changed: {filename}")
    return value


def _source_files(config, source_manifest):
    manifest_path = Path(source_manifest).resolve()
    manifest = _read_json(manifest_path)
    if (manifest.get("protocol") != "hh_pinned_sources_v1"
            or manifest.get("source_id") != config["data"]["source_id"]
            or manifest.get("revision") != config["data"]["revision"]):
        raise ValueError("HH source manifest does not match the frozen revision")
    expected = {(subset, split) for subset in config["data"]["subsets"]
                for split in ("train", "test")}
    found, paths, result = set(), set(), []
    for spec in manifest.get("files", []):
        key = spec.get("subset"), spec.get("split")
        if key not in expected or key in found:
            raise ValueError("HH source manifest needs exact subset/split coverage")
        target = (manifest_path.parent / spec.get("path", "")).resolve()
        if (not target.is_relative_to(manifest_path.parent)
                or target in paths or not target.is_file()
                or digest(target) != spec.get("sha256")):
            raise ValueError(f"HH source file changed: {target}")
        found.add(key)
        paths.add(target)
        result.append((spec, target))
    if found != expected:
        raise ValueError("HH source manifest is incomplete")
    return manifest_path, sorted(result, key=lambda item: (
        item[0]["split"], item[0]["subset"], item[0]["path"],
    ))


def _prompt_id(messages):
    return _hash_json(messages)


def _token_count(tokenizer, messages):
    ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
    )
    if not ids:
        raise ValueError("Tokenizer produced an empty prompt")
    return len(ids)


def _scan_prompts(source_files, tokenizer, max_prompt_tokens):
    subsets = sorted({spec["subset"] for spec, _ in source_files})
    by_split = {
        split: {subset: {} for subset in subsets} for split in ("train", "test")
    }
    rejected = {}
    for spec, path in source_files:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            for line_number, text in enumerate(stream, 1):
                if not text.strip():
                    continue
                reason = None
                try:
                    raw = json.loads(text)
                    if not isinstance(raw, dict):
                        raise ValueError("nonmapping_record")
                    messages, _, _ = parse_pair(raw.get("chosen"), raw.get("rejected"))
                    count = _token_count(tokenizer, messages)
                    if count > max_prompt_tokens:
                        raise ValueError("prompt_too_long")
                except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
                    reason = str(error)
                if reason is not None:
                    rejected[reason] = rejected.get(reason, 0) + 1
                    continue
                identity = _prompt_id(messages)
                source = {
                    "subset": spec["subset"], "split": spec["split"],
                    "line": line_number,
                    "raw_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                }
                row = {
                    "id": identity, "messages": messages,
                    "prompt_tokens": count, "source": source,
                }
                table = by_split[spec["split"]][spec["subset"]]
                previous = table.get(identity)
                if previous is None or (source["line"], source["raw_sha256"]) < (
                    previous["source"]["line"], previous["source"]["raw_sha256"],
                ):
                    table[identity] = row
    return by_split, rejected


def _rank(seed, subset, prompt_id):
    material = f"graph-dpo-prompt-v1\0{seed}\0{subset}\0{prompt_id}".encode()
    return hashlib.sha256(material).hexdigest()


def prepare_prompt_pool(config, source_manifest, output_dir, *, tokenizer=None):
    """Select exactly 256 distinct, train-only contexts per HH subset."""
    contract = _contract(config)
    output = Path(output_dir)
    prompts_path = output / "prompts.jsonl"
    manifest_path = output / "manifest.json"
    receipt_path = output / "receipt.json"
    if receipt_path.is_file():
        verify_receipt(receipt_path, expected_stage="prepare_prompts")
        return _read_json(manifest_path)
    source_path, sources = _source_files(contract, source_manifest)
    if tokenizer is None:
        tokenizer = _load_tokenizer(contract)
    pools, rejected = _scan_prompts(
        sources, tokenizer, contract["dpo"]["max_prompt_tokens"],
    )
    train, test = pools["train"], pools["test"]
    test_ids = set().union(*(set(values) for values in test.values()))
    by_subset = {subset: [] for subset in contract["data"]["subsets"]}
    memberships = {}
    for subset, values in train.items():
        for identity in values:
            memberships.setdefault(identity, set()).add(subset)
    cross_subset = {identity for identity, names in memberships.items()
                    if len(names) > 1}
    # Drop ambiguous cross-subset contexts from every stratum instead of
    # assigning them to whichever source happens to sort first.
    for subset, values in train.items():
        by_subset[subset].extend(
            row for identity, row in values.items()
            if identity not in test_ids and identity not in cross_subset
        )
    count = contract["data"]["prompts_per_subset"]
    seed = contract["data"]["split_seed"]
    selected, selected_ids = [], set()
    subset_counts = {}
    for subset in contract["data"]["subsets"]:
        ordered = sorted(
            by_subset[subset], key=lambda row: (_rank(seed, subset, row["id"]), row["id"]),
        )
        choices = [row for row in ordered if row["id"] not in selected_ids][:count]
        if len(choices) != count:
            raise ValueError(f"Need {count} eligible unique prompts for {subset}; found {len(choices)}")
        selected.extend(choices)
        selected_ids.update(row["id"] for row in choices)
        subset_counts[subset] = len(choices)
    if len(selected) != contract["data"]["prompt_count"]:
        raise RuntimeError("Balanced prompt selection count changed")
    selected.sort(key=lambda row: (
        contract["data"]["subsets"].index(row["source"]["subset"]),
        _rank(seed, row["source"]["subset"], row["id"]), row["id"],
    ))
    rows = [{**row, "prompt_index": index} for index, row in enumerate(selected)]
    _publish_jsonl(prompts_path, rows)
    body = {
        "protocol": PROMPT_PROTOCOL,
        "config_sha256": _hash_json(contract),
        "source_manifest_sha256": digest(source_path),
        "prompt_count": len(rows), "subset_counts": subset_counts,
        "selection_seed": seed,
        "selection": "sha256_rank_per_subset_then_global_unique_v1",
        "tokenizer": contract["model"],
        "tokenizer_semantics": tokenizer_fingerprint(tokenizer),
        "training_split_only": True,
        "all_test_contexts_excluded": True,
        "cross_subset_duplicate_contexts_excluded": len(cross_subset),
        "max_prompt_tokens": contract["dpo"]["max_prompt_tokens"],
        "rejected_by_reason": rejected,
        "prompt_ids_sha256": _hash_json([row["id"] for row in rows]),
        "prompts_jsonl_sha256": digest(prompts_path),
    }
    body["prompt_pool_sha256"] = _hash_json(body)
    _publish_json(manifest_path, body)
    _receipt(
        receipt_path, stage="prepare_prompts", inputs=[source_path, *[p for _, p in sources]],
        outputs=[prompts_path, manifest_path], metadata={"prompt_pool_sha256": body["prompt_pool_sha256"]},
    )
    return body


def _runtime_model_contract(config, *, device="cuda", dtype="bfloat16"):
    return {
        "choices": {"sft": {"model": config["model"]["id"],
                              "revision": config["model"]["revision"]}},
        "runtime": {"device": device, "dtype": dtype, "local_files_only": True},
    }


def _load_tokenizer(config):
    from prism.hf import tokenizer
    return tokenizer(_runtime_model_contract(config, device="cpu"))


class HFStartPolicy:
    """Pinned pi_0 generation/feature backend."""

    def __init__(self, config, *, device="cuda", dtype="bfloat16"):
        from prism.hf import load_lm, tokenizer
        runtime = _runtime_model_contract(config, device=device, dtype=dtype)
        self.tokenizer = tokenizer(runtime)
        self.model = load_lm(runtime)

    def prompt_tokens(self, messages, maximum):
        from prism.hf import prompt_ids
        return prompt_ids(self.tokenizer, messages, maximum)

    def generate_and_score(self, prompt_tokens, *, maximum, seed):
        from prism.hf import generate, sequence_stats
        response = generate(
            self.model, self.tokenizer, prompt_tokens, maximum, seed,
            temperature=1.0,
        )
        feature, logp = sequence_stats(
            self.model, prompt_tokens, response, self.tokenizer.eos_token_id,
        )
        return {
            "response_tokens": response,
            "response": self.tokenizer.decode(response, skip_special_tokens=True),
            "feature": feature,
            "sequence_logp": logp,
            "forced_feature_eos": response[-1] != self.tokenizer.eos_token_id,
        }


def rollout_seed(config, prompt_index, candidate_index):
    contract = _contract(config)
    k = contract["candidate_pool"]["candidates_per_prompt"]
    if (type(prompt_index) is not int or not 0 <= prompt_index < contract["data"]["prompt_count"]
            or type(candidate_index) is not int or not 0 <= candidate_index < k):
        raise ValueError("Invalid global prompt/candidate index")
    if (contract["candidate_pool"].get("seed_protocol")
            != "global_prompt_index_times_k_plus_candidate_v1"):
        raise ValueError("Unknown candidate rollout seed protocol")
    return contract["candidate_pool"]["seed"] + prompt_index * k + candidate_index


def rollout_shard(config, prompts_path, prompts_manifest_path, output_dir, *,
                  shard_index, shards=DEFAULT_SHARDS, backend=None):
    contract = _contract(config)
    if (type(shards) is not int or shards != DEFAULT_SHARDS
            or type(shard_index) is not int or not 0 <= shard_index < shards):
        raise ValueError("Production rollout requires shard_index in 0..31")
    prompt_manifest = _read_json(prompts_manifest_path)
    if (prompt_manifest.get("protocol") != PROMPT_PROTOCOL
            or digest(prompts_path) != prompt_manifest.get("prompts_jsonl_sha256")):
        raise ValueError("Prompt pool is missing or changed")
    prompts = _read_rows(prompts_path)
    if len(prompts) != contract["data"]["prompt_count"]:
        raise ValueError("Prompt pool count differs from config")
    indices = list(range(shard_index, len(prompts), shards))
    root = Path(output_dir)
    stem = f"part-{shard_index:05d}-of-{shards:05d}"
    rows_path, arrays_path = root / f"{stem}.jsonl", root / f"{stem}.npz"
    manifest_path, receipt_path = root / f"{stem}.manifest.json", root / f"{stem}.receipt.json"
    if receipt_path.is_file():
        verify_receipt(receipt_path, expected_stage=f"rollout_shard_{shard_index:05d}")
        return _read_json(manifest_path)
    backend = HFStartPolicy(contract) if backend is None else backend
    if (hasattr(backend, "tokenizer")
            and tokenizer_fingerprint(backend.tokenizer)
            != prompt_manifest.get("tokenizer_semantics")):
        raise ValueError("Rollout tokenizer semantics differ from prompt preparation")
    count = contract["candidate_pool"]["candidates_per_prompt"]
    maximum = contract["candidate_pool"]["response_tokens"]
    records, features, logps = [], [], []
    started, generated = time.monotonic(), 0
    for prompt_index in indices:
        prompt = prompts[prompt_index]
        if prompt.get("prompt_index") != prompt_index:
            raise ValueError("Prompt pool order changed")
        tokens = backend.prompt_tokens(prompt["messages"], contract["dpo"]["max_prompt_tokens"])
        local_features, local_logps = [], []
        for candidate_index in range(count):
            seed = rollout_seed(contract, prompt_index, candidate_index)
            result = backend.generate_and_score(tokens, maximum=maximum, seed=seed)
            response_tokens = result["response_tokens"]
            feature = np.asarray(result["feature"], dtype=np.float32)
            logp = float(result["sequence_logp"])
            if (not isinstance(response_tokens, list) or not response_tokens
                    or feature.ndim != 1 or not np.isfinite(feature).all()
                    or not math.isfinite(logp) or logp > 1e-6
                    or not isinstance(result["response"], str)):
                raise ValueError("Rollout backend returned invalid candidate data")
            records.append({
                "prompt_index": prompt_index, "candidate_index": candidate_index,
                "prompt_id": prompt["id"], "messages": prompt["messages"],
                "prompt_tokens": list(tokens), "response_tokens": response_tokens,
                "response": result["response"],
                "forced_feature_eos": bool(result["forced_feature_eos"]),
                "seed": seed,
            })
            local_features.append(feature)
            local_logps.append(logp)
            generated += len(response_tokens)
        features.append(local_features)
        logps.append(local_logps)
    feature_array = np.asarray(features, dtype=np.float32)
    logp_array = np.asarray(logps, dtype=np.float64)
    if (feature_array.ndim != 3 or feature_array.shape[:2] != (len(indices), count)
            or logp_array.shape != (len(indices), count)):
        raise ValueError("Rollout shard arrays have inconsistent feature dimensions")
    _publish_jsonl(rows_path, records)
    _publish_npz(
        arrays_path, prompt_indices=np.asarray(indices, dtype=np.int64),
        features=feature_array, sequence_logps=logp_array,
    )
    manifest = {
        "protocol": ROLLOUT_SHARD_PROTOCOL, "shard_index": shard_index,
        "shards": shards, "prompt_indices": indices, "prompts": len(indices),
        "candidates": len(records), "feature_dimension": feature_array.shape[-1],
        "model": contract["model"], "prompt_pool_sha256": prompt_manifest["prompt_pool_sha256"],
        "tokenizer_semantics": prompt_manifest["tokenizer_semantics"],
        "candidate_contract": contract["candidate_pool"],
        "seed_protocol": ROLLOUT_SEED_PROTOCOL,
        "generated_tokens": generated,
        "elapsed_seconds": time.monotonic() - started,
        "rows_sha256": digest(rows_path), "arrays_sha256": digest(arrays_path),
    }
    manifest["shard_sha256"] = _hash_json(manifest)
    _publish_json(manifest_path, manifest)
    _receipt(
        receipt_path, stage=f"rollout_shard_{shard_index:05d}",
        inputs=[prompts_path, prompts_manifest_path],
        outputs=[rows_path, arrays_path, manifest_path],
        metadata={"shard_sha256": manifest["shard_sha256"]},
    )
    return manifest


def merge_rollout_shards(config, prompts_path, prompts_manifest_path, shard_dir,
                         output_dir, *, shards=DEFAULT_SHARDS):
    contract = _contract(config)
    if type(shards) is not int or shards != DEFAULT_SHARDS:
        raise ValueError("Production merge requires exactly 32 shards")
    output = Path(output_dir)
    rows_path, arrays_path = output / "pool.jsonl", output / "pool.npz"
    manifest_path, receipt_path = output / "manifest.json", output / "receipt.json"
    if receipt_path.is_file():
        verify_receipt(receipt_path, expected_stage="merge_candidate_pool")
        return _read_json(manifest_path)
    prompts = _read_rows(prompts_path)
    prompt_manifest = _read_json(prompts_manifest_path)
    prompt_count = contract["data"]["prompt_count"]
    candidate_count = contract["candidate_pool"]["candidates_per_prompt"]
    feature_array = logp_array = None
    covered = np.zeros(prompt_count, dtype=bool)
    records, inputs, shard_hashes = {}, [prompts_path, prompts_manifest_path], []
    for shard_index in range(shards):
        stem = f"part-{shard_index:05d}-of-{shards:05d}"
        root = Path(shard_dir)
        part_rows, part_arrays = root / f"{stem}.jsonl", root / f"{stem}.npz"
        part_manifest, part_receipt = root / f"{stem}.manifest.json", root / f"{stem}.receipt.json"
        verify_receipt(part_receipt, expected_stage=f"rollout_shard_{shard_index:05d}")
        report = _read_json(part_manifest)
        expected_indices = list(range(shard_index, prompt_count, shards))
        if (report.get("prompt_indices") != expected_indices
                or report.get("prompt_pool_sha256") != prompt_manifest.get("prompt_pool_sha256")):
            raise ValueError("Rollout shard identity changed")
        with np.load(part_arrays, allow_pickle=False) as arrays:
            indices = arrays["prompt_indices"]
            features, logps = arrays["features"], arrays["sequence_logps"]
            if (indices.tolist() != expected_indices or covered[indices].any()
                    or features.shape[:2] != (len(indices), candidate_count)
                    or logps.shape != (len(indices), candidate_count)
                    or not np.isfinite(features).all() or not np.isfinite(logps).all()
                    or np.any(logps > 1e-6)):
                raise ValueError("Invalid rollout shard coverage or arrays")
            if feature_array is None:
                feature_array = np.empty(
                    (prompt_count, candidate_count, features.shape[-1]), dtype=np.float32,
                )
                logp_array = np.empty((prompt_count, candidate_count), dtype=np.float64)
            if features.shape[-1] != feature_array.shape[-1]:
                raise ValueError("Rollout feature dimensions differ across shards")
            feature_array[indices], logp_array[indices] = features, logps
            covered[indices] = True
        part = _read_rows(part_rows)
        expected_keys = [(index, candidate) for index in expected_indices
                         for candidate in range(candidate_count)]
        if [(row["prompt_index"], row["candidate_index"]) for row in part] != expected_keys:
            raise ValueError("Rollout shard rows are missing, repeated, or out of order")
        for row in part:
            prompt = prompts[row["prompt_index"]]
            if row["prompt_id"] != prompt["id"] or row["messages"] != prompt["messages"]:
                raise ValueError("Rollout shard prompt content changed")
            records[row["prompt_index"], row["candidate_index"]] = row
        inputs.extend([part_rows, part_arrays, part_manifest, part_receipt])
        shard_hashes.append(report["shard_sha256"])
    if not covered.all() or len(records) != prompt_count * candidate_count:
        raise ValueError("Candidate pool merge lacks exact coverage")
    merged_rows = [records[index, candidate] for index in range(prompt_count)
                   for candidate in range(candidate_count)]
    _publish_jsonl(rows_path, merged_rows)
    _publish_npz(arrays_path, features=feature_array, sequence_logps=logp_array)
    body = {
        "protocol": POOL_PROTOCOL, "config_sha256": _hash_json(contract),
        "model": contract["model"], "prompt_pool_sha256": prompt_manifest["prompt_pool_sha256"],
        "tokenizer_semantics": prompt_manifest["tokenizer_semantics"],
        "prompts": prompt_count, "candidates_per_prompt": candidate_count,
        "candidate_edges": contract["candidate_pool"]["candidate_edge_count"],
        "feature_dimension": feature_array.shape[-1], "shards": shards,
        "shard_sha256": shard_hashes, "seed_protocol": ROLLOUT_SEED_PROTOCOL,
        "rows_sha256": digest(rows_path), "arrays_sha256": digest(arrays_path),
    }
    body["pool_sha256"] = _hash_json(body)
    _publish_json(manifest_path, body)
    _receipt(
        receipt_path, stage="merge_candidate_pool", inputs=inputs,
        outputs=[rows_path, arrays_path, manifest_path],
        metadata={"pool_sha256": body["pool_sha256"]},
    )
    return body


def _load_pool(config, pool_dir):
    contract = _contract(config)
    root = Path(pool_dir)
    is_continuation = (
        contract.get("protocol") == "hh_fixed_pool_graph_dpo_continuation_v3"
    )
    if is_continuation:
        from .continuation import verify_handoff_pool

        verify_handoff_pool(root, contract)
    else:
        verify_receipt(root / "receipt.json", expected_stage="merge_candidate_pool")
    manifest = _read_json(root / "manifest.json")
    continuation = contract.get("continuation")
    direct_config_match = manifest.get("config_sha256") == _hash_json(contract)
    handoff_config_match = (
        isinstance(continuation, dict)
        and manifest.get("config_sha256")
        == continuation.get("source_config_sha256")
        and manifest.get("pool_sha256") == continuation.get("source_pool_sha256")
    )
    if (
        manifest.get("protocol") != POOL_PROTOCOL
        or not (
            handoff_config_match if is_continuation else direct_config_match
        )
    ):
        raise ValueError("Candidate pool belongs to another config")
    rows = _read_rows(root / "pool.jsonl")
    with np.load(root / "pool.npz", allow_pickle=False) as arrays:
        features = arrays["features"].copy()
        logps = arrays["sequence_logps"].copy()
    expected = (contract["data"]["prompt_count"],
                contract["candidate_pool"]["candidates_per_prompt"])
    if features.shape[:2] != expected or logps.shape != expected:
        raise ValueError("Candidate pool arrays have wrong shape")
    return manifest, rows, features, logps


def _pool_eligibility(config, records, *, pool_dir=None):
    """Load the v3 shared mask, or derive it for the legacy v2 workflow."""
    if config.get("protocol") == "hh_fixed_pool_graph_dpo_continuation_v3":
        if pool_dir is None:
            raise ValueError("Continuation eligibility requires its pool artifact")
        root = Path(pool_dir)
        verify_receipt(
            root / "eligibility.receipt.json", expected_stage="eligibility_prepare",
        )
        report = _read_json(root / "eligible_edges.report.json")
        with np.load(root / "eligible_edges.npz", allow_pickle=False) as arrays:
            eligible = arrays["eligible_edges"].copy()
        prompt_count = config["data"]["prompt_count"]
        candidates = config["candidate_pool"]["candidates_per_prompt"]
        eligible = validate_eligible_mask(
            eligible, prompt_count, candidates, require_connected=True,
        )
        expected = config["eligibility"]
        if (
            report.get("protocol") != expected["protocol"]
            or report.get("pool_sha256")
            != config["continuation"]["source_pool_sha256"]
            or report.get("mask_sha256") != expected["mask_sha256"]
            or report.get("eligible_edges") != expected["eligible_edges"]
            or eligibility_sha256(eligible, prompt_count, candidates)
            != expected["mask_sha256"]
        ):
            raise ValueError("Continuation eligibility artifact changed")
        return eligible, report
    return derive_eligible_edges(
        records,
        config["data"]["prompt_count"],
        config["candidate_pool"]["candidates_per_prompt"],
    )


def _eligibility_receipt_inputs(config, pool_dir):
    if config.get("protocol") == "hh_fixed_pool_graph_dpo_continuation_v3":
        return [Path(pool_dir) / "eligibility.receipt.json"]
    return []


def prepare_eligibility_artifacts(config, pool_dir):
    """Derive and freeze the one v3 eligibility mask consumed by all arms."""
    contract = _contract(config)
    if contract.get("protocol") != "hh_fixed_pool_graph_dpo_continuation_v3":
        raise ValueError("eligibility_prepare is a continuation-v3 stage")
    pool, records, _, _ = _load_pool(contract, pool_dir)
    root = Path(pool_dir)
    arrays_path = root / "eligible_edges.npz"
    report_path = root / "eligible_edges.report.json"
    receipt_path = root / "eligibility.receipt.json"
    if receipt_path.is_file():
        eligible, report = _pool_eligibility(
            contract, records, pool_dir=root,
        )
        del eligible
        return report
    eligible, report = derive_eligible_edges(
        records,
        contract["data"]["prompt_count"],
        contract["candidate_pool"]["candidates_per_prompt"],
    )
    expected = contract["eligibility"]
    if (
        report["protocol"] != expected["protocol"]
        or report["mask_sha256"] != expected["mask_sha256"]
        or report["eligible_edges"] != expected["eligible_edges"]
        or report["ineligible_edges"] != expected["ineligible_edges"]
    ):
        raise ValueError("Derived eligibility differs from the frozen v3 contract")
    _publish_npz(arrays_path, eligible_edges=eligible.astype(np.uint8))
    frozen = {
        **report,
        "pool_sha256": pool["pool_sha256"],
        "npz_sha256": digest(arrays_path),
    }
    frozen["artifact_sha256"] = _hash_json(frozen)
    _publish_json(report_path, frozen)
    _receipt(
        receipt_path, stage="eligibility_prepare",
        inputs=[root / "receipt.json", root / "pool.jsonl"],
        outputs=[arrays_path, report_path],
        metadata={
            "pool_sha256": pool["pool_sha256"],
            "eligibility_mask_sha256": report["mask_sha256"],
        },
    )
    return frozen


def make_warmup_artifacts(config, pool_dir, output_dir):
    contract = _contract(config)
    pool, records, _, _ = _load_pool(contract, pool_dir)
    eligible, eligibility = _pool_eligibility(
        contract, records, pool_dir=pool_dir,
    )
    output = Path(output_dir)
    manifest_path, prompts_path = output / "warmup_manifest.json", output / "prompt_records.jsonl"
    eligibility_path = output / "eligible_edges.npz"
    eligibility_report_path = output / "eligible_edges.report.json"
    receipt_path = output / "receipt.json"
    if receipt_path.is_file():
        verify_receipt(receipt_path, expected_stage="warmup_manifest")
        existing = _read_json(manifest_path)
        if existing.get("eligibility_mask_sha256") != eligibility["mask_sha256"]:
            raise ValueError(
                "Existing warmup predates the eligible-edge contract; use a new "
                "continuation run root instead of replacing it"
            )
        return existing
    selected = sample_uniform_warmup(
        contract["data"]["prompt_count"],
        contract["candidate_pool"]["candidates_per_prompt"],
        seed=contract["methods"]["main_sampling_seed"],
        eligible_mask=eligible,
    )
    body = {
        "protocol": selected["sampling_receipt"]["protocol"],
        "pool_sha256": pool["pool_sha256"],
        "eligibility_protocol": eligibility["protocol"],
        "eligibility_mask_sha256": eligibility["mask_sha256"],
        "edge_indices": selected["edge_indices"].tolist(),
        "edges": selected["edges"].tolist(),
        "sampling_receipt": selected["sampling_receipt"],
    }
    observation_namespace = _hash_json({
        "protocol": "graph_dpo_pilot_observation_namespace_v1",
        "pool_sha256": pool["pool_sha256"],
        "eligibility_mask_sha256": eligibility["mask_sha256"],
        "edge_indices": body["edge_indices"],
    })
    body["observation_namespace_sha256"] = observation_namespace
    body["observation_ids"] = [
        canonical_observation_id(
            pool["pool_sha256"],
            edge,
            phase="pilot",
            namespace_sha256=observation_namespace,
            occurrence_index=index,
        )
        for index, edge in enumerate(body["edges"])
    ]
    body["manifest_sha256"] = _hash_json(body)
    _publish_json(manifest_path, body)
    legacy_eligibility_outputs = []
    if contract.get("protocol") != "hh_fixed_pool_graph_dpo_continuation_v3":
        _publish_npz(eligibility_path, eligible_edges=eligible.astype(np.uint8))
        eligibility = {
            **eligibility,
            "pool_sha256": pool["pool_sha256"],
            "npz_sha256": digest(eligibility_path),
        }
        eligibility["artifact_sha256"] = _hash_json(eligibility)
        _publish_json(eligibility_report_path, eligibility)
        legacy_eligibility_outputs = [eligibility_path, eligibility_report_path]
    grouped = []
    count = contract["candidate_pool"]["candidates_per_prompt"]
    for prompt_index in range(contract["data"]["prompt_count"]):
        group = records[prompt_index * count:(prompt_index + 1) * count]
        if [row["candidate_index"] for row in group] != list(range(count)):
            raise ValueError("Candidate pool order changed")
        grouped.append({
            "prompt_index": prompt_index,
            "conversation": group[0]["messages"],
            "candidate_responses": [
                {"candidate_index": row["candidate_index"], "text": row["response"]}
                for row in group
            ],
        })
    _publish_jsonl(prompts_path, grouped)
    _receipt(
        receipt_path, stage="warmup_manifest",
        inputs=[
            Path(pool_dir) / "receipt.json", Path(pool_dir) / "pool.jsonl",
            *_eligibility_receipt_inputs(contract, pool_dir),
        ],
        outputs=[
            manifest_path,
            prompts_path,
            *legacy_eligibility_outputs,
        ],
        metadata={
            "manifest_sha256": body["manifest_sha256"],
            "eligibility_mask_sha256": eligibility["mask_sha256"],
        },
    )
    return body


class HFWarmupPolicy:
    """Pinned base model plus the exact step-32 PEFT adapter."""

    def __init__(self, config, checkpoint, *, device="cuda", dtype="bfloat16"):
        from peft import PeftModel
        from prism.hf import load_lm, tokenizer
        runtime = _runtime_model_contract(config, device=device, dtype=dtype)
        self.tokenizer = tokenizer(runtime)
        base = load_lm(runtime)
        self.model = PeftModel.from_pretrained(base, str(checkpoint), is_trainable=False).eval()

    def sequence_logp(self, prompt_tokens, response_tokens):
        from prism.hf import sequence_stats
        _, logp = sequence_stats(
            self.model, prompt_tokens, response_tokens, self.tokenizer.eos_token_id,
        )
        return logp


def pilot_forward_shard(config, pool_dir, checkpoint_dir, checkpoint_sha256,
                        output_dir, *, shard_index, shards=DEFAULT_SHARDS,
                        backend=None, checkpoint_validator=None):
    contract = _contract(config)
    if (type(shards) is not int or shards != DEFAULT_SHARDS
            or type(shard_index) is not int or not 0 <= shard_index < shards):
        raise ValueError("Production pilot forward requires shard_index in 0..31")
    if not isinstance(checkpoint_sha256, str) or len(checkpoint_sha256) != 64:
        raise ValueError("A checkpoint tree SHA-256 is required")
    if checkpoint_validator is None:
        from .dpo_train import validate_warmup_checkpoint
        checkpoint_validator = validate_warmup_checkpoint
    observed_checkpoint_sha256 = checkpoint_validator(checkpoint_dir)
    if observed_checkpoint_sha256 != checkpoint_sha256:
        raise ValueError("Warmup checkpoint tree does not match its bound SHA-256")
    checkpoint_files = sorted(
        item for item in Path(checkpoint_dir).rglob("*") if item.is_file()
    )
    if not checkpoint_files:
        raise ValueError("Warmup checkpoint directory is empty")
    pool, records, _, _ = _load_pool(contract, pool_dir)
    root = Path(output_dir)
    stem = f"part-{shard_index:05d}-of-{shards:05d}"
    arrays_path, manifest_path = root / f"{stem}.npz", root / f"{stem}.manifest.json"
    receipt_path = root / f"{stem}.receipt.json"
    if receipt_path.is_file():
        verify_receipt(receipt_path, expected_stage=f"pilot_forward_shard_{shard_index:05d}")
        return _read_json(manifest_path)
    backend = HFWarmupPolicy(contract, checkpoint_dir) if backend is None else backend
    if (hasattr(backend, "tokenizer")
            and tokenizer_fingerprint(backend.tokenizer)
            != pool.get("tokenizer_semantics")):
        raise ValueError("Pilot tokenizer semantics differ from the fixed candidate pool")
    prompt_count = contract["data"]["prompt_count"]
    candidate_count = contract["candidate_pool"]["candidates_per_prompt"]
    indices = list(range(shard_index, prompt_count, shards))
    values = np.empty((len(indices), candidate_count), dtype=np.float64)
    for local, prompt_index in enumerate(indices):
        group = records[prompt_index * candidate_count:(prompt_index + 1) * candidate_count]
        for candidate_index, row in enumerate(group):
            if row["candidate_index"] != candidate_index:
                raise ValueError("Candidate pool order changed")
            value = float(backend.sequence_logp(row["prompt_tokens"], row["response_tokens"]))
            if not math.isfinite(value) or value > 1e-6:
                raise ValueError("Pilot policy returned an invalid sequence log-probability")
            values[local, candidate_index] = value
    _publish_npz(
        arrays_path, prompt_indices=np.asarray(indices, dtype=np.int64),
        pilot_sequence_logps=values,
    )
    report = {
        "protocol": FORWARD_SHARD_PROTOCOL, "shard_index": shard_index,
        "shards": shards, "prompt_indices": indices,
        "pool_sha256": pool["pool_sha256"],
        "checkpoint_tree_sha256": checkpoint_sha256,
        "arrays_sha256": digest(arrays_path),
    }
    report["shard_sha256"] = _hash_json(report)
    _publish_json(manifest_path, report)
    # Bind every resumable checkpoint component (adapter, optimizer, scheduler,
    # Trainer/RNG states) instead of trusting only a caller-supplied digest.
    inputs = [Path(pool_dir) / "receipt.json", *checkpoint_files]
    _receipt(
        receipt_path, stage=f"pilot_forward_shard_{shard_index:05d}", inputs=inputs,
        outputs=[arrays_path, manifest_path], metadata={"shard_sha256": report["shard_sha256"]},
    )
    return report


def merge_pilot_forward_shards(config, pool_dir, shard_dir, output_dir, *,
                               checkpoint_sha256, shards=DEFAULT_SHARDS):
    contract = _contract(config)
    if type(shards) is not int or shards != DEFAULT_SHARDS:
        raise ValueError("Production pilot-forward merge requires 32 shards")
    pool, _, _, _ = _load_pool(contract, pool_dir)
    output = Path(output_dir)
    arrays_path, manifest_path = output / "pool.npz", output / "manifest.json"
    receipt_path = output / "receipt.json"
    if receipt_path.is_file():
        verify_receipt(receipt_path, expected_stage="merge_pilot_forward")
        return _read_json(manifest_path)
    prompt_count = contract["data"]["prompt_count"]
    candidate_count = contract["candidate_pool"]["candidates_per_prompt"]
    combined = np.empty((prompt_count, candidate_count), dtype=np.float64)
    covered = np.zeros(prompt_count, dtype=bool)
    inputs, shard_hashes = [Path(pool_dir) / "receipt.json"], []
    for shard_index in range(shards):
        stem = f"part-{shard_index:05d}-of-{shards:05d}"
        root = Path(shard_dir)
        arrays_path_part = root / f"{stem}.npz"
        manifest_part, receipt_part = root / f"{stem}.manifest.json", root / f"{stem}.receipt.json"
        verify_receipt(receipt_part, expected_stage=f"pilot_forward_shard_{shard_index:05d}")
        report = _read_json(manifest_part)
        expected = list(range(shard_index, prompt_count, shards))
        if (report.get("prompt_indices") != expected
                or report.get("pool_sha256") != pool["pool_sha256"]
                or report.get("checkpoint_tree_sha256") != checkpoint_sha256):
            raise ValueError("Pilot-forward shard identity changed")
        with np.load(arrays_path_part, allow_pickle=False) as arrays:
            indices = arrays["prompt_indices"]
            values = arrays["pilot_sequence_logps"]
            if (indices.tolist() != expected or covered[indices].any()
                    or values.shape != (len(indices), candidate_count)
                    or not np.isfinite(values).all() or np.any(values > 1e-6)):
                raise ValueError("Invalid pilot-forward shard")
            combined[indices] = values
            covered[indices] = True
        inputs.extend([arrays_path_part, manifest_part, receipt_part])
        shard_hashes.append(report["shard_sha256"])
    if not covered.all():
        raise ValueError("Pilot forward merge is incomplete")
    _publish_npz(arrays_path, pilot_sequence_logps=combined)
    report = {
        "protocol": FORWARD_PROTOCOL, "pool_sha256": pool["pool_sha256"],
        "checkpoint_tree_sha256": checkpoint_sha256, "prompts": prompt_count,
        "candidates_per_prompt": candidate_count, "shards": shards,
        "shard_sha256": shard_hashes, "arrays_sha256": digest(arrays_path),
    }
    report["forward_sha256"] = _hash_json(report)
    _publish_json(manifest_path, report)
    _receipt(
        receipt_path, stage="merge_pilot_forward", inputs=inputs,
        outputs=[arrays_path, manifest_path],
        metadata={"forward_sha256": report["forward_sha256"]},
    )
    return report


def _solve_prompt_job(args):
    utilities, beta, prompt_count, max_iter, relative_gap, coverage, eligible = args
    return solve_prompt_graph(
        utilities, beta=beta, prompt_count=prompt_count, max_iter=max_iter,
        relative_gap=relative_gap, coverage_tolerance=coverage,
        eligible_edges=eligible,
    )


def solve_graph_design(config, pool_dir, pilot_forward_dir, output_dir, *, workers=1):
    """Solve only ours' pilot-point local graphs plus square-root allocation."""
    contract = _contract(config)
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    pool, records, _, reference_logps = _load_pool(contract, pool_dir)
    eligible, eligibility = _pool_eligibility(
        contract, records, pool_dir=pool_dir,
    )
    forward_root = Path(pilot_forward_dir)
    verify_receipt(forward_root / "receipt.json", expected_stage="merge_pilot_forward")
    forward_report = _read_json(forward_root / "manifest.json")
    if forward_report.get("pool_sha256") != pool["pool_sha256"]:
        raise ValueError("Pilot forward belongs to another candidate pool")
    with np.load(forward_root / "pool.npz", allow_pickle=False) as arrays:
        pilot_logps = arrays["pilot_sequence_logps"].copy()
    utilities = implicit_dpo_utilities(
        pilot_logps, reference_logps, beta=contract["dpo"]["beta"],
    )
    output = Path(output_dir)
    graph_path = output / "pilot_graph.npz"
    report_path, receipt_path = output / "pilot_graph.report.json", output / "pilot_graph.receipt.json"
    if receipt_path.is_file():
        verify_receipt(receipt_path, expected_stage="solve_graph_design")
        existing = _read_json(report_path)
        if existing.get("eligibility_mask_sha256") != eligibility["mask_sha256"]:
            raise ValueError(
                "Existing graph design predates the eligible-edge contract; "
                "use a new continuation run root"
            )
        return existing
    graph = contract["graph_design"]
    arguments = [(
        row, graph["dpo_beta"], len(utilities), graph["max_iter"],
        graph["relative_gap"], graph["coverage_tolerance"], eligible[index],
    ) for index, row in enumerate(utilities)]
    if workers == 1:
        local = [_solve_prompt_job(value) for value in arguments]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            local = list(executor.map(_solve_prompt_job, arguments, chunksize=8))
    if not all(result["converged"] for result in local):
        failed = [index for index, result in enumerate(local) if not result["converged"]]
        raise RuntimeError(f"Local graph solver failed convergence for prompts {failed[:20]}")
    alpha, graph_objective = allocate_prompt_mass([result["objective"] for result in local])
    conditional = np.vstack([result["conditional_edge_distribution"] for result in local])
    graph_weights = alpha[:, None] * conditional
    _publish_npz(
        graph_path, prompt_distribution=alpha,
        conditional_edge_distributions=conditional,
        global_edge_distribution=graph_weights,
        local_objectives=np.asarray([result["objective"] for result in local]),
        local_fw_gaps=np.asarray([result["fw_gap"] for result in local]),
        local_algebraic_connectivity=np.asarray([
            result["algebraic_connectivity"] for result in local
        ]),
    )
    report = {
        "protocol": DESIGN_PROTOCOL, "method": "pilot_graph",
        "pool_sha256": pool["pool_sha256"],
        "eligibility_mask_sha256": eligibility["mask_sha256"],
        "eligible_edges": eligibility["eligible_edges"],
        "pilot_forward_sha256": forward_report["forward_sha256"],
        "objective": graph_objective, "prompts": len(local),
        "all_converged": True,
        "max_relative_gap": max(
            result["fw_gap"] / max(result["objective"], 1e-15) for result in local
        ),
        "minimum_algebraic_connectivity": min(
            result["algebraic_connectivity"] for result in local
        ),
        "pilot_information_offset": None,
        "npz_sha256": digest(graph_path),
    }
    report["design_sha256"] = _hash_json(report)
    _publish_json(report_path, report)
    _receipt(
        receipt_path, stage="solve_graph_design",
        inputs=[
            Path(pool_dir) / "receipt.json", forward_root / "receipt.json",
            *_eligibility_receipt_inputs(contract, pool_dir),
        ],
        outputs=[graph_path, report_path],
        metadata={"design_sha256": report["design_sha256"]},
    )
    return report


def solve_willma_design(config, pool_dir, output_dir):
    """Solve the direct start-policy WillMa baseline without any pilot input."""
    contract = _contract(config)
    pool, records, features, reference_logps = _load_pool(contract, pool_dir)
    eligible, eligibility = _pool_eligibility(
        contract, records, pool_dir=pool_dir,
    )
    output = Path(output_dir)
    ma_path = output / "han_goyal_ma_v2_global.npz"
    report_path = output / "han_goyal_ma_v2_global.report.json"
    receipt_path = output / "han_goyal_ma_v2_global.receipt.json"
    if receipt_path.is_file():
        verify_receipt(receipt_path, expected_stage="solve_willma_design")
        existing = _read_json(report_path)
        if existing.get("eligibility_mask_sha256") != eligibility["mask_sha256"]:
            raise ValueError(
                "Existing WillMa design predates the eligible-edge contract; "
                "use a new continuation run root"
            )
        return existing
    baseline = contract["han_goyal_ma_v2"]
    projected, preprocessing = standardize_pca(
        features, components=baseline["pca_dimension"],
    )
    proxy = fit_policy_proxy(
        projected, reference_logps, ridge_alpha=baseline["surrogate_ridge_alpha"],
    )
    ma_edges, vectors = complete_edge_design(projected, beta=baseline["dpo_beta"])
    ma = solve_global_design(
        vectors, proxy["information"], design_ridge=baseline["design_ridge"],
        max_iter=baseline["solver_max_iter"],
        relative_gap=baseline["solver_relative_gap"],
        eligible_mask=eligible,
    )
    if ma["relative_dual_gap"] > baseline["solver_relative_gap"]:
        raise RuntimeError(
            "WillMa design did not meet its fresh original-simplex FW-gap certificate"
        )
    _publish_npz(
        ma_path, edges=ma_edges, weights=ma["weights"],
        projected_features=projected.astype(np.float32), theta=proxy["theta"],
        candidate_probabilities=proxy["candidate_probabilities"],
        information=proxy["information"],
    )
    report = {
        "protocol": DESIGN_PROTOCOL, "method": "han_goyal_ma_v2_global",
        "pool_sha256": pool["pool_sha256"],
        "eligibility_mask_sha256": eligibility["mask_sha256"],
        "eligible_edges": eligibility["eligible_edges"],
        "objective": ma["objective"], "initial_objective": ma["initial_objective"],
        "iterations": ma["iterations"], "relative_dual_gap": ma["relative_dual_gap"],
        "solver": ma["solver"], "certificate": ma["certificate"],
        "evaluations": ma["evaluations"],
        "float_positive_support": ma["float_positive_support"],
        "preprocessing": preprocessing,
        "implementation_status": baseline["reproducibility_status"],
        "npz_sha256": digest(ma_path),
    }
    report["design_sha256"] = _hash_json(report)
    _publish_json(report_path, report)
    _receipt(
        receipt_path, stage="solve_willma_design",
        inputs=[
            Path(pool_dir) / "receipt.json",
            *_eligibility_receipt_inputs(contract, pool_dir),
        ], outputs=[ma_path, report_path],
        metadata={"design_sha256": report["design_sha256"]},
    )
    return report


def solve_designs(config, pool_dir, pilot_forward_dir, output_dir, *, workers=1):
    """Convenience wrapper; production schedules the two solvers independently."""
    graph = solve_graph_design(
        config, pool_dir, pilot_forward_dir, output_dir, workers=workers,
    )
    willma = solve_willma_design(config, pool_dir, output_dir)
    return {"pilot_graph": graph, "han_goyal_ma_v2_global": willma}


def sample_main_manifests(config, pool_dir, design_dir, output_dir):
    contract = _contract(config)
    receipt_stage = (
        "sample_main_occurrence_manifests"
        if contract.get("protocol") == "hh_fixed_pool_graph_dpo_continuation_v3"
        else "sample_main_manifests"
    )
    pool, records, _, _ = _load_pool(contract, pool_dir)
    eligible, eligibility = _pool_eligibility(
        contract, records, pool_dir=pool_dir,
    )
    design_root = Path(design_dir)
    verify_receipt(
        design_root / "pilot_graph.receipt.json", expected_stage="solve_graph_design",
    )
    verify_receipt(
        design_root / "han_goyal_ma_v2_global.receipt.json",
        expected_stage="solve_willma_design",
    )
    graph_report = _read_json(design_root / "pilot_graph.report.json")
    ma_report = _read_json(design_root / "han_goyal_ma_v2_global.report.json")
    if (graph_report.get("pool_sha256") != pool["pool_sha256"]
            or ma_report.get("pool_sha256") != pool["pool_sha256"]):
        raise ValueError("Design artifacts belong to another candidate pool")
    if (
        graph_report.get("eligibility_mask_sha256") != eligibility["mask_sha256"]
        or ma_report.get("eligibility_mask_sha256") != eligibility["mask_sha256"]
    ):
        raise ValueError("Design artifacts use another eligible-edge contract")
    with np.load(design_root / "pilot_graph.npz", allow_pickle=False) as arrays:
        graph_weights = arrays["global_edge_distribution"].copy()
    with np.load(design_root / "han_goyal_ma_v2_global.npz", allow_pickle=False) as arrays:
        ma_edges = arrays["edges"].copy()
        ma_weights = arrays["weights"].copy()
    prompt_count = contract["data"]["prompt_count"]
    candidate_count = contract["candidate_pool"]["candidates_per_prompt"]
    uniform_edges, uniform_weights = uniform_global_design(
        prompt_count, candidate_count, eligible
    )
    sizes = {
        "pilot_graph": contract["budget"]["acquisition_preferences"],
        "han_goyal_ma_v2_global": contract["budget"]["direct_preferences"],
        "uniform_global": contract["budget"]["direct_preferences"],
    }
    sampled = sample_three_arms(
        graph_weights, ma_edges, ma_weights, uniform_edges, uniform_weights,
        candidates_per_prompt=candidate_count, sizes_by_method=sizes,
        seed=contract["methods"]["main_sampling_seed"],
        eligible_mask=eligible,
    )
    output = Path(output_dir)
    receipt_path, joint_path = output / "receipt.json", output / "joint_receipt.json"
    if receipt_path.is_file():
        verify_receipt(receipt_path, expected_stage=receipt_stage)
        existing = _read_json(joint_path)
        if existing.get("eligibility_mask_sha256") != eligibility["mask_sha256"]:
            raise ValueError(
                "Existing main manifests predate the eligible-edge contract; "
                "use a new continuation run root"
            )
        return existing
    outputs, arm_hashes, observation_catalog = [], {}, []
    namespace_sha_by_method = {}
    occurrence_index = 0
    for method, arm in sampled["arms"].items():
        path = output / f"{method}.json"
        namespace_sha = _hash_json({
            "protocol": "graph_dpo_main_arm_observation_namespace_v1",
            "pool_sha256": pool["pool_sha256"],
            "joint_sha256": sampled["joint_receipt"]["joint_sha256"],
            "method": method,
            "selected_indices_sha256": arm["sampling_receipt"][
                "selected_indices_sha256"
            ],
        })
        namespace_sha_by_method[method] = namespace_sha
        occurrences = []
        for draw_index, (edge_index, edge) in enumerate(zip(
            arm["edge_indices"].tolist(), arm["edges"].tolist()
        )):
            observation_id = canonical_observation_id(
                pool["pool_sha256"],
                edge,
                phase="main",
                namespace_sha256=namespace_sha,
                occurrence_index=draw_index,
            )
            canonical_id = canonical_edge_id(
                pool["pool_sha256"], edge, phase="main"
            )
            occurrences.append({
                "draw_index": draw_index,
                "occurrence_index": occurrence_index,
                "observation_id": observation_id,
                "canonical_edge_id": canonical_id,
                "edge_index": edge_index,
                "edge": edge,
            })
            observation_catalog.append({
                "observation_id": observation_id,
                "canonical_edge_id": canonical_id,
                "observation_namespace_sha256": namespace_sha,
                "edge": edge,
            })
            occurrence_index += 1
        body = {
            "protocol": SELECTION_PROTOCOL, "method": method,
            "pool_sha256": pool["pool_sha256"],
            "eligibility_mask_sha256": eligibility["mask_sha256"],
            "design_sha256": {
                "pilot_graph": graph_report["design_sha256"],
                "han_goyal_ma_v2_global": ma_report["design_sha256"],
            },
            "edge_indices": arm["edge_indices"].tolist(),
            "edges": arm["edges"].tolist(),
            "observation_namespace_sha256": namespace_sha,
            "occurrences": occurrences,
            "observation_ids": [row["observation_id"] for row in occurrences],
            "sampling_receipt": arm["sampling_receipt"],
        }
        body["manifest_sha256"] = _hash_json(body)
        _publish_json(path, body)
        outputs.append(path)
        arm_hashes[method] = body["manifest_sha256"]
    catalog_path = output / "main_observations.json"
    observation_catalog.sort(key=lambda row: row["observation_id"])
    catalog_body = {
        "protocol": SELECTION_PROTOCOL, "method": "main_occurrences",
        "pool_sha256": pool["pool_sha256"],
        "eligibility_mask_sha256": eligibility["mask_sha256"],
        "observation_namespace_protocol": (
            "graph_dpo_main_arm_observation_namespace_v1"
        ),
        "observation_namespace_sha256_by_method": namespace_sha_by_method,
        "observations": observation_catalog,
        "observation_count": len(observation_catalog),
        "per_method_manifest_sha256": arm_hashes,
        "same_edge_occurrences_share_label": False,
        "method_blind": True,
    }
    catalog_body["manifest_sha256"] = _hash_json(catalog_body)
    _publish_json(catalog_path, catalog_body)
    outputs.append(catalog_path)
    joint = {
        **sampled["joint_receipt"], "pool_sha256": pool["pool_sha256"],
        "eligibility_protocol": eligibility["protocol"],
        "eligibility_mask_sha256": eligibility["mask_sha256"],
        "design_sha256": {
            "pilot_graph": graph_report["design_sha256"],
            "han_goyal_ma_v2_global": ma_report["design_sha256"],
        },
        "manifest_sha256_by_method": arm_hashes,
        "observation_namespace_sha256_by_method": namespace_sha_by_method,
        "main_observation_count": len(observation_catalog),
        "main_observation_manifest_sha256": catalog_body["manifest_sha256"],
    }
    joint["artifact_sha256"] = _hash_json(joint)
    _publish_json(joint_path, joint)
    outputs.append(joint_path)
    _receipt(
        receipt_path, stage=receipt_stage,
        inputs=[
            Path(pool_dir) / "receipt.json", design_root / "pilot_graph.receipt.json",
            design_root / "han_goyal_ma_v2_global.receipt.json",
            *_eligibility_receipt_inputs(contract, pool_dir),
        ],
        outputs=outputs, metadata={"artifact_sha256": joint["artifact_sha256"]},
    )
    return joint


def _dag_receipt_path(plan, stage):
    return Path(plan["run_root"]) / "receipts" / f"{stage}.json"


def _publish_dag_receipt(plan, stage, completed_receipts, *, inputs, outputs):
    from .orchestrator import make_stage_receipt, validate_stage_receipt

    target = _dag_receipt_path(plan, stage)
    if target.is_file():
        value = _read_json(target)
        validate_stage_receipt(
            plan, value, expected_stage=stage,
            completed_receipts=completed_receipts,
        )
        return value
    value = make_stage_receipt(
        plan, stage, completed_receipts,
        input_sha256={str(Path(path)): digest(path) for path in inputs},
        output_sha256={str(Path(path)): digest(path) for path in outputs},
    )
    _publish_json(target, value)
    return value


def _finalize_array_stage(plan, stage, completed_receipts, shard_receipts, *, inputs):
    """Let the last completed array task seal the shared DAG receipt."""
    from filelock import FileLock

    expected = [Path(path) for path in shard_receipts]
    if not all(path.is_file() for path in expected):
        return None
    lock = _dag_receipt_path(plan, stage).with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock)):
        for index, path in enumerate(expected):
            prefix = "rollout_shard" if stage == "candidate_rollout_shards" else "pilot_forward_shard"
            verify_receipt(path, expected_stage=f"{prefix}_{index:05d}")
        return _publish_dag_receipt(
            plan, stage, completed_receipts, inputs=inputs, outputs=expected,
        )


def _api_prompt_records(path):
    result = {}
    for row in _read_rows(path):
        prompt = row.get("prompt_index")
        candidates = row.get("candidate_responses")
        if (type(prompt) is not int or prompt in result
                or not isinstance(row.get("conversation"), list)
                or not isinstance(candidates, list)):
            raise ValueError("Invalid API prompt-record artifact")
        responses = {}
        for candidate in candidates:
            index, text = candidate.get("candidate_index"), candidate.get("text")
            if type(index) is not int or index in responses or not isinstance(text, str):
                raise ValueError("Invalid API candidate response")
            responses[index] = text
        result[prompt] = {
            "conversation": row["conversation"], "candidate_responses": responses,
        }
    return result


MANUAL_LABEL_IMPORT_STAGES = {
    "pilot_label_import": "pilot",
    "main_label_import": "main",
}


def seal_manual_label_import(plan, stage, authorization, *,
                             authorization_token, confirm_plan_sha256,
                             completed_receipts, ledger_path=None):
    """Validate and seal one locally completed API-label import.

    Manual imports are intentionally forbidden to the cluster stage launcher.
    This separate local entry point keeps that safety boundary while applying
    the same plan-bound authorization and dependency checks before publishing
    a DAG receipt.
    """
    from .api_dispatch import (
        import_label_results,
        seal_phase_settlement,
        verify_pilot_settlement_in_shared_ledger,
        verify_plan_api_ledger,
    )
    from .dependency_audit import verify_stage_dependency_outputs
    from .protocol_guard import require_continuation_execution
    from .orchestrator import (
        stage_admission,
        validate_execution_authorization,
        validate_stage_receipt,
    )

    require_continuation_execution(
        plan=plan, operation="manual label import",
    )
    if stage not in MANUAL_LABEL_IMPORT_STAGES:
        raise ValueError(
            "Manual label sealing is limited to pilot_label_import or "
            "main_label_import"
        )
    admission = stage_admission(plan, stage, completed_receipts, execute=False)
    verify_stage_dependency_outputs(plan, stage, completed_receipts)
    already_complete = stage in completed_receipts
    if already_complete:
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
        raise ValueError("Executable graph-DPO plan needs an absolute run_root")
    phase = MANUAL_LABEL_IMPORT_STAGES[stage]
    label_root = root / "labels" / phase
    packet = label_root / "packet.json"
    results = label_root / "results.jsonl"
    ledger = (root / "labels" / "api_budget.sqlite").resolve()
    if ledger_path is not None and Path(ledger_path).resolve() != ledger:
        raise ValueError(
            "Continuation v3 manual import requires the canonical shared ledger"
        )
    verify_plan_api_ledger(plan, ledger)
    if phase == "main":
        verify_pilot_settlement_in_shared_ledger(plan)
    settlement = label_root / "settlement.json"
    labels = label_root / "labels.json"
    seal_phase_settlement(packet, results, ledger, settlement, plan=plan)
    artifact = import_label_results(
        packet, results, settlement, labels, plan=plan, ledger_path=ledger,
    )
    dag = _publish_dag_receipt(
        plan, stage, completed_receipts,
        inputs=[packet, results], outputs=[labels, settlement],
    )
    return {
        "stage": stage,
        "phase": phase,
        "packet_id": artifact["packet_id"],
        "artifact_id": artifact["artifact_id"],
        "label_count": len(artifact["labels"]),
        "labels_path": str(labels),
        "dag_receipt": dag,
        "network_calls_started": False,
        "stage_complete": True,
    }


def execute_science_stage(plan, stage, config, profile, authorization, *,
                          authorization_token, confirm_plan_sha256,
                          completed_receipts, array_index=None):
    """Execute one implemented scientific DAG stage inside the offline container.

    Authorization and dependency admission are checked before a model is
    loaded.  Paid dispatch and all DPO stages intentionally live elsewhere.
    """
    from .api_dispatch import (
        export_label_packet,
        initialize_plan_api_ledger,
        verify_plan_api_ledger,
    )
    from .dependency_audit import verify_stage_dependency_outputs
    from .dpo_train import validate_warmup_checkpoint
    from .orchestrator import stage_admission
    from .protocol_guard import require_continuation_execution

    require_continuation_execution(
        plan=plan, config=config, operation="scientific stage execution",
    )

    admission = stage_admission(
        plan, stage, completed_receipts, execute=True,
        authorization=authorization, authorization_token=authorization_token,
        confirm_plan_sha256=confirm_plan_sha256,
    )
    verify_stage_dependency_outputs(plan, stage, completed_receipts)
    contract = _contract(config)
    root = Path(plan["run_root"])
    if not root.is_absolute():
        raise ValueError("Executable graph-DPO plan needs an absolute run_root")
    prompts = root / "data" / "prompts"
    pool = root / "candidate_pool"
    selection_pilot = root / "selection" / "pilot"
    forward_pilot = root / "forward" / "pilot"
    design = root / "design"
    selection_main = root / "selection" / "main"

    if stage == "prompt_pool_prepare":
        host_source = Path(profile["source_manifest_path"])
        host_cache = Path(profile["hf_cache_dir"])
        try:
            relative = host_source.relative_to(host_cache)
        except ValueError as error:
            raise ValueError("Source manifest must stay inside the bound HF cache") from error
        source_manifest = Path("/hf") / relative
        value = prepare_prompt_pool(contract, source_manifest, prompts)
        internal = prompts / "receipt.json"
        dag = _publish_dag_receipt(
            plan, stage, completed_receipts,
            inputs=[source_manifest], outputs=[internal],
        )
    elif stage == "candidate_rollout_shards":
        if type(array_index) is not int or not 0 <= array_index < DEFAULT_SHARDS:
            raise ValueError("candidate_rollout_shards requires the Slurm array index")
        value = rollout_shard(
            contract, prompts / "prompts.jsonl", prompts / "manifest.json",
            pool / "shards", shard_index=array_index,
        )
        shard_receipts = [
            pool / "shards" / f"part-{index:05d}-of-{DEFAULT_SHARDS:05d}.receipt.json"
            for index in range(DEFAULT_SHARDS)
        ]
        dag = _finalize_array_stage(
            plan, stage, completed_receipts, shard_receipts,
            inputs=[prompts / "receipt.json"],
        )
    elif stage == "candidate_pool_merge":
        value = merge_rollout_shards(
            contract, prompts / "prompts.jsonl", prompts / "manifest.json",
            pool / "shards", pool,
        )
        internal = pool / "receipt.json"
        dag = _publish_dag_receipt(
            plan, stage, completed_receipts,
            inputs=[prompts / "receipt.json"], outputs=[internal],
        )
    elif stage == "eligibility_prepare":
        value = prepare_eligibility_artifacts(contract, pool)
        internal = pool / "eligibility.receipt.json"
        dag = _publish_dag_receipt(
            plan, stage, completed_receipts,
            inputs=[pool / "receipt.json"], outputs=[internal],
        )
    elif stage == "warmup_manifest":
        value = make_warmup_artifacts(contract, pool, selection_pilot)
        internal = selection_pilot / "receipt.json"
        dag = _publish_dag_receipt(
            plan, stage, completed_receipts,
            inputs=[
                pool / "receipt.json",
                *_eligibility_receipt_inputs(contract, pool),
            ], outputs=[internal],
        )
    elif stage == "pilot_label_export":
        verify_receipt(
            selection_pilot / "receipt.json", expected_stage="warmup_manifest",
        )
        manifest = _read_json(selection_pilot / "warmup_manifest.json")
        ledger = initialize_plan_api_ledger(plan)
        ledger_sidecar = Path(ledger["contract"]["sidecar_path"])
        packet = root / "labels" / "pilot" / "packet.json"
        value = export_label_packet(
            packet, pool_sha256=manifest["pool_sha256"], phase="pilot",
            edges=manifest["edges"],
            observation_ids=manifest["observation_ids"],
            prompt_records=_api_prompt_records(selection_pilot / "prompt_records.jsonl"),
        )
        dag = _publish_dag_receipt(
            plan, stage, completed_receipts,
            inputs=[selection_pilot / "receipt.json"],
            outputs=[packet, ledger_sidecar],
        )
    elif stage == "pilot_forward_shards":
        if type(array_index) is not int or not 0 <= array_index < DEFAULT_SHARDS:
            raise ValueError("pilot_forward_shards requires the Slurm array index")
        checkpoint = root / "training" / "ours_warmup" / "checkpoint-32"
        checkpoint_sha = validate_warmup_checkpoint(checkpoint)
        value = pilot_forward_shard(
            contract, pool, checkpoint, checkpoint_sha, forward_pilot / "shards",
            shard_index=array_index,
            # The production executor just computed the full tree hash.  The
            # stage still binds every checkpoint file in its own receipt.
            checkpoint_validator=lambda _: checkpoint_sha,
        )
        shard_receipts = [
            forward_pilot / "shards" / f"part-{index:05d}-of-{DEFAULT_SHARDS:05d}.receipt.json"
            for index in range(DEFAULT_SHARDS)
        ]
        dag = _finalize_array_stage(
            plan, stage, completed_receipts, shard_receipts,
            inputs=[pool / "receipt.json", checkpoint / "trainer_state.json"],
        )
    elif stage == "pilot_forward_merge":
        checkpoint = root / "training" / "ours_warmup" / "checkpoint-32"
        checkpoint_sha = validate_warmup_checkpoint(checkpoint)
        value = merge_pilot_forward_shards(
            contract, pool, forward_pilot / "shards", forward_pilot,
            checkpoint_sha256=checkpoint_sha,
        )
        internal = forward_pilot / "receipt.json"
        dag = _publish_dag_receipt(
            plan, stage, completed_receipts,
            inputs=[pool / "receipt.json", checkpoint / "trainer_state.json"],
            outputs=[internal],
        )
    elif stage == "graph_design_solve":
        value = solve_graph_design(
            contract, pool, forward_pilot, design,
            workers=next(spec["resource"].get("workers", 1)
                         for spec in plan["stages"] if spec["stage"] == stage),
        )
        internal = design / "pilot_graph.receipt.json"
        dag = _publish_dag_receipt(
            plan, stage, completed_receipts,
            inputs=[
                pool / "receipt.json", forward_pilot / "receipt.json",
                *_eligibility_receipt_inputs(contract, pool),
            ],
            outputs=[internal],
        )
    elif stage == "willma_design_solve":
        value = solve_willma_design(contract, pool, design)
        internal = design / "han_goyal_ma_v2_global.receipt.json"
        dag = _publish_dag_receipt(
            plan, stage, completed_receipts,
            inputs=[
                pool / "receipt.json",
                *_eligibility_receipt_inputs(contract, pool),
            ], outputs=[internal],
        )
    elif stage in {"mixed_size_manifests", "main_occurrence_manifests"}:
        value = sample_main_manifests(contract, pool, design, selection_main)
        internal = selection_main / "receipt.json"
        dag = _publish_dag_receipt(
            plan, stage, completed_receipts,
            inputs=[
                pool / "receipt.json", design / "pilot_graph.receipt.json",
                design / "han_goyal_ma_v2_global.receipt.json",
                *_eligibility_receipt_inputs(contract, pool),
            ], outputs=[internal],
        )
    elif stage == "main_label_export":
        verify_receipt(
            selection_main / "receipt.json",
            expected_stage=(
                "sample_main_occurrence_manifests"
                if contract.get("protocol")
                == "hh_fixed_pool_graph_dpo_continuation_v3"
                else "sample_main_manifests"
            ),
        )
        verify_receipt(
            selection_pilot / "receipt.json", expected_stage="warmup_manifest",
        )
        verify_plan_api_ledger(plan)
        manifest = _read_json(selection_main / "main_observations.json")
        warmup_manifest = _read_json(
            selection_pilot / "warmup_manifest.json"
        )
        if manifest.get("pool_sha256") != warmup_manifest.get("pool_sha256"):
            raise ValueError("Pilot and main selections belong to different pools")
        packet = root / "labels" / "main" / "packet.json"
        observations = manifest["observations"]
        value = export_label_packet(
            packet, pool_sha256=manifest["pool_sha256"], phase="main",
            edges=[row["edge"] for row in observations],
            observation_ids=[row["observation_id"] for row in observations],
            prompt_records=_api_prompt_records(selection_pilot / "prompt_records.jsonl"),
        )
        dag = _publish_dag_receipt(
            plan, stage, completed_receipts,
            inputs=[selection_main / "receipt.json", selection_pilot / "prompt_records.jsonl"],
            outputs=[packet],
        )
    else:
        raise NotImplementedError(f"No scientific runtime adapter for {stage}")
    return {
        "admission": admission, "stage": stage, "result": value,
        "dag_receipt": dag,
        "stage_complete": dag is not None,
    }

