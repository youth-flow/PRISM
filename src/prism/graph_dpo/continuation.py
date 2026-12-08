"""Fail-closed import of the archived Graph-DPO candidate pool.

The archived run is never resumed or mutated.  This module verifies its full
preflight-to-candidate-merge evidence chain, byte-copies only the prompt/pool
payloads, and creates a new-run receipt with an explicit provenance bundle.
"""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from prism.io import digest
from prism.v3.artifacts import read_json, write_json

from .config import load_config, validate
from .orchestrator import (
    hash_json,
    make_stage_receipt,
    stage_admission,
    validate_plan,
    validate_stage_receipt,
)


PROTOCOL = "graph_dpo_candidate_pool_handoff_v1"
SCIENCE_RECEIPT_PROTOCOL = "graph_dpo_science_stage_receipt_v1"
HANDOFF_STAGE = "candidate_pool_handoff_import"
SOURCE_CHAIN = (
    "preflight", "prompt_pool_prepare", "candidate_rollout_shards",
    "candidate_pool_merge",
)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _json_bytes(value):
    return (json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ) + "\n").encode("utf-8")


def _json_hash(value):
    return hashlib.sha256(_json_bytes(value).rstrip(b"\n")).hexdigest()


def _publish_bytes(path, payload):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != payload:
            raise FileExistsError(f"Refusing to replace immutable handoff file: {target}")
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


def _copy_immutable(source, destination):
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(f"Archived handoff payload is missing: {source}")
    return _publish_bytes(destination, source.read_bytes())


def _resolved_receipt_path(path, source_profile):
    """Map the archived container source mount back to its host release."""
    raw = Path(path)
    container = Path(source_profile["container_source_dir"])
    try:
        relative = raw.relative_to(container)
    except ValueError:
        return raw
    return Path(source_profile["source_dir"]) / relative


def _verify_hash_table(table, source_profile, *, nonempty=False):
    if not isinstance(table, dict) or (nonempty and not table):
        raise ValueError("Archived receipt hash table is missing")
    for filename, expected in table.items():
        if not isinstance(filename, str) or not _SHA256.fullmatch(str(expected)):
            raise ValueError("Archived receipt hash entry is invalid")
        target = _resolved_receipt_path(filename, source_profile)
        if not target.is_file() or digest(target) != expected:
            raise ValueError(f"Archived receipt-bound file changed: {filename}")


def _verify_science_receipt(path, source_profile, *, expected_stage):
    value = read_json(path)
    expected = _json_hash({key: item for key, item in value.items()
                           if key != "receipt_sha256"})
    if (value.get("protocol") != SCIENCE_RECEIPT_PROTOCOL
            or value.get("stage") != expected_stage
            or value.get("receipt_sha256") != expected):
        raise ValueError(f"Invalid archived science receipt: {expected_stage}")
    _verify_hash_table(value.get("input_sha256"), source_profile)
    _verify_hash_table(value.get("output_sha256"), source_profile, nonempty=True)
    return value


def _verify_release(source_profile, continuation):
    root = Path(source_profile["source_dir"])
    commit = root / ".source.commit"
    manifest = root / ".source.sha256"
    if (source_profile.get("source_commit") != continuation["source_commit"]
            or not commit.is_file()
            or commit.read_text(encoding="utf-8").strip() != continuation["source_commit"]
            or not manifest.is_file()
            or digest(manifest) != continuation["source_manifest_sha256"]
            or source_profile.get("source_manifest_sha256")
               != continuation["source_manifest_sha256"]):
        raise ValueError("Archived immutable source release identity changed")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if match is None:
            raise ValueError("Invalid archived source manifest line")
        target = (root / match.group(2)).resolve()
        if (not target.is_relative_to(root.resolve())
                or not target.is_file() or digest(target) != match.group(1)):
            raise ValueError("Archived source release file changed")


def _control_paths(source_root, profile_filename="profile.json"):
    controls = Path(source_root) / "controls"
    return {
        "plan": controls / "plan.json",
        "config": controls / "experiment.graph-dpo.yaml",
        "profile": controls / profile_filename,
        "authorization": controls / "authorization.json",
    }


def _verify_controls(config, source_root):
    continuation = config["continuation"]
    paths = _control_paths(
        source_root, continuation.get("source_profile_filename", "profile.json"),
    )
    expected_files = {
        "plan": continuation["source_plan_file_sha256"],
        "config": continuation["source_config_file_sha256"],
        "profile": continuation["source_profile_file_sha256"],
        "authorization": continuation["source_authorization_file_sha256"],
    }
    for name, path in paths.items():
        if not path.is_file() or digest(path) != expected_files[name]:
            raise ValueError(f"Archived {name} control changed")
    source_plan = validate_plan(read_json(paths["plan"]))
    source_config = load_config(paths["config"])
    source_profile = read_json(paths["profile"])
    source_authorization = read_json(paths["authorization"])
    profile_expected = hash_json({key: value for key, value in source_profile.items()
                                  if key != "profile_sha256"})
    authorization_expected = hash_json({
        key: value for key, value in source_authorization.items()
        if key != "authorization_sha256"
    })
    source_contract = {key: deepcopy(value) for key, value in source_config.items()
                       if not key.startswith("_")}
    if (source_plan.get("plan_sha256") != continuation["source_plan_sha256"]
            or source_plan.get("config_sha256") != continuation["source_config_sha256"]
            or hash_json(source_contract) != continuation["source_config_sha256"]
            or source_plan.get("experiment_protocol")
               != continuation["source_experiment_protocol"]
            or source_plan.get("run_root") != str(Path(source_root))
            or source_profile.get("profile_sha256") != profile_expected
            or profile_expected != continuation["source_profile_sha256"]
            or source_authorization.get("authorization_sha256") != authorization_expected
            or authorization_expected != continuation["source_authorization_sha256"]
            or source_authorization.get("plan_sha256") != source_plan["plan_sha256"]):
        raise ValueError("Archived plan/config/profile/authorization binding changed")
    _verify_release(source_profile, continuation)
    return paths, source_plan, source_profile, source_authorization


def _verify_source_chain(config, source_root, source_plan, source_profile):
    continuation = config["continuation"]
    receipt_root = Path(source_root) / "receipts"
    completed = {}
    values = {}
    for stage in SOURCE_CHAIN:
        path = receipt_root / f"{stage}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Archived DAG receipt is missing: {stage}")
        value = read_json(path)
        validate_stage_receipt(
            source_plan, value, expected_stage=stage,
            completed_receipts=completed,
        )
        _verify_hash_table(value.get("input_sha256"), source_profile)
        _verify_hash_table(value.get("output_sha256"), source_profile, nonempty=True)
        completed[stage] = value
        values[stage] = value
    terminal = values["candidate_pool_merge"]
    if terminal["receipt_sha256"] != continuation[
            "source_candidate_pool_dag_receipt_sha256"]:
        raise ValueError("Archived candidate-pool DAG receipt changed")
    if digest(receipt_root / "candidate_pool_merge.json") != continuation[
            "source_candidate_pool_dag_receipt_file_sha256"]:
        raise ValueError("Archived candidate-pool DAG receipt file changed")

    prompts = Path(source_root) / "data" / "prompts" / "receipt.json"
    rollout = Path(source_root) / "candidate_pool" / "shards"
    pool_receipt = Path(source_root) / "candidate_pool" / "receipt.json"
    _verify_science_receipt(prompts, source_profile, expected_stage="prepare_prompts")
    for index in range(32):
        _verify_science_receipt(
            rollout / f"part-{index:05d}-of-00032.receipt.json",
            source_profile, expected_stage=f"rollout_shard_{index:05d}",
        )
    pool_internal = _verify_science_receipt(
        pool_receipt, source_profile, expected_stage="merge_candidate_pool",
    )
    if pool_internal["receipt_sha256"] != continuation[
            "source_candidate_pool_internal_receipt_sha256"]:
        raise ValueError("Archived internal pool receipt changed")
    if digest(pool_receipt) != continuation[
            "source_candidate_pool_internal_receipt_file_sha256"]:
        raise ValueError("Archived internal pool receipt file changed")
    manifest = read_json(Path(source_root) / "candidate_pool" / "manifest.json")
    if manifest.get("pool_sha256") != continuation["source_pool_sha256"]:
        raise ValueError("Archived candidate pool identity changed")
    return values, pool_internal, manifest


def _nonoverlapping_roots(source_root, destination_root):
    source = Path(source_root).resolve()
    destination = Path(destination_root).resolve()
    if (source == destination or source in destination.parents
            or destination in source.parents):
        raise ValueError("Archived and continuation run roots must not overlap")
    return source, destination


def materialize_candidate_pool_handoff(config, source_root, destination_root):
    """Verify the archive and byte-copy only the permitted payload set."""
    validate(config)
    if config["protocol"] != "hh_fixed_pool_graph_dpo_continuation_v3":
        raise ValueError("Candidate-pool handoff requires continuation v3")
    source, destination = _nonoverlapping_roots(source_root, destination_root)
    continuation = config["continuation"]
    if str(source).replace("\\", "/") != continuation["source_run_root"]:
        raise ValueError("Handoff source root differs from the frozen config")
    paths, source_plan, source_profile, source_authorization = _verify_controls(
        config, source,
    )
    dag_receipts, internal_receipt, pool_manifest = _verify_source_chain(
        config, source, source_plan, source_profile,
    )

    # A continuation run owns its own receipt.  In particular, never allow a
    # stale/copied prepare_prompts receipt from the archived run to coexist
    # with the handoff payloads and accidentally become the provenance root.
    forbidden = destination / "data" / "prompts" / "receipt.json"
    if forbidden.exists():
        raise FileExistsError(
            f"Continuation destination contains a forbidden old receipt: {forbidden}"
        )

    source_payloads = {
        "candidate_pool/pool.jsonl": source / "candidate_pool" / "pool.jsonl",
        "candidate_pool/pool.npz": source / "candidate_pool" / "pool.npz",
        "candidate_pool/manifest.json": source / "candidate_pool" / "manifest.json",
        "data/prompts/prompts.jsonl": source / "data" / "prompts" / "prompts.jsonl",
        "data/prompts/manifest.json": source / "data" / "prompts" / "manifest.json",
    }
    copied = {}
    for relative, archived in source_payloads.items():
        target = _copy_immutable(archived, destination / relative)
        if digest(target) != digest(archived):
            raise RuntimeError("Byte-exact handoff copy failed")
        copied[str(target)] = digest(target)

    provenance = {
        "protocol": PROTOCOL,
        "source_run_root": str(source).replace("\\", "/"),
        "destination_run_root": str(destination).replace("\\", "/"),
        "source_controls": {name: digest(path) for name, path in paths.items()},
        "source_plan_sha256": source_plan["plan_sha256"],
        "source_profile_sha256": source_profile["profile_sha256"],
        "source_authorization_sha256": source_authorization["authorization_sha256"],
        "source_commit": continuation["source_commit"],
        "source_manifest_sha256": continuation["source_manifest_sha256"],
        "source_dag_receipts": {
            stage: value["receipt_sha256"] for stage, value in dag_receipts.items()
        },
        "source_candidate_pool_internal_receipt_sha256": internal_receipt[
            "receipt_sha256"
        ],
        "source_candidate_pool_dag_receipt_file_sha256": digest(
            source / "receipts" / "candidate_pool_merge.json"
        ),
        "source_candidate_pool_internal_receipt_file_sha256": digest(
            source / "candidate_pool" / "receipt.json"
        ),
        "source_pool_sha256": pool_manifest["pool_sha256"],
        "copied_output_sha256": copied,
        "import_cutoff_stage": "candidate_pool_merge",
        "later_stage_receipts_imported": [],
        "old_root_access": "read_only",
        "copy_mode": "byte_exact_new_run_receipt",
    }
    provenance["provenance_sha256"] = _json_hash(provenance)
    provenance_path = destination / "candidate_pool" / "handoff.provenance.json"
    _publish_bytes(provenance_path, _json_bytes(provenance))

    input_hashes = {
        str(path): digest(path) for path in (
            *paths.values(),
            source / "receipts" / "candidate_pool_merge.json",
            source / "candidate_pool" / "receipt.json",
            *source_payloads.values(),
        )
    }
    output_hashes = {**copied, str(provenance_path): digest(provenance_path)}
    receipt = {
        "protocol": SCIENCE_RECEIPT_PROTOCOL,
        "stage": HANDOFF_STAGE,
        "input_sha256": input_hashes,
        "output_sha256": output_hashes,
        "metadata": {
            "handoff_protocol": PROTOCOL,
            "source_pool_sha256": pool_manifest["pool_sha256"],
            "source_candidate_pool_dag_receipt_sha256": dag_receipts[
                "candidate_pool_merge"
            ]["receipt_sha256"],
            "source_candidate_pool_dag_receipt_file_sha256": digest(
                source / "receipts" / "candidate_pool_merge.json"
            ),
            "source_candidate_pool_internal_receipt_file_sha256": digest(
                source / "candidate_pool" / "receipt.json"
            ),
            "provenance_sha256": provenance["provenance_sha256"],
        },
    }
    receipt["receipt_sha256"] = _json_hash(receipt)
    receipt_path = destination / "candidate_pool" / "receipt.json"
    _publish_bytes(receipt_path, _json_bytes(receipt))
    return {
        "receipt": receipt,
        "receipt_path": str(receipt_path),
        "provenance": provenance,
        "provenance_path": str(provenance_path),
    }


def verify_handoff_pool(pool_dir, config):
    """Verify a copied pool without requiring later jobs to mount the old run."""
    validate(config)
    root = Path(pool_dir).resolve()
    run_root = root.parent
    receipt = read_json(root / "receipt.json")
    expected = _json_hash({key: value for key, value in receipt.items()
                           if key != "receipt_sha256"})
    if (receipt.get("protocol") != SCIENCE_RECEIPT_PROTOCOL
            or receipt.get("stage") != HANDOFF_STAGE
            or receipt.get("receipt_sha256") != expected
            or receipt.get("metadata", {}).get("source_pool_sha256")
               != config["continuation"]["source_pool_sha256"]
            or receipt.get("metadata", {}).get(
                "source_candidate_pool_dag_receipt_sha256"
            ) != config["continuation"]["source_candidate_pool_dag_receipt_sha256"]
            or receipt.get("metadata", {}).get(
                "source_candidate_pool_dag_receipt_file_sha256"
            ) != config["continuation"][
                "source_candidate_pool_dag_receipt_file_sha256"
            ]
            or receipt.get("metadata", {}).get(
                "source_candidate_pool_internal_receipt_file_sha256"
            ) != config["continuation"][
                "source_candidate_pool_internal_receipt_file_sha256"
            ]):
        raise ValueError("Invalid continuation candidate-pool handoff receipt")
    outputs = receipt.get("output_sha256")
    expected_payloads = {
        "candidate_pool/pool.jsonl": root / "pool.jsonl",
        "candidate_pool/pool.npz": root / "pool.npz",
        "candidate_pool/manifest.json": root / "manifest.json",
        "data/prompts/prompts.jsonl": run_root / "data" / "prompts" / "prompts.jsonl",
        "data/prompts/manifest.json": run_root / "data" / "prompts" / "manifest.json",
    }
    provenance_path = root / "handoff.provenance.json"
    expected_output_paths = {
        *(str(path) for path in expected_payloads.values()),
        str(provenance_path),
    }
    if (not isinstance(outputs, dict)
            or set(outputs) != expected_output_paths
            or any(not _SHA256.fullmatch(str(value)) for value in outputs.values())):
        raise ValueError("Handoff receipt copied-output set changed")
    for filename, expected_hash in outputs.items():
        target = Path(filename)
        if (not target.is_absolute() or target.resolve() not in {
                path.resolve() for path in (*expected_payloads.values(), provenance_path)
        } or not target.is_file() or digest(target) != expected_hash):
            raise ValueError(f"Continuation pool output changed: {filename}")
    if (run_root / "data" / "prompts" / "receipt.json").exists():
        raise ValueError("Continuation run must not contain an archived prompt receipt")

    continuation = config["continuation"]
    source = Path(continuation["source_run_root"])
    source_payloads = {
        relative: source / relative for relative in expected_payloads
    }
    paths = _control_paths(source, continuation["source_profile_filename"])
    expected_inputs = {
        str(paths["plan"]): continuation["source_plan_file_sha256"],
        str(paths["config"]): continuation["source_config_file_sha256"],
        str(paths["profile"]): continuation["source_profile_file_sha256"],
        str(paths["authorization"]): continuation[
            "source_authorization_file_sha256"
        ],
        str(source / "receipts" / "candidate_pool_merge.json"): continuation[
            "source_candidate_pool_dag_receipt_file_sha256"
        ],
        str(source / "candidate_pool" / "receipt.json"): continuation[
            "source_candidate_pool_internal_receipt_file_sha256"
        ],
    }
    expected_inputs.update({
        str(source_path): outputs[str(destination)]
        for relative, source_path in source_payloads.items()
        for destination in (expected_payloads[relative],)
    })
    if receipt.get("input_sha256") != expected_inputs:
        raise ValueError("Handoff receipt archived-input binding changed")

    provenance = read_json(provenance_path)
    expected_provenance = _json_hash({
        key: value for key, value in provenance.items()
        if key != "provenance_sha256"
    })
    source_dag_receipts = provenance.get("source_dag_receipts")
    if (provenance.get("provenance_sha256") != expected_provenance
            or receipt.get("metadata", {}).get("provenance_sha256")
               != expected_provenance
            or provenance.get("protocol") != PROTOCOL
            or provenance.get("source_run_root")
               != continuation["source_run_root"]
            or provenance.get("destination_run_root")
               != str(run_root).replace("\\", "/")
            or provenance.get("source_controls") != {
                name: expected_inputs[str(path)] for name, path in paths.items()
            }
            or provenance.get("source_plan_sha256")
               != continuation["source_plan_sha256"]
            or provenance.get("source_profile_sha256")
               != continuation["source_profile_sha256"]
            or provenance.get("source_authorization_sha256")
               != continuation["source_authorization_sha256"]
            or provenance.get("source_commit") != continuation["source_commit"]
            or provenance.get("source_manifest_sha256")
               != continuation["source_manifest_sha256"]
            or not isinstance(source_dag_receipts, dict)
            or set(source_dag_receipts) != set(SOURCE_CHAIN)
            or source_dag_receipts.get("candidate_pool_merge")
               != continuation["source_candidate_pool_dag_receipt_sha256"]
            or provenance.get("source_candidate_pool_internal_receipt_sha256")
               != continuation["source_candidate_pool_internal_receipt_sha256"]
            or provenance.get("source_candidate_pool_dag_receipt_file_sha256")
               != continuation["source_candidate_pool_dag_receipt_file_sha256"]
            or provenance.get(
                "source_candidate_pool_internal_receipt_file_sha256"
            ) != continuation[
                "source_candidate_pool_internal_receipt_file_sha256"
            ]
            or provenance.get("source_pool_sha256")
               != continuation["source_pool_sha256"]
            or provenance.get("copied_output_sha256") != {
                str(path): outputs[str(path)] for path in expected_payloads.values()
            }
            or provenance.get("import_cutoff_stage") != "candidate_pool_merge"
            or provenance.get("later_stage_receipts_imported") != []
            or provenance.get("old_root_access") != "read_only"
            or provenance.get("copy_mode") != "byte_exact_new_run_receipt"):
        raise ValueError("Continuation handoff provenance changed")
    manifest = read_json(root / "manifest.json")
    if manifest.get("pool_sha256") != continuation["source_pool_sha256"]:
        raise ValueError("Continuation candidate-pool identity changed")
    return receipt


def execute_candidate_pool_handoff(
    plan, config, authorization, *, authorization_token,
    confirm_plan_sha256, completed_receipts,
):
    """Execute the new-run handoff stage after normal plan authorization."""
    from .protocol_guard import require_continuation_execution

    require_continuation_execution(
        plan=plan, config=config, operation="candidate-pool handoff",
    )
    admission = stage_admission(
        plan, HANDOFF_STAGE, completed_receipts, execute=True,
        authorization=authorization, authorization_token=authorization_token,
        confirm_plan_sha256=confirm_plan_sha256,
    )
    from .dependency_audit import verify_stage_dependency_outputs

    verify_stage_dependency_outputs(plan, HANDOFF_STAGE, completed_receipts)
    result = materialize_candidate_pool_handoff(
        config, config["continuation"]["source_run_root"], plan["run_root"],
    )
    receipt = make_stage_receipt(
        plan, HANDOFF_STAGE, completed_receipts,
        input_sha256={
            str(Path(config["continuation"]["source_run_root"])
                / "receipts" / "candidate_pool_merge.json"):
                config["continuation"]["source_candidate_pool_dag_receipt_sha256"],
        },
        output_sha256={result["receipt_path"]: digest(result["receipt_path"])},
    )
    dag_path = Path(plan["run_root"]) / "receipts" / f"{HANDOFF_STAGE}.json"
    write_json(dag_path, receipt)
    return {
        "admission": admission,
        "handoff": result,
        "dag_receipt": receipt,
        "dag_receipt_path": str(dag_path),
    }
