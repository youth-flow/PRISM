from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from prism.graph_dpo import evaluation_runtime as evaluation
from prism.graph_dpo.config import load_config, validate
from prism.graph_dpo.cli import main
from prism.graph_dpo.continuation import (
    HANDOFF_STAGE,
    SCIENCE_RECEIPT_PROTOCOL,
    verify_handoff_pool,
)
from prism.graph_dpo.evaluation_runtime import IFEVAL_INPUT_SHA256
from prism.graph_dpo.orchestrator import (
    build_plan,
    make_stage_receipt,
    make_execution_authorization,
    validate_plan,
)
from prism.graph_dpo.saltcity import make_profile, stage_command
from prism.io import digest


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiment.graph-dpo-continuation-v3.yaml"
ARCHIVE_CONTROLS = (
    ROOT / "local" / "graph-dpo-assets" / "run-controls"
    / "graph-dpo-20261208-9a5c06a"
)


def _hash_json(value):
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _synthetic_handoff(run_root, config, *, source_manifest_sha256=None):
    """Create a downstream-only handoff fixture; the archived root is absent."""
    run_root = Path(run_root).resolve()
    pool = run_root / "candidate_pool"
    prompts = run_root / "data" / "prompts"
    pool.mkdir(parents=True)
    prompts.mkdir(parents=True)
    (pool / "pool.jsonl").write_bytes(b"{}\n")
    (pool / "pool.npz").write_bytes(b"npz")
    (pool / "manifest.json").write_text(json.dumps({
        "pool_sha256": config["continuation"]["source_pool_sha256"],
    }), encoding="utf-8")
    (prompts / "prompts.jsonl").write_bytes(b"{}\n")
    prompt_manifest = {
        "prompts_jsonl_sha256": digest(prompts / "prompts.jsonl"),
    }
    if source_manifest_sha256 is not None:
        prompt_manifest["source_manifest_sha256"] = source_manifest_sha256
    (prompts / "manifest.json").write_text(
        json.dumps(prompt_manifest), encoding="utf-8",
    )

    payloads = {
        "candidate_pool/pool.jsonl": pool / "pool.jsonl",
        "candidate_pool/pool.npz": pool / "pool.npz",
        "candidate_pool/manifest.json": pool / "manifest.json",
        "data/prompts/prompts.jsonl": prompts / "prompts.jsonl",
        "data/prompts/manifest.json": prompts / "manifest.json",
    }
    continuation = config["continuation"]
    copied = {str(path): digest(path) for path in payloads.values()}
    source_dag = {stage: character * 64 for stage, character in zip(
        ("preflight", "prompt_pool_prepare", "candidate_rollout_shards",
         "candidate_pool_merge"),
        "1234",
    )}
    source_dag["candidate_pool_merge"] = continuation[
        "source_candidate_pool_dag_receipt_sha256"
    ]
    provenance = {
        "protocol": "graph_dpo_candidate_pool_handoff_v1",
        "source_run_root": continuation["source_run_root"],
        "destination_run_root": str(run_root).replace("\\", "/"),
        "source_controls": {
            "plan": continuation["source_plan_file_sha256"],
            "config": continuation["source_config_file_sha256"],
            "profile": continuation["source_profile_file_sha256"],
            "authorization": continuation["source_authorization_file_sha256"],
        },
        "source_plan_sha256": continuation["source_plan_sha256"],
        "source_profile_sha256": continuation["source_profile_sha256"],
        "source_authorization_sha256": continuation[
            "source_authorization_sha256"
        ],
        "source_commit": continuation["source_commit"],
        "source_manifest_sha256": continuation["source_manifest_sha256"],
        "source_dag_receipts": source_dag,
        "source_candidate_pool_internal_receipt_sha256": continuation[
            "source_candidate_pool_internal_receipt_sha256"
        ],
        "source_candidate_pool_dag_receipt_file_sha256": continuation[
            "source_candidate_pool_dag_receipt_file_sha256"
        ],
        "source_candidate_pool_internal_receipt_file_sha256": continuation[
            "source_candidate_pool_internal_receipt_file_sha256"
        ],
        "source_pool_sha256": continuation["source_pool_sha256"],
        "copied_output_sha256": copied,
        "import_cutoff_stage": "candidate_pool_merge",
        "later_stage_receipts_imported": [],
        "old_root_access": "read_only",
        "copy_mode": "byte_exact_new_run_receipt",
    }
    provenance["provenance_sha256"] = _hash_json(provenance)
    provenance_path = pool / "handoff.provenance.json"
    provenance_path.write_text(
        json.dumps(provenance, sort_keys=True) + "\n", encoding="utf-8",
    )

    source = Path(continuation["source_run_root"])
    controls = source / "controls"
    inputs = {
        str(controls / "plan.json"): continuation["source_plan_file_sha256"],
        str(controls / "experiment.graph-dpo.yaml"): continuation[
            "source_config_file_sha256"
        ],
        str(controls / "profile.json"): continuation[
            "source_profile_file_sha256"
        ],
        str(controls / "authorization.json"): continuation[
            "source_authorization_file_sha256"
        ],
        str(source / "receipts" / "candidate_pool_merge.json"): continuation[
            "source_candidate_pool_dag_receipt_file_sha256"
        ],
        str(source / "candidate_pool" / "receipt.json"): continuation[
            "source_candidate_pool_internal_receipt_file_sha256"
        ],
    }
    inputs.update({
        str(source / relative): copied[str(destination)]
        for relative, destination in payloads.items()
    })
    outputs = {**copied, str(provenance_path): digest(provenance_path)}
    receipt = {
        "protocol": SCIENCE_RECEIPT_PROTOCOL,
        "stage": HANDOFF_STAGE,
        "input_sha256": inputs,
        "output_sha256": outputs,
        "metadata": {
            "source_pool_sha256": continuation["source_pool_sha256"],
            "source_candidate_pool_dag_receipt_sha256": continuation[
                "source_candidate_pool_dag_receipt_sha256"
            ],
            "source_candidate_pool_dag_receipt_file_sha256": continuation[
                "source_candidate_pool_dag_receipt_file_sha256"
            ],
            "source_candidate_pool_internal_receipt_file_sha256": continuation[
                "source_candidate_pool_internal_receipt_file_sha256"
            ],
            "provenance_sha256": provenance["provenance_sha256"],
        },
    }
    receipt["receipt_sha256"] = _hash_json(receipt)
    (pool / "receipt.json").write_text(
        json.dumps(receipt, sort_keys=True) + "\n", encoding="utf-8",
    )
    return pool


def test_committed_continuation_contract_pins_real_archive_and_occurrences():
    config = load_config(CONFIG)
    assert config["protocol"] == "hh_fixed_pool_graph_dpo_continuation_v3"
    assert config["eligibility"]["eligible_edges"] == 15331
    assert config["eligibility"]["mask_sha256"] == (
        "b0196cb00df5693cf16bea4530bf7883d708108a93723e3d820011d1a1470063"
    )
    assert config["budget"]["main_sampling_replacement"] is True
    assert config["budget"]["main_occurrences"] == 26624
    assert config["budget"]["independent_label_observations"] == 27648
    assert config["labels"]["max_attempts"] == 2
    assert config["labels"]["worst_case_usd"] < config["labels"]["usd_soft_stop"]
    assert config["han_goyal_ma_v2"]["solver"] == "normalized_nonnegative_lbfgsb"
    continuation = config["continuation"]
    assert continuation["source_candidate_pool_dag_receipt_sha256"] == (
        "9445726cb1c584d0256df882b786836adba46a8c5f27fb6653a664e68a3e0231"
    )
    assert continuation["source_candidate_pool_dag_receipt_file_sha256"] == (
        "2e55a4db1248b762cd7ce3fa44ceafa6cdd150eef85becb8f570c66d408ad9f2"
    )
    assert continuation["source_candidate_pool_internal_receipt_sha256"] == (
        "575d0972581e1f3ff5f21e2b3c34982787ad5f9f6bdccb73443656f0d1ba6493"
    )
    assert continuation[
        "source_candidate_pool_internal_receipt_file_sha256"
    ] == "bccdae82c1ea5f3346ebe65451983e1762df2646266de7c1c8cc508e6e061855"
    assert (
        continuation["source_candidate_pool_dag_receipt_sha256"]
        != continuation["source_candidate_pool_dag_receipt_file_sha256"]
    )
    assert (
        continuation["source_candidate_pool_internal_receipt_sha256"]
        != continuation["source_candidate_pool_internal_receipt_file_sha256"]
    )
    if ARCHIVE_CONTROLS.is_dir():
        assert digest(ARCHIVE_CONTROLS / "plan.json") == continuation[
            "source_plan_file_sha256"
        ]
        assert digest(ARCHIVE_CONTROLS / "experiment.graph-dpo.yaml") == continuation[
            "source_config_file_sha256"
        ]
        assert digest(ARCHIVE_CONTROLS / "authorization.json") == continuation[
            "source_authorization_file_sha256"
        ]
        assert digest(ARCHIVE_CONTROLS / "profile.r2.json") == continuation[
            "source_profile_file_sha256"
        ]


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("budget", "main_sampling_replacement", False),
        ("eligibility", "eligible_edges", 15332),
        ("labels", "max_attempts", 3),
        ("continuation", "import_cutoff_stage", "warmup_manifest"),
        ("continuation", "source_plan_sha256", "0" * 64),
    ],
)
def test_continuation_contract_rejects_semantic_drift(section, key, value):
    config = load_config(CONFIG)
    config = {name: deepcopy(item) for name, item in config.items()
              if not name.startswith("_")}
    config[section][key] = value
    with pytest.raises(ValueError):
        validate(config)


def test_continuation_plan_has_no_rollout_path_and_explicit_handoff():
    plan = build_plan(load_config(CONFIG), run_root="/storage/prism/graph-v3")
    assert validate_plan(plan) is plan
    assert plan["execution"]["protocol_mode"] == "continuation_v3_active"
    assert plan["execution"]["stage_execution_supported"] is True
    stages = {spec["stage"]: spec for spec in plan["stages"]}
    assert plan["topological_order"][:3] == [
        "preflight_new", "candidate_pool_handoff_import", "eligibility_prepare",
    ]
    assert not ({
        "prompt_pool_prepare", "candidate_rollout_shards", "candidate_pool_merge",
    } & set(stages))
    assert stages["candidate_pool_handoff_import"]["dependencies"] == ["preflight_new"]
    assert stages["eligibility_prepare"]["dependencies"] == [
        "candidate_pool_handoff_import"
    ]
    assert stages["warmup_manifest"]["dependencies"] == ["eligibility_prepare"]
    assert stages["willma_design_solve"]["dependencies"] == ["eligibility_prepare"]
    assert stages["main_occurrence_manifests"]["dependencies"] == [
        "eligibility_prepare", "graph_design_solve", "willma_design_solve",
    ]
    assert stages["dpo_ours_warmup"]["dependencies"] == [
        "warmup_manifest", "pilot_label_import",
    ]
    assert stages["dpo_ours_continuation"]["dependencies"] == [
        "dpo_ours_warmup", "main_occurrence_manifests", "main_label_import",
    ]
    for name in ("dpo_willma_direct", "dpo_uniform_direct"):
        assert stages[name]["dependencies"] == [
            "main_occurrence_manifests", "main_label_import",
        ]
    assert "mixed_size_manifests" not in stages
    assert plan["continuation"]["rollout_stages_present"] is False
    assert plan["dimensions"]["independent_label_observations"] == 27648
    assert any(
        output["path"].endswith("candidate_pool/handoff.provenance.json")
        for output in stages["candidate_pool_handoff_import"]["outputs"]
    )
    for name in ("pilot_label_import", "main_label_import"):
        assert any(output["path"].endswith("settlement.json")
                   for output in stages[name]["outputs"])
    assert stages["main_label_import"]["dependencies"] == [
        "main_label_export", "pilot_label_import",
    ]


def test_downstream_handoff_verification_needs_only_new_root(tmp_path):
    config = load_config(CONFIG)
    pool = _synthetic_handoff(tmp_path, config)
    assert verify_handoff_pool(pool, config)["stage"] == HANDOFF_STAGE
    (pool / "pool.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="output changed"):
        verify_handoff_pool(pool, config)


@pytest.mark.parametrize("receipt_kind", ["dag", "internal"])
def test_downstream_handoff_rejects_logical_id_in_physical_hash_table(
        tmp_path, receipt_kind):
    config = load_config(CONFIG)
    pool = _synthetic_handoff(tmp_path, config)
    continuation = config["continuation"]
    source = Path(continuation["source_run_root"])
    if receipt_kind == "dag":
        path = source / "receipts" / "candidate_pool_merge.json"
        logical = continuation["source_candidate_pool_dag_receipt_sha256"]
    else:
        path = source / "candidate_pool" / "receipt.json"
        logical = continuation["source_candidate_pool_internal_receipt_sha256"]
    receipt_path = pool / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["input_sha256"][str(path)] = logical
    receipt["receipt_sha256"] = _hash_json({
        key: value for key, value in receipt.items()
        if key != "receipt_sha256"
    })
    receipt_path.write_text(
        json.dumps(receipt, sort_keys=True) + "\n", encoding="utf-8",
    )
    with pytest.raises(ValueError, match="archived-input binding changed"):
        verify_handoff_pool(pool, config)


@pytest.mark.parametrize("tamper", [None, "prompts.jsonl", "manifest.json"])
def test_v3_evaluation_prompt_prepare_uses_handoff_provenance(tmp_path, tamper):
    config = load_config(CONFIG)
    run_root = tmp_path / "run"
    source_manifest = tmp_path / "hh-source.json"
    source_manifest.write_text("{}\n", encoding="utf-8")
    pool = _synthetic_handoff(
        run_root, config, source_manifest_sha256=digest(source_manifest),
    )
    plan = build_plan(config, run_root=str(run_root))
    preflight_output = run_root / "contracts" / "preflight.json"
    preflight_output.parent.mkdir(parents=True)
    preflight_output.write_text("{}\n", encoding="utf-8")
    completed = {
        "preflight_new": make_stage_receipt(
            plan, "preflight_new", {}, input_sha256={},
            output_sha256={str(preflight_output): digest(preflight_output)},
        ),
    }
    handoff_receipt = pool / "receipt.json"
    handoff_dag = make_stage_receipt(
        plan, HANDOFF_STAGE, completed,
        input_sha256={str(preflight_output): digest(preflight_output)},
        output_sha256={str(handoff_receipt): digest(handoff_receipt)},
    )
    completed[HANDOFF_STAGE] = handoff_dag
    dag_path = run_root / "receipts" / f"{HANDOFF_STAGE}.json"
    dag_path.parent.mkdir(parents=True)
    dag_path.write_text(json.dumps(handoff_dag), encoding="utf-8")
    assert evaluation.evaluation_dag(config)["stages"][0]["depends_on"] == [
        HANDOFF_STAGE
    ]

    if tamper is not None:
        target = run_root / "data" / "prompts" / tamper
        target.write_bytes(target.read_bytes() + b"changed")
        with pytest.raises(ValueError, match="output changed"):
            evaluation._verify_training_prompt_provenance(
                plan, completed, source_manifest, config,
            )
    else:
        bound = evaluation._verify_training_prompt_provenance(
            plan, completed, source_manifest, config,
        )
        assert bound["internal_receipt"] == handoff_receipt
        assert bound["prompts"] == run_root / "data" / "prompts" / "prompts.jsonl"


def test_saltcity_mounts_archive_read_only_only_for_handoff():
    config = load_config(CONFIG)
    plan = build_plan(config, run_root="/storage/prism/graph-v3")
    authorization = make_execution_authorization(
        plan, stages=plan["topological_order"], scopes=["cluster_commands"],
        authority_note="User explicitly authorized the new graph continuation",
        nonce="continuation-test-0001",
    )
    profile = make_profile(
        account="research", gpu_partition="gpu_a800",
        cpu_partition="q_amd_share", gpu_gres_base="gpu:a800",
        source_dir="/storage/prism/releases/" + "a" * 40,
        container_source_dir="/opt/prism", run_dir="/storage/prism/graph-v3",
        logs_dir="/storage/prism/graph-v3/logs",
        job_work_dir="/storage/prism/jobs", hf_cache_dir="/storage/prism/hf",
        source_manifest_path="/storage/prism/hf/graph-dpo/source.manifest.json",
        ifeval_input_path="/storage/prism/hf/ifeval/input.jsonl",
        ifeval_official_source_path="/storage/prism/hf/ifeval/source",
        ifeval_nltk_data_path="/storage/prism/hf/ifeval/nltk_data",
        ifeval_assets_manifest_path="/storage/prism/hf/ifeval/assets.manifest.json",
        runtime_cache_dir="/storage/prism/apptainer-cache",
        image_path="/storage/prism/images/runtime.sif", image_sha256="c" * 64,
        plan_path="/storage/prism/graph-v3/plan.json",
        profile_path="/storage/prism/graph-v3/profile.json",
        authorization_path="/storage/prism/graph-v3/authorization.json",
        config_path="/storage/prism/graph-v3/experiment.yaml",
        container_runtime_kind="singularity",
        container_runtime_executable="/usr/local/bin/singularity",
        container_python="python", container_torchrun="torchrun",
        bash_executable="/usr/bin/bash", sha256sum_executable="/usr/bin/sha256sum",
        sbatch_executable="/usr/bin/sbatch", source_commit="a" * 40,
        source_manifest_sha256="b" * 64,
        ifeval_input_sha256=IFEVAL_INPUT_SHA256,
        ifeval_assets_manifest_sha256="d" * 64,
        expected_gpu_model="A800",
        continuation_source_run_dir=config["continuation"]["source_run_root"],
        continuation_source_release_dir=(
            "/online1/yangyanxin/yangyanxin/prism-graph-dpo/work/releases/"
            + config["continuation"]["source_commit"] + "-r2"
        ),
    )
    token = authorization["authorization_sha256"]
    command = stage_command(
        plan, "candidate_pool_handoff_import", profile, authorization,
        token=token, confirm_plan_sha256=plan["plan_sha256"],
    )
    assert command["submittable"] is True
    assert all(bind.endswith(":ro") for bind in command["container"][
        "continuation_source_binds"
    ])
    wrapper = command["host_wrapper_argv"][-1]
    assert config["continuation"]["source_run_root"] + ":ro" in wrapper
    warmup = stage_command(
        plan, "warmup_manifest", profile, authorization,
        token=token, confirm_plan_sha256=plan["plan_sha256"],
    )
    assert "continuation_source_binds" not in warmup["container"]
    assert config["continuation"]["source_run_root"] + ":ro" not in (
        warmup["host_wrapper_argv"][-1]
    )


def test_generic_label_export_cannot_invent_occurrence_ids(tmp_path):
    with pytest.raises(SystemExit) as error:
        main([
            "label-export", "--pool-sha256", "a" * 64, "--phase", "main",
            "--edges-json", str(tmp_path / "edges.json"),
            "--prompt-records-json", str(tmp_path / "prompts.json"),
            "--packet", str(tmp_path / "packet.json"),
        ])
    assert error.value.code == 2


def test_generic_label_import_requires_phase_settlement(tmp_path):
    with pytest.raises(SystemExit) as error:
        main([
            "label-import", "--packet", str(tmp_path / "packet.json"),
            "--results", str(tmp_path / "results.jsonl"),
            "--output", str(tmp_path / "labels.json"),
        ])
    assert error.value.code == 2


def test_paid_label_authorization_cannot_be_written_inside_repository(tmp_path):
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    with pytest.raises(SystemExit) as error:
        main([
            "label-authorize", "--plan", str(tmp_path / "missing-plan.json"),
            "--phase", "pilot", "--receipts-dir", str(receipts),
            "--authority-note", "Explicitly authorize the reviewed paid phase",
            "--nonce", "paid-auth-test-0001", "--output",
            str(ROOT / "paid-api-authorization.must-not-exist.json"),
        ])
    assert error.value.code == 2
    assert not (ROOT / "paid-api-authorization.must-not-exist.json").exists()
