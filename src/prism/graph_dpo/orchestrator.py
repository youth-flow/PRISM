"""Plan-only orchestration contract for the fixed-pool graph-DPO study.

This module deliberately contains no model, CUDA, scheduler, or network
runtime.  It turns the frozen experiment configuration into a deterministic
stage DAG, records the Saltcity resource/launcher shape, and defines
hash-bound completion receipts for future executors.  In particular, a stage
being *ready* only means that its declared dependencies are complete; it is
never authorization to submit a job or call a paid API.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

from .config import validate


DAG_PROTOCOL = "graph_dpo_stage_dag_v1"
RECEIPT_PROTOCOL = "graph_dpo_stage_receipt_v1"
AUTHORIZATION_PROTOCOL = "graph_dpo_execution_authorization_v1"
DEFAULT_SHARDS = 32
DEFAULT_ARRAY_PARALLELISM = 8
DPO_STAGES = (
    "dpo_ours_warmup",
    "dpo_ours_continuation",
    "dpo_willma_direct",
    "dpo_uniform_direct",
)
EVALUATION_RUNS = (
    "pi0",
    "pilot_graph",
    "han_goyal_ma_v2_global",
    "uniform_global",
)
_NAME = re.compile(r"[a-z0-9][a-z0-9_]*\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
AUTHORIZATION_SCOPES = (
    "cluster_commands", "cluster_submit", "stage_execute",
)


def hash_json(value):
    """Return a stable SHA-256 for a JSON-compatible value."""
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _config_contract(config):
    return {key: deepcopy(value) for key, value in config.items()
            if not key.startswith("_")}


def _file(path, *, content):
    return {
        "kind": "file", "path": path, "content": content,
        "sha256_required": True, "overwrite": False,
    }


def _tree(path, *, content):
    return {
        "kind": "tree", "path": path, "content": content,
        "tree_sha256_required": True, "overwrite": False,
    }


def _shard_set(path, shards, suffix, *, content):
    return {
        "kind": "shard_set", "path_pattern": path,
        "suffix": suffix, "count": shards, "content": content,
        "per_shard_sha256_required": True, "coverage": "exactly_once",
        "overwrite": False,
    }


def _cpu(*, cpus, memory_gib, hours, workers=1):
    return {
        "class": "cpu", "saltcity_profile": "v3_cpu_compatible",
        "nodes": 1, "ntasks": 1, "cpus_per_task": cpus,
        "memory_gib": memory_gib, "time_hours": hours,
        "workers": workers, "gpus": 0,
        "launcher": {"kind": "python_module", "module": "prism.graph_dpo"},
    }


def _manual_import():
    return {
        "class": "manual_offline_import", "nodes": 0, "ntasks": 0,
        "cpus_per_task": 0, "memory_gib": 0, "gpus": 0,
        "launcher": {"kind": "none", "network": False},
    }


def _gpu_array(*, shards, parallelism, hours, purpose):
    return {
        "class": "gpu_array", "saltcity_profile": "v3_single_gpu_array",
        "nodes_per_task": 1, "ntasks_per_task": 1,
        "gpus_per_task": 1, "cpus_per_task": 8,
        "memory_gib_per_task": 64, "time_hours_per_task": hours,
        "array": {
            "first": 0, "last": shards - 1,
            "count": shards, "max_parallel": parallelism,
            "slurm_expression": f"0-{shards - 1}%{parallelism}",
            "shard_index_source": "SLURM_ARRAY_TASK_ID",
        },
        "launcher": {
            "kind": "python_module", "module": "prism.graph_dpo",
            "one_process_per_gpu": True,
        },
        "purpose": purpose,
    }


def _torchrun(*, hours):
    return {
        "class": "gpu_distributed", "saltcity_profile": "v3_four_gpu_single_node",
        "nodes": 1, "ntasks": 1, "gpus": 4, "gpus_per_node": 4,
        "cpus_per_task": 32, "memory_gib": 256, "time_hours": hours,
        "launcher": {
            "kind": "torchrun", "standalone": True,
            "nproc_per_node": 4, "world_size": 4, "backend": "nccl",
            "argv_prefix": ["torchrun", "--standalone", "--nproc_per_node=4"],
            "module": "prism.graph_dpo",
        },
    }


def _add(stages, stage, *, phase, dependencies, resource, outputs,
         purpose, action="compute", run=None, external_gate=None,
         executor_status="adapter_missing", available_components=()):
    if not _NAME.fullmatch(stage):
        raise ValueError(f"Invalid graph-DPO stage name: {stage}")
    value = {
        "stage": stage, "phase": phase, "dependencies": list(dependencies),
        "action": action, "purpose": purpose, "resource": resource,
        "outputs": outputs,
        "executor": {
            "status": executor_status,
            "entrypoint": "python -m prism.graph_dpo stage",
            "available_components": list(available_components),
        },
        "execution_authorized_by_plan": False,
    }
    if run is not None:
        value["run"] = run
    if external_gate is not None:
        value["external_gate"] = external_gate
    value["contract_sha256"] = hash_json(value)
    stages.append(value)


def _build_standard_plan(config, *, run_root="results/graph-dpo-v2",
                         shards=DEFAULT_SHARDS,
                         array_parallelism=DEFAULT_ARRAY_PARALLELISM):
    """Build the deterministic production DAG without touching the filesystem."""
    validate(config)
    if type(shards) is not int or shards != DEFAULT_SHARDS:
        raise ValueError("The production graph-DPO plan freezes exactly 32 shards")
    if (type(array_parallelism) is not int or array_parallelism < 1
            or array_parallelism > DEFAULT_ARRAY_PARALLELISM):
        raise ValueError("array_parallelism must be an integer in [1,8]")
    if not isinstance(run_root, (str, Path)) or not str(run_root).strip():
        raise ValueError("run_root must be a nonempty path")

    contract = _config_contract(config)
    prompt_count = contract["data"]["prompt_count"]
    if prompt_count % shards:
        raise ValueError("Prompt count must divide evenly across frozen shards")
    root = Path(run_root).as_posix().rstrip("/")
    stages = []

    _add(
        stages, "preflight", phase="contract", dependencies=(),
        resource=_cpu(cpus=4, memory_gib=6, hours=1),
        outputs=[_file(f"{root}/contracts/preflight.json",
                       content="config, source revisions, environment and capacity audit")],
        purpose="Validate only; download, model load, API access and submission are forbidden.",
        action="validate",
        executor_status="available",
        available_components=("config_validation", "plan_hash_validation", "receipt_sealing"),
    )
    _add(
        stages, "prompt_pool_prepare", phase="candidate_pool",
        dependencies=("preflight",),
        resource=_cpu(cpus=8, memory_gib=12, hours=4),
        outputs=[
            _file(f"{root}/data/prompts/prompts.jsonl",
                  content="1024 label-blind HH train contexts, 256 per subset"),
            _file(f"{root}/data/prompts/manifest.json",
                  content="source hashes, tokenizer gate, exclusions and exact prompt IDs"),
        ],
        purpose="Prepare the balanced train-only prompt pool from pinned offline HH sources.",
        executor_status="available",
        available_components=("hh_label_blind_parser", "balanced_sha256_rank", "immutable_receipt"),
    )
    _add(
        stages, "candidate_rollout_shards", phase="candidate_pool",
        dependencies=("prompt_pool_prepare",),
        resource=_gpu_array(shards=shards, parallelism=array_parallelism,
                            hours=12, purpose="reference-policy fixed-pool rollout"),
        outputs=[_shard_set(
            f"{root}/candidate_pool/shards/part-{{index:05d}}-of-{shards:05d}",
            shards, ".jsonl", content="32 prompts x 6 candidates from pinned pi_0")],
        purpose="Generate the candidate pool once from pi_0 in 32 disjoint prompt shards.",
        executor_status="available",
        available_components=("pinned_pi0_rollout", "pi0_feature_and_logp", "array_receipt_fanin"),
    )
    _add(
        stages, "candidate_pool_merge", phase="candidate_pool",
        dependencies=("candidate_rollout_shards",),
        resource=_cpu(cpus=8, memory_gib=12, hours=4),
        outputs=[
            _file(f"{root}/candidate_pool/pool.jsonl",
                  content="prompt-major fixed candidate pool"),
            _file(f"{root}/candidate_pool/manifest.json",
                  content="coverage, shard hashes, model revision and decoding contract"),
        ],
        purpose="Verify exact prompt coverage, canonical order and immutable shard hashes.",
        action="fan_in",
        executor_status="available",
        available_components=("exact_shard_coverage", "pi0_forward_reuse", "immutable_pool"),
    )
    _add(
        stages, "warmup_manifest", phase="pilot",
        dependencies=("candidate_pool_merge",),
        resource=_cpu(cpus=4, memory_gib=6, hours=1),
        outputs=[_file(f"{root}/selection/pilot/warmup_manifest.json",
                       content="one uniform edge per prompt, n1=1024, returned to pool")],
        purpose="Freeze the domain-separated per-prompt uniform warmup selection.",
        executor_status="available",
        available_components=("uniform_per_prompt_gumbel", "api_prompt_records"),
    )
    _add(
        stages, "pilot_label_export", phase="pilot",
        dependencies=("warmup_manifest",),
        resource=_cpu(cpus=4, memory_gib=6, hours=1),
        outputs=[
            _file(f"{root}/labels/pilot/packet.json",
                  content="immutable method-blind AB/BA packet without credentials"),
        ],
        purpose="Export offline pilot label requests; this stage performs no network calls.",
        action="offline_export",
        executor_status="available",
        available_components=("immutable_api_packet_export", "no_network"),
    )
    _add(
        stages, "pilot_label_import", phase="pilot",
        dependencies=("pilot_label_export",), resource=_manual_import(),
        outputs=[
            _file(f"{root}/labels/pilot/labels.json",
                  content="validated binary pilot labels and source response hashes"),
        ],
        purpose="Validate externally obtained responses; never dispatch from the cluster.",
        action="offline_import",
        external_gate="rotated key, separately run local dispatcher, and complete response bundle",
        executor_status="available",
        available_components=("complete_result_validation", "binary_label_import", "manual_receipt_sealing"),
    )
    _add(
        stages, "dpo_ours_warmup", phase="training",
        dependencies=("warmup_manifest", "pilot_label_import"),
        resource=_torchrun(hours=8),
        outputs=[
            _tree(f"{root}/training/ours_warmup/checkpoint-32",
                  content="resumable LoRA, optimizer, scheduler, RNG and Trainer state"),
            _file(f"{root}/training/ours_warmup/training_receipt.json",
                  content="1024 examples x 2 exposures, optimizer steps [0,32)")],
        purpose="Train only the adaptive warmup and preserve the full resumable step-32 state.",
        run="ours_warmup",
        executor_status="available",
        available_components=(
            "immutable_trl_dataset", "offline_pi0_and_reference",
            "lora_dpo_torchrun", "full_step32_checkpoint",
        ),
    )
    _add(
        stages, "pilot_forward_shards", phase="adaptive_design",
        dependencies=("candidate_pool_merge", "dpo_ours_warmup"),
        resource=_gpu_array(shards=shards, parallelism=array_parallelism,
                            hours=8, purpose="pilot policy forward"),
        outputs=[_shard_set(
            f"{root}/forward/pilot/shards/part-{{index:05d}}-of-{shards:05d}",
            shards, ".npz", content="pilot sequence log-probabilities over fixed candidates")],
        purpose="Forward the fixed candidate pool through the step-32 pilot policy.",
        executor_status="available",
        available_components=("checkpoint_tree_verification", "pilot_sequence_logp", "array_receipt_fanin"),
    )
    _add(
        stages, "pilot_forward_merge", phase="adaptive_design",
        dependencies=("pilot_forward_shards",),
        resource=_cpu(cpus=8, memory_gib=16, hours=4),
        outputs=[
            _file(f"{root}/forward/pilot/pool.npz",
                  content="M x k pilot sequence log-probabilities"),
            _file(f"{root}/forward/pilot/manifest.json",
                  content="shape, order, dtype and checkpoint-hash audit"),
        ],
        purpose="Merge and validate all pilot forward shards.", action="fan_in",
        executor_status="available",
        available_components=("exact_shard_coverage", "checkpoint_hash_binding"),
    )
    _add(
        stages, "graph_design_solve", phase="adaptive_design",
        dependencies=("candidate_pool_merge", "pilot_forward_merge"),
        resource=_cpu(cpus=32, memory_gib=48, hours=12, workers=32),
        outputs=[
            _file(f"{root}/design/pilot_graph.npz",
                  content="1024 local graph designs and square-root prompt allocation"),
            _file(f"{root}/design/pilot_graph.report.json",
                  content="coverage, convergence and objective audit"),
        ],
        purpose="Solve independent prompt graph subproblems, then apply the global square-root allocation.",
        executor_status="available",
        available_components=("parallel_local_graph_fw", "sqrt_prompt_allocation"),
    )
    _add(
        stages, "willma_design_solve", phase="direct_design",
        dependencies=("candidate_pool_merge",),
        resource=_cpu(cpus=32, memory_gib=48, hours=12, workers=1),
        outputs=[
            _file(f"{root}/design/han_goyal_ma_v2_global.npz",
                  content="standardized PCA/loglinear global edge distribution"),
            _file(f"{root}/design/han_goyal_ma_v2_global.report.json",
                  content="preprocessing and Frank-Wolfe convergence audit"),
        ],
        purpose="Fit and solve the direct WillMa loglinear/PCA design from pi_0 only.",
        executor_status="available",
        available_components=("pca_loglinear_proxy", "global_frank_wolfe"),
    )
    _add(
        stages, "mixed_size_manifests", phase="main_selection",
        dependencies=("candidate_pool_merge", "graph_design_solve", "willma_design_solve"),
        resource=_cpu(cpus=8, memory_gib=12, hours=2),
        outputs=[
            _file(f"{root}/selection/main/joint_receipt.json",
                  content="shared edge-keyed Gumbels and per-arm selection hashes"),
            _file(f"{root}/selection/main/pilot_graph.json",
                  content="n2=8192 adaptive manifest"),
            _file(f"{root}/selection/main/han_goyal_ma_v2_global.json",
                  content="N=9216 WillMa direct manifest"),
            _file(f"{root}/selection/main/uniform_global.json",
                  content="N=9216 uniform direct manifest"),
        ],
        purpose="Freeze the mixed-size common-Gumbel sample without excluding warmup edges.",
        executor_status="available",
        available_components=("mixed_size_common_gumbel", "main_union_deduplication"),
    )
    _add(
        stages, "main_label_export", phase="main_labels",
        dependencies=("warmup_manifest", "mixed_size_manifests"),
        resource=_cpu(cpus=8, memory_gib=12, hours=2),
        outputs=[
            _file(f"{root}/labels/main/packet.json",
                  content="deduplicated immutable method-blind main-union packet"),
        ],
        purpose="Export the deduplicated main label union; this stage performs no network calls.",
        action="offline_export",
        executor_status="available",
        available_components=("immutable_api_packet_export", "cross_arm_union", "no_network"),
    )
    _add(
        stages, "main_label_import", phase="main_labels",
        dependencies=("main_label_export", "pilot_label_import"),
        resource=_manual_import(),
        outputs=[
            _file(f"{root}/labels/main/labels.json",
                  content="validated shared main labels, union coverage and adjudication audit"),
        ],
        purpose="Import externally obtained main responses without any cluster credential.",
        action="offline_import",
        external_gate="rotated key, separately run local dispatcher, and complete response bundle",
        executor_status="available",
        available_components=("complete_result_validation", "shared_label_import", "manual_receipt_sealing"),
    )
    _add(
        stages, "dpo_ours_continuation", phase="training",
        dependencies=(
            "dpo_ours_warmup", "mixed_size_manifests", "main_label_import",
        ),
        resource=_torchrun(hours=24),
        outputs=[
            _tree(f"{root}/training/pilot_graph/final_adapter",
                  content="final pilot_graph LoRA adapter"),
            _file(f"{root}/training/pilot_graph/training_receipt.json",
                  content="8192 examples x 2 exposures, resumed optimizer steps [32,288)")],
        purpose="Resume the exact warmup optimizer/scheduler/RNG state and train n2 only.",
        run="ours_continuation",
        executor_status="available",
        available_components=(
            "immutable_trl_dataset", "full_checkpoint_resume",
            "optimizer_scheduler_rng_continuation", "final_lora_adapter",
        ),
    )
    _add(
        stages, "dpo_willma_direct", phase="training",
        dependencies=("mixed_size_manifests", "main_label_import"),
        resource=_torchrun(hours=24),
        outputs=[
            _tree(f"{root}/training/han_goyal_ma_v2_global/final_adapter",
                  content="final WillMa-direct LoRA adapter"),
            _file(f"{root}/training/han_goyal_ma_v2_global/training_receipt.json",
                  content="9216 examples x 2 exposures, optimizer steps [0,288)")],
        purpose="Train the WillMa baseline directly from pi_0 with a fresh adapter.",
        run="han_goyal_ma_v2_global",
        executor_status="available",
        available_components=(
            "immutable_trl_dataset", "offline_pi0_and_reference",
            "fresh_lora_dpo_torchrun", "final_lora_adapter",
        ),
    )
    _add(
        stages, "dpo_uniform_direct", phase="training",
        dependencies=("mixed_size_manifests", "main_label_import"),
        resource=_torchrun(hours=24),
        outputs=[
            _tree(f"{root}/training/uniform_global/final_adapter",
                  content="final uniform-direct LoRA adapter"),
            _file(f"{root}/training/uniform_global/training_receipt.json",
                  content="9216 examples x 2 exposures, optimizer steps [0,288)")],
        purpose="Train the uniform baseline directly from pi_0 with a fresh adapter.",
        run="uniform_global",
        executor_status="available",
        available_components=(
            "immutable_trl_dataset", "offline_pi0_and_reference",
            "fresh_lora_dpo_torchrun", "final_lora_adapter",
        ),
    )
    training_dependency = {
        "pilot_graph": "dpo_ours_continuation",
        "han_goyal_ma_v2_global": "dpo_willma_direct",
        "uniform_global": "dpo_uniform_direct",
    }
    _add(
        stages, "evaluation_prompt_prepare", phase="evaluation",
        dependencies=("prompt_pool_prepare",),
        resource=_cpu(cpus=8, memory_gib=12, hours=4),
        outputs=[
            _file(f"{root}/evaluation/prompts/prompts.jsonl",
                  content="500 held-out HH-test prompts, 125 per subset"),
            _file(f"{root}/evaluation/prompts/manifest.json",
                  content="train-disjoint prompt provenance and immutable hashes"),
        ],
        purpose="Freeze the held-out HH evaluation pool disjoint from the training graph.",
        executor_status="available",
        available_components=(
            "hh_test_balanced_selection", "train_prompt_disjointness",
            "immutable_evaluation_prompt_receipt",
        ),
    )

    evaluation_merges = []
    for run in EVALUATION_RUNS:
        generate = f"evaluation_generate_{run}"
        merge = f"evaluation_merge_{run}"
        dependencies = ["evaluation_prompt_prepare"]
        if run != "pi0":
            dependencies.append(training_dependency[run])
        _add(
            stages, generate, phase="evaluation",
            dependencies=tuple(dependencies),
            resource=_gpu_array(shards=shards, parallelism=array_parallelism,
                                hours=12, purpose=f"HH and IFEval generation for {run}"),
            outputs=[
                _shard_set(
                    f"{root}/evaluation/hh/{run}/shards/part-{{index:05d}}-of-{shards:05d}",
                    shards, ".jsonl",
                    content="500 HH responses with KL/token audit values"),
                _shard_set(
                    f"{root}/evaluation/ifeval/{run}/shards/part-{{index:05d}}-of-{shards:05d}",
                    shards, ".jsonl",
                    content="541 official IFEval responses"),
            ],
            purpose=(
                f"Generate coupled 500-HH and official 541-IFEval suites for {run} "
                "in 32 shards."
            ),
            run=run,
            executor_status="available",
            available_components=(
                "offline_base_adapter_load", "shared_generation_seeds",
                "sequence_kl_audit", "official_ifeval_generation",
            ),
        )
        _add(
            stages, merge, phase="evaluation", dependencies=(generate,),
            resource=_cpu(cpus=8, memory_gib=16, hours=4),
            outputs=[
                _file(f"{root}/evaluation/hh/{run}/metrics.json",
                      content="sequence KL, tokens, EOS and truncation metrics"),
                _file(f"{root}/evaluation/ifeval/{run}/metrics.json",
                      content="four official IFEval metrics"),
            ],
            purpose=f"Merge {run} shards and compute hash-bound offline metrics.",
            action="fan_in", run=run,
            executor_status="available",
            available_components=(
                "exact_shard_coverage", "sequence_kl_merge",
                "pinned_official_ifeval_checker",
            ),
        )
        evaluation_merges.append(merge)

    _add(
        stages, "evaluation_judge_export", phase="evaluation",
        dependencies=tuple(evaluation_merges),
        resource=_cpu(cpus=4, memory_gib=6, hours=2),
        outputs=[_file(f"{root}/evaluation/judge/packet.json",
                       content="500 prompts x 5 comparisons x AB/BA blind packet")],
        purpose="Export evaluation judge requests only; the training-label budget is not reused.",
        action="offline_export",
        executor_status="available",
        available_components=("blind_ab_ba_packet", "no_network"),
    )
    _add(
        stages, "evaluation_judge_import", phase="evaluation",
        dependencies=("evaluation_judge_export",), resource=_manual_import(),
        outputs=[_file(f"{root}/evaluation/judge/results.import.json",
                       content="validated canonical AB/BA win rates and uncertainty")],
        purpose="Import evaluation judgments produced under a separate explicit budget.",
        action="offline_import",
        external_gate="separately authorized evaluation-judge execution and complete response bundle",
        executor_status="available",
        available_components=(
            "separate_budget_authorization_gate", "local_judge_import",
            "manual_receipt_sealing",
        ),
    )
    _add(
        stages, "evaluation_offline_aggregate", phase="evaluation",
        dependencies=tuple(evaluation_merges),
        resource=_cpu(cpus=8, memory_gib=12, hours=4),
        outputs=[_file(f"{root}/evaluation/summaries/offline/results.json",
                       content="four-policy offline table with Judge marked pending")],
        purpose="Aggregate KL, tokens and IFEval without requiring paid Judge work.",
        executor_status="available",
        available_components=("offline_advisor_table", "csv_export"),
    )
    _add(
        stages, "evaluation_final_aggregate", phase="evaluation",
        dependencies=(*evaluation_merges, "evaluation_judge_import"),
        resource=_cpu(cpus=8, memory_gib=12, hours=4),
        outputs=[_file(f"{root}/evaluation/summaries/final/results.json",
                       content="hash-bound four-policy final evaluation table")],
        purpose="Aggregate offline metrics and separately budgeted blind win rates.",
        executor_status="available",
        available_components=("final_advisor_table", "csv_export"),
    )

    plan = {
        "protocol": DAG_PROTOCOL,
        "experiment_protocol": contract["protocol"],
        "config_sha256": hash_json(contract),
        "run_root": root,
        "execution": {
            "mode": "dry_run_default",
            "protocol_mode": "legacy_v2_audit_only",
            "stage_execution_supported": False,
            "base_config_mode": contract["execution"]["mode"],
            "activation_overlay_supported": True,
            "command_generation_supported": True,
            "cluster_submit_adapter_supported": True,
            "scientific_stage_executors_complete": True,
            "authorization_protocol": AUTHORIZATION_PROTOCOL,
            "required_authorization_scopes": list(AUTHORIZATION_SCOPES),
            "allow_training_without_authorization": False,
            "allow_paid_api_calls": False,
            "jobs_submitted": False, "network_calls_started": False,
            "models_loaded": False, "gpus_touched": False,
            "activation_blocker": contract["execution"]["activation_blocker"],
        },
        "dimensions": {
            "prompts": prompt_count,
            "candidates_per_prompt": contract["candidate_pool"]["candidates_per_prompt"],
            "candidate_edges": contract["candidate_pool"]["candidate_edge_count"],
            "shards": shards, "prompts_per_shard": prompt_count // shards,
            "pilot_preferences": contract["budget"]["pilot_preferences"],
            "adaptive_main_preferences": contract["budget"]["acquisition_preferences"],
            "direct_preferences_per_arm": contract["budget"]["direct_preferences"],
        },
        "fairness": {
            "labels_per_arm": contract["budget"]["total_preferences"],
            "epochs_per_example": contract["dpo"]["common_schedule"]["epochs_per_example"],
            "optimizer_steps_per_arm": contract["dpo"]["common_schedule"]["total_optimizer_steps_per_arm"],
            "adaptive_step_intervals": [[0, 32], [32, 288]],
            "direct_step_interval": [0, 288],
        },
        "dpo_stages": list(DPO_STAGES),
        "evaluation_runs": list(EVALUATION_RUNS),
        "runtime_coverage": {
            "implemented": [value["stage"] for value in stages
                            if value["executor"]["status"] == "available"],
            "missing_adapters": [value["stage"] for value in stages
                                 if value["executor"]["status"] != "available"],
        },
        "stages": stages,
    }
    plan["topological_order"] = topological_order(plan)
    plan["plan_sha256"] = hash_json(plan)
    return plan


def _legacy_template(config):
    """Return the v2-shaped template used only to build common stage specs."""
    value = _config_contract(config)
    value["schema_version"] = 2
    value["protocol"] = "hh_fixed_pool_graph_dpo_v2"
    value.pop("eligibility", None)
    value.pop("continuation", None)
    budget = value["budget"]
    budget.pop("main_occurrences", None)
    budget.pop("independent_label_observations", None)
    budget.pop("main_same_random_numbers_across_methods", None)
    budget.update(
        main_sampling_replacement=False,
        main_same_gumbel_keys_across_methods=True,
        main_joint_sampling_protocol="graph_dpo_mixed_size_common_gumbel_v2",
    )
    value["uniform_design"] = {
        "distribution": "global_uniform_all_edges",
        "edge_probability": 1 / 15360,
        "sample_size": 9216,
        "sampling": "weighted_without_replacement_gumbel_v1",
        "same_gumbel_keys_as_other_methods": True,
    }
    baseline = value["han_goyal_ma_v2"]
    baseline.pop("solver_acceptance", None)
    baseline.update(
        solver="frank_wolfe", solver_initialization="uniform",
        solver_step_rule="open_loop_with_monotone_backtracking",
        solver_max_iter=1000,
        sampling="weighted_without_replacement_gumbel_v1",
    )
    labels = value["labels"]
    labels.pop("main_occurrence_deduplicate", None)
    for key in (
        "observation_protocol", "phase_settlement_evidence_required",
        "shared_budget_ledger", "worst_case_billed_attempts", "worst_case_usd",
    ):
        labels.pop(key, None)
    labels.update(
        main_cross_arm_same_edge="shared_label",
        main_union_deduplicate=True,
        third_adjudication_order="method_blind_edge_id_hash",
        conservative_max_input_tokens=3584,
        max_output_tokens=512,
        max_attempts=3,
    )
    return value


def _replace_dependencies(stages, mapping, removed):
    """Rename DAG nodes and reject any unhandled dependency on removed work."""
    for spec in stages:
        spec["stage"] = mapping.get(spec["stage"], spec["stage"])
        rewritten = []
        for dependency in spec["dependencies"]:
            if dependency in removed:
                raise ValueError(
                    f"Continuation dependency was not explicitly replaced: {dependency}"
                )
            rewritten.append(mapping.get(dependency, dependency))
        spec["dependencies"] = rewritten


def _build_continuation_plan(config, *, run_root, shards, array_parallelism):
    """Build v3 from common stage resources without exposing rollout stages."""
    contract = _config_contract(config)
    template = _build_standard_plan(
        _legacy_template(contract), run_root=run_root, shards=shards,
        array_parallelism=array_parallelism,
    )
    root = Path(run_root).as_posix().rstrip("/")
    removed = {"prompt_pool_prepare", "candidate_rollout_shards", "candidate_pool_merge"}
    stages = [deepcopy(spec) for spec in template["stages"]
              if spec["stage"] not in removed]
    mapping = {
        "preflight": "preflight_new",
        "mixed_size_manifests": "main_occurrence_manifests",
    }
    explicit = {
        "warmup_manifest": ["eligibility_prepare"],
        "pilot_forward_shards": ["eligibility_prepare", "dpo_ours_warmup"],
        "graph_design_solve": ["eligibility_prepare", "pilot_forward_merge"],
        "willma_design_solve": ["eligibility_prepare"],
        "mixed_size_manifests": [
            "eligibility_prepare", "graph_design_solve", "willma_design_solve",
        ],
        "evaluation_prompt_prepare": ["candidate_pool_handoff_import"],
    }
    for spec in stages:
        if spec["stage"] in explicit:
            spec["dependencies"] = explicit[spec["stage"]]
    _replace_dependencies(stages, mapping, removed)

    preflight = next(spec for spec in stages if spec["stage"] == "preflight_new")
    preflight["purpose"] = (
        "Validate the new v3 plan and source release without reading or writing "
        "the archived source run."
    )
    preflight["outputs"] = [_file(
        f"{root}/contracts/preflight.json",
        content="v3 config, continuation provenance, environment and capacity audit",
    )]

    handoff_stages = []
    _add(
        handoff_stages, "candidate_pool_handoff_import", phase="candidate_pool_handoff",
        dependencies=("preflight_new",),
        resource=_cpu(cpus=8, memory_gib=32, hours=2),
        outputs=[
            _file(f"{root}/candidate_pool/pool.jsonl",
                  content="byte-exact copy of the verified archived pool rows"),
            _file(f"{root}/candidate_pool/pool.npz",
                  content="byte-exact copy of the verified archived pool arrays"),
            _file(f"{root}/candidate_pool/manifest.json",
                  content="byte-exact copy of the verified archived pool manifest"),
            _file(f"{root}/candidate_pool/receipt.json",
                  content="new-run handoff receipt; never the archived merge receipt"),
            _file(f"{root}/candidate_pool/handoff.provenance.json",
                  content="old plan/source/auth/DAG and physical-file verification bundle"),
            _file(f"{root}/data/prompts/prompts.jsonl",
                  content="byte-exact verified training prompts for evaluation disjointness"),
            _file(f"{root}/data/prompts/manifest.json",
                  content="byte-exact verified training prompt manifest"),
        ],
        purpose=(
            "Verify the complete archived preflight-to-merge evidence chain, then "
            "copy only the prompt and candidate-pool payloads into this new run."
        ),
        action="offline_handoff_import", executor_status="available",
        available_components=(
            "source_full_chain_verification", "physical_sha256_replay",
            "read_only_old_root", "new_run_receipt",
        ),
    )
    _add(
        handoff_stages, "eligibility_prepare", phase="candidate_pool_handoff",
        dependencies=("candidate_pool_handoff_import",),
        resource=_cpu(cpus=4, memory_gib=8, hours=1),
        outputs=[
            _file(f"{root}/candidate_pool/eligible_edges.npz",
                  content="1024x15 canonical uint8 eligibility mask"),
            _file(f"{root}/candidate_pool/eligible_edges.report.json",
                  content="15,331/15,360 exact-equality eligibility audit"),
        ],
        purpose="Derive and verify the one shared API-distinguishable edge mask.",
        executor_status="available",
        available_components=("exact_token_or_string_equality", "connected_mask_audit"),
    )
    insertion = next(index for index, spec in enumerate(stages)
                     if spec["stage"] == "preflight_new") + 1
    stages[insertion:insertion] = handoff_stages

    for spec in stages:
        name = spec["stage"]
        if name == "willma_design_solve":
            spec["outputs"][1]["content"] = (
                "normalized nonnegative L-BFGS-B and fresh original-simplex FW certificate"
            )
            spec["executor"]["available_components"] = [
                "pca_loglinear_proxy", "normalized_nonnegative_lbfgsb",
                "fresh_original_simplex_fw_gap",
            ]
        elif name == "main_occurrence_manifests":
            spec["purpose"] = (
                "Freeze fixed-size common-uniform with-replacement occurrences for all arms."
            )
            spec["executor"]["available_components"] = [
                "common_uniform_categorical", "independent_occurrence_ids",
                "duplicates_preserved",
            ]
            spec["outputs"][0]["content"] = (
                "common uniform draws plus per-arm occurrence sequence hashes"
            )
        elif name == "pilot_label_export":
            spec["outputs"].append(_file(
                f"{root}/labels/api_budget.contract.json",
                content=(
                    "immutable plan/ledger identity created before any label packet"
                ),
            ))
        elif name == "main_label_export":
            spec["purpose"] = (
                "Export all 26,624 independent method-blind main occurrences; no deduplication."
            )
            spec["outputs"][0]["content"] = (
                "immutable occurrence packet without method names or credentials"
            )
            spec["executor"]["available_components"] = [
                "immutable_occurrence_packet_export", "no_cross_arm_deduplication", "no_network",
            ]
        elif name in {"pilot_label_import", "main_label_import"}:
            spec["outputs"].append(_file(
                f"{root}/labels/{'pilot' if name.startswith('pilot') else 'main'}/settlement.json",
                content="immutable packet/result/USD-ledger phase settlement evidence",
            ))
            spec["external_gate"] = (
                "rotated key, complete response bundle, and exact ledger settlement"
            )
        spec["contract_sha256"] = hash_json(
            {key: value for key, value in spec.items() if key != "contract_sha256"}
        )

    plan = deepcopy(template)
    plan.update(
        experiment_protocol=contract["protocol"],
        config_sha256=hash_json(contract),
        execution={
            **template["execution"],
            "protocol_mode": "continuation_v3_active",
            "stage_execution_supported": True,
        },
        stages=stages,
        dimensions={
            **template["dimensions"],
            "eligible_edges": contract["eligibility"]["eligible_edges"],
            "ineligible_edges": contract["eligibility"]["ineligible_edges"],
            "main_occurrences": contract["budget"]["main_occurrences"],
            "independent_label_observations": contract["budget"]["independent_label_observations"],
        },
        continuation={
            "source_plan_sha256": contract["continuation"]["source_plan_sha256"],
            "source_pool_sha256": contract["continuation"]["source_pool_sha256"],
            "source_candidate_pool_dag_receipt_sha256": contract["continuation"][
                "source_candidate_pool_dag_receipt_sha256"
            ],
            "import_cutoff_stage": "candidate_pool_merge",
            "rollout_stages_present": False,
        },
    )
    plan["runtime_coverage"] = {
        "implemented": [spec["stage"] for spec in stages
                        if spec["executor"]["status"] == "available"],
        "missing_adapters": [spec["stage"] for spec in stages
                             if spec["executor"]["status"] != "available"],
    }
    plan["topological_order"] = topological_order(plan)
    plan["plan_sha256"] = hash_json(
        {key: value for key, value in plan.items() if key != "plan_sha256"}
    )
    return plan


def build_plan(config, *, run_root="results/graph-dpo-v2",
               shards=DEFAULT_SHARDS,
               array_parallelism=DEFAULT_ARRAY_PARALLELISM):
    """Build either the original v2 DAG or the no-rerollout v3 continuation."""
    validate(config)
    if config.get("protocol") == "hh_fixed_pool_graph_dpo_continuation_v3":
        if str(run_root) == "results/graph-dpo-v2":
            run_root = "results/graph-dpo-continuation-v3"
        return _build_continuation_plan(
            config, run_root=run_root, shards=shards,
            array_parallelism=array_parallelism,
        )
    return _build_standard_plan(
        config, run_root=run_root, shards=shards,
        array_parallelism=array_parallelism,
    )


def _stage_table(plan):
    if not isinstance(plan, dict) or plan.get("protocol") != DAG_PROTOCOL:
        raise ValueError("Expected a graph-DPO stage DAG")
    stages = plan.get("stages")
    if not isinstance(stages, list) or not stages:
        raise ValueError("Plan must contain stages")
    table = {}
    for spec in stages:
        if not isinstance(spec, dict) or not _NAME.fullmatch(str(spec.get("stage", ""))):
            raise ValueError("Invalid stage specification")
        name = spec["stage"]
        if name in table:
            raise ValueError(f"Duplicate stage: {name}")
        expected = {key: value for key, value in spec.items() if key != "contract_sha256"}
        if spec.get("contract_sha256") != hash_json(expected):
            raise ValueError(f"Stage contract hash changed: {name}")
        table[name] = spec
    for name, spec in table.items():
        dependencies = spec.get("dependencies")
        if (not isinstance(dependencies, list) or len(set(dependencies)) != len(dependencies)
                or name in dependencies or any(dep not in table for dep in dependencies)):
            raise ValueError(f"Invalid dependencies for stage: {name}")
    return table


def topological_order(plan):
    """Return a stable topological order and reject missing/cyclic dependencies."""
    table = _stage_table(plan)
    remaining = {name: set(spec["dependencies"]) for name, spec in table.items()}
    order = []
    while remaining:
        ready = [name for name in table if name in remaining and not remaining[name]]
        if not ready:
            raise ValueError("Graph-DPO stage dependency cycle")
        order.extend(ready)
        for name in ready:
            remaining.pop(name)
        for dependencies in remaining.values():
            dependencies.difference_update(ready)
    return order


def validate_plan(plan):
    """Validate every stage contract plus the deterministic plan hash."""
    if not isinstance(plan, dict):
        raise ValueError("Plan must be a mapping")
    expected = {key: value for key, value in plan.items() if key != "plan_sha256"}
    if plan.get("plan_sha256") != hash_json(expected):
        raise ValueError("Graph-DPO plan hash changed")
    order = topological_order(plan)
    if plan.get("topological_order") != order:
        raise ValueError("Stored topological order changed")
    execution = plan.get("execution")
    if (not isinstance(execution, dict)
            or execution.get("mode") != "dry_run_default"
            or execution.get("base_config_mode") != "plan_only"
            or execution.get("activation_overlay_supported") is not True
            or execution.get("command_generation_supported") is not True
            or execution.get("allow_training_without_authorization") is not False
            or execution.get("allow_paid_api_calls") is not False):
        raise ValueError("Graph-DPO plan must remain fail-closed")
    return plan


def make_execution_authorization(plan, *, stages, scopes, authority_note,
                                 nonce):
    """Create a non-secret activation token bound to one immutable DAG.

    The token records explicit authority; it does not grant paid-API access and
    cannot make a missing scientific executor available.
    """
    validate_plan(plan)
    table = _stage_table(plan)
    if (not isinstance(stages, (list, tuple)) or not stages
            or len(set(stages)) != len(stages)
            or any(stage not in table for stage in stages)):
        raise ValueError("authorization stages must be a nonempty unique plan subset")
    if (not isinstance(scopes, (list, tuple)) or not scopes
            or len(set(scopes)) != len(scopes)
            or any(scope not in AUTHORIZATION_SCOPES for scope in scopes)):
        raise ValueError(f"authorization scopes must be a subset of {AUTHORIZATION_SCOPES}")
    if not isinstance(authority_note, str) or len(authority_note.strip()) < 12:
        raise ValueError("authority_note must record the explicit user authority")
    if (not isinstance(nonce, str) or len(nonce) < 16
            or not re.fullmatch(r"[A-Za-z0-9_.-]+", nonce)):
        raise ValueError("nonce must contain at least 16 safe characters")
    value = {
        "protocol": AUTHORIZATION_PROTOCOL,
        "plan_sha256": plan["plan_sha256"],
        "stages": list(stages), "scopes": list(scopes),
        "authority_note": authority_note.strip(), "nonce": nonce,
        "paid_api_calls_authorized": False,
        "acknowledgements": {
            "new_graph_experiment": True,
            "compute_may_be_billable": True,
            "missing_executors_remain_blocked": True,
        },
    }
    value["authorization_sha256"] = hash_json(value)
    return value


def validate_execution_authorization(plan, authorization, *, token,
                                     confirm_plan_sha256, stage,
                                     required_scope):
    """Validate the three-part activation gate used by CLI and dispatcher."""
    validate_plan(plan)
    if not isinstance(authorization, dict):
        raise PermissionError("A hash-bound execution authorization is required")
    expected = hash_json({key: value for key, value in authorization.items()
                          if key != "authorization_sha256"})
    if (authorization.get("protocol") != AUTHORIZATION_PROTOCOL
            or authorization.get("authorization_sha256") != expected
            or token != expected):
        raise PermissionError("Execution authorization token is absent or invalid")
    if (authorization.get("plan_sha256") != plan["plan_sha256"]
            or confirm_plan_sha256 != plan["plan_sha256"]):
        raise PermissionError("Execution authorization is not bound to this confirmed plan")
    if (authorization.get("paid_api_calls_authorized") is not False
            or authorization.get("acknowledgements") != {
                "new_graph_experiment": True,
                "compute_may_be_billable": True,
                "missing_executors_remain_blocked": True,
            }):
        raise PermissionError("Execution authorization acknowledgements changed")
    if stage not in authorization.get("stages", []):
        raise PermissionError(f"Stage is outside the authorization: {stage}")
    if required_scope not in authorization.get("scopes", []):
        raise PermissionError(f"Authorization lacks scope: {required_scope}")
    return authorization


def _hash_table(value, name, *, nonempty=False):
    if not isinstance(value, dict) or (nonempty and not value):
        raise ValueError(f"{name} must be {'a nonempty' if nonempty else 'a'} mapping")
    if any(not isinstance(path, str) or not path or not _SHA256.fullmatch(str(sha))
           for path, sha in value.items()):
        raise ValueError(f"{name} must map nonempty paths to lowercase SHA-256 digests")
    return dict(value)


def make_stage_receipt(plan, stage, completed_receipts, *,
                       input_sha256, output_sha256):
    """Create a pure completion receipt after a future executor hashes files."""
    validate_plan(plan)
    table = _stage_table(plan)
    if stage not in table:
        raise ValueError(f"Unknown graph-DPO stage: {stage}")
    if not isinstance(completed_receipts, dict):
        raise ValueError("completed_receipts must be a mapping")
    dependencies = table[stage]["dependencies"]
    dependency_receipts = {}
    for dependency in dependencies:
        receipt = completed_receipts.get(dependency)
        validate_stage_receipt(plan, receipt, expected_stage=dependency)
        dependency_receipts[dependency] = receipt["receipt_sha256"]
    value = {
        "protocol": RECEIPT_PROTOCOL, "status": "complete", "stage": stage,
        "plan_sha256": plan["plan_sha256"],
        "stage_contract_sha256": table[stage]["contract_sha256"],
        "dependency_receipts": dependency_receipts,
        "input_sha256": _hash_table(input_sha256, "input_sha256"),
        "output_sha256": _hash_table(output_sha256, "output_sha256", nonempty=True),
    }
    value["receipt_sha256"] = hash_json(value)
    return value


def validate_stage_receipt(plan, receipt, *, expected_stage=None,
                           completed_receipts=None):
    """Verify a receipt without trusting a filename or scheduler state."""
    validate_plan(plan)
    table = _stage_table(plan)
    if not isinstance(receipt, dict):
        raise ValueError("Stage receipt must be a mapping")
    stage = receipt.get("stage")
    if stage not in table or (expected_stage is not None and stage != expected_stage):
        raise ValueError("Stage receipt names the wrong stage")
    expected_hash = hash_json({key: value for key, value in receipt.items()
                               if key != "receipt_sha256"})
    if (receipt.get("protocol") != RECEIPT_PROTOCOL
            or receipt.get("status") != "complete"
            or receipt.get("plan_sha256") != plan["plan_sha256"]
            or receipt.get("stage_contract_sha256") != table[stage]["contract_sha256"]
            or receipt.get("receipt_sha256") != expected_hash):
        raise ValueError(f"Invalid or mutated stage receipt: {stage}")
    _hash_table(receipt.get("input_sha256"), "input_sha256")
    _hash_table(receipt.get("output_sha256"), "output_sha256", nonempty=True)
    dependencies = table[stage]["dependencies"]
    dependency_receipts = receipt.get("dependency_receipts")
    # JSON writers are free to sort object keys, so dependency identity must
    # not rely on insertion order after a receipt is persisted and reloaded.
    if (not isinstance(dependency_receipts, dict)
            or set(dependency_receipts) != set(dependencies)):
        raise ValueError("Receipt dependency table does not match the stage contract")
    if any(not _SHA256.fullmatch(str(value)) for value in dependency_receipts.values()):
        raise ValueError("Receipt dependency hashes must be SHA-256 digests")
    if completed_receipts is not None:
        for dependency in dependencies:
            upstream = completed_receipts.get(dependency)
            if (not isinstance(upstream, dict)
                    or upstream.get("receipt_sha256") != dependency_receipts[dependency]):
                raise ValueError(f"Missing or changed upstream receipt: {dependency}")
    return receipt


def ready_stages(plan, completed_receipts):
    """Return dependency-ready stages after validating all supplied receipts."""
    validate_plan(plan)
    table = _stage_table(plan)
    if not isinstance(completed_receipts, dict):
        raise ValueError("completed_receipts must be a mapping")
    if any(stage not in table for stage in completed_receipts):
        raise ValueError("Receipt set contains an unknown stage")
    verified = {}
    for stage in plan["topological_order"]:
        if stage in completed_receipts:
            receipt = completed_receipts[stage]
            validate_stage_receipt(
                plan, receipt, expected_stage=stage, completed_receipts=verified,
            )
            verified[stage] = receipt
    return [
        stage for stage in plan["topological_order"]
        if stage not in verified
        and all(dependency in verified for dependency in table[stage]["dependencies"])
    ]


def stage_admission(plan, stage, completed_receipts, *, execute=False,
                    authorization=None, authorization_token=None,
                    confirm_plan_sha256=None):
    """Describe readiness and apply the explicit activation overlay."""
    validate_plan(plan)
    table = _stage_table(plan)
    if stage not in table:
        raise ValueError(f"Unknown graph-DPO stage: {stage}")
    ready = stage in ready_stages(plan, completed_receipts)
    missing = [dependency for dependency in table[stage]["dependencies"]
               if dependency not in completed_receipts]
    value = {
        "stage": stage, "ready": ready, "missing_dependencies": missing,
        "action": table[stage]["action"],
        "resource": deepcopy(table[stage]["resource"]),
        "dry_run": not execute,
        "execution_supported": table[stage]["executor"]["status"] == "available",
        "execution_authorized": False, "jobs_submitted": False,
        "network_calls_started": False, "models_loaded": False,
        "gpus_touched": False,
    }
    if "external_gate" in table[stage]:
        value["external_gate"] = table[stage]["external_gate"]
    if execute:
        validate_execution_authorization(
            plan, authorization, token=authorization_token,
            confirm_plan_sha256=confirm_plan_sha256, stage=stage,
            required_scope="stage_execute",
        )
        if not ready:
            raise PermissionError(f"Stage prerequisites are incomplete: {missing}")
        if table[stage]["action"] == "offline_import":
            raise PermissionError("Manual imports cannot be launched as cluster executors")
        if table[stage]["executor"]["status"] != "available":
            raise NotImplementedError(
                f"Scientific runtime adapter is still missing for stage: {stage}"
            )
        value["dry_run"] = False
        value["execution_authorized"] = True
    return value

