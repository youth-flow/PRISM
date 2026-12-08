"""Strict plan-only contract for the fixed-pool graph-DPO experiment."""

from copy import deepcopy
import math
from pathlib import Path, PurePosixPath
import re

import yaml


MODEL_ID = "allenai/OLMo-2-0425-1B-SFT"
MODEL_REVISION = "0d85a3d037876ce6ac7d4311d994400fc66ac27f"
DATA_ID = "Anthropic/hh-rlhf"
DATA_REVISION = "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"
SUBSETS = {
    "helpful-base",
    "helpful-online",
    "helpful-rejection-sampled",
    "harmless-base",
}
CONTINUATION_SOURCE = {
    "source_profile_filename": "profile.json",
    "source_run_root": (
        "/online1/yangyanxin/yangyanxin/prism-graph-dpo/runs/"
        "graph-dpo-20261208-9a5c06a"
    ),
    "source_commit": "9a5c06adacb90ff47a0ab0f8a997b93323255845",
    "source_plan_sha256": (
        "f5d65dc92080fc3c1ff874649c7de45b9bb3c077fc83c98ef591e95af1e942ee"
    ),
    "source_plan_file_sha256": (
        "62d7db4569fab3021b867e3229eaa5b580c59386c7252855d22a1d556e55274d"
    ),
    "source_config_sha256": (
        "da8e31d633b3424fb8b25ba0258a3058b536b860316ffa6da4c7b77caae9dcf9"
    ),
    "source_config_file_sha256": (
        "e8d4c26c4057b022d09fcf3a53064241654bf94247295c9f2d6a99412b8a2a36"
    ),
    "source_profile_sha256": (
        "b39060953023b84e79718fdd42c0393a69ef512c54f06d6880fb9ef964e1fb7a"
    ),
    "source_profile_file_sha256": (
        "a5d9de3ce744356dbadf3c3f3e9cb33ccf2d8cbc9b8c6e4073dfe7a5647751f1"
    ),
    "source_authorization_sha256": (
        "3a2098f1e2d6a27e89e72797a74a39db32635abb0351ec9004082bcf8e44deab"
    ),
    "source_authorization_file_sha256": (
        "d1a8114f8b092a5cc60ccaae503e1b78cfe86c2aead0a4a908debd879b69a983"
    ),
    "source_manifest_sha256": (
        "3d1b5e4625b2656a239abbf189e43672d094063f9474de7657ebe97836cf51d7"
    ),
    "source_candidate_pool_dag_receipt_sha256": (
        "9445726cb1c584d0256df882b786836adba46a8c5f27fb6653a664e68a3e0231"
    ),
    "source_candidate_pool_dag_receipt_file_sha256": (
        "2e55a4db1248b762cd7ce3fa44ceafa6cdd150eef85becb8f570c66d408ad9f2"
    ),
    "source_candidate_pool_internal_receipt_sha256": (
        "575d0972581e1f3ff5f21e2b3c34982787ad5f9f6bdccb73443656f0d1ba6493"
    ),
    "source_candidate_pool_internal_receipt_file_sha256": (
        "bccdae82c1ea5f3346ebe65451983e1762df2646266de7c1c8cc508e6e061855"
    ),
    "source_pool_sha256": (
        "15539ea0fc634efe9fe876ee6a1701e102459761ea65ccae067c406e584a8d22"
    ),
}


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def validate(config):
    """Validate the frozen comparison contract without authorizing execution."""
    if not isinstance(config, dict):
        raise ValueError("Graph-DPO configuration must be a mapping")
    identity = config.get("schema_version"), config.get("protocol")
    if identity not in {
        (2, "hh_fixed_pool_graph_dpo_v2"),
        (3, "hh_fixed_pool_graph_dpo_continuation_v3"),
    }:
        raise ValueError("Expected a supported fixed-pool graph-DPO protocol")
    continuation_v3 = identity[0] == 3
    required = (
        "execution", "model", "data", "candidate_pool", "budget", "methods",
        "uniform_design", "graph_design", "han_goyal_ma_v2", "labels", "dpo",
    )
    if continuation_v3:
        required += ("eligibility", "continuation")
    if any(not isinstance(config.get(section), dict) for section in required):
        raise ValueError("Graph-DPO configuration is missing a required section")

    execution = config["execution"]
    if execution != {
        "mode": "plan_only",
        "allow_training": False,
        "allow_paid_api_calls": False,
        "api_labeling_authorized_by_user": True,
        "activation_blocker": "rotated_api_key_missing_from_environment",
    }:
        raise ValueError("The committed protocol must remain plan-only and API-disabled")

    model = config["model"]
    if model.get("id") != MODEL_ID or model.get("revision") != MODEL_REVISION:
        raise ValueError("Use the pinned OLMo-2 1B SFT checkpoint")
    if not re.fullmatch(r"[0-9a-f]{40}", str(model.get("revision"))):
        raise ValueError("Model revision must be a full Git SHA")

    data = config["data"]
    if (data.get("source_id") != DATA_ID or data.get("revision") != DATA_REVISION
            or data.get("split") != "train"):
        raise ValueError("Use the pinned HH train split")
    if set(data.get("subsets", [])) != SUBSETS or len(data.get("subsets", [])) != 4:
        raise ValueError("Use each of the four non-red-team HH subsets exactly once")
    for key in ("prompts_per_subset", "prompt_count"):
        _integer(data.get(key), f"data.{key}")
    _integer(data.get("split_seed"), "data.split_seed", 0)
    if data["prompt_count"] != data["prompts_per_subset"] * len(SUBSETS):
        raise ValueError("Prompt count must equal the balanced subset allocation")
    if data.get("exclude_existing_dev_and_evaluation") is not True:
        raise ValueError("Training prompts must exclude existing dev/evaluation prompts")

    pool = config["candidate_pool"]
    for key in ("seed", "candidates_per_prompt", "response_tokens"):
        _integer(pool.get(key), f"candidate_pool.{key}")
    if (pool.get("generated_once_from") != "reference_policy"
            or pool.get("seed") != 11
            or pool.get("seed_protocol")
               != "global_prompt_index_times_k_plus_candidate_v1"
            or pool.get("fixed_across_methods") is not True
            or pool.get("temperature") != 1.0
            or pool.get("top_p") != 1.0
            or pool.get("top_k") != 0):
        raise ValueError("Candidate generation must use one shared untruncated reference rollout")
    expected_edges = data["prompt_count"] * pool["candidates_per_prompt"] * (
        pool["candidates_per_prompt"] - 1) // 2
    if (data["prompt_count"] != 1024 or data["prompts_per_subset"] != 256
            or pool["candidates_per_prompt"] != 6
            or pool.get("candidate_edge_count") != expected_edges
            or expected_edges != 15360):
        raise ValueError("This pilot freezes M=1024, k=6, and 15,360 edges")

    budget = config["budget"]
    for key in ("total_preferences", "pilot_preferences", "acquisition_preferences",
                "direct_preferences"):
        _integer(budget.get(key), f"budget.{key}")
    if budget["total_preferences"] != 9216:
        raise ValueError("This pilot freezes N=9216")
    if budget["pilot_preferences"] + budget["acquisition_preferences"] != budget["total_preferences"]:
        raise ValueError("n1+n2 must equal N")
    if budget["direct_preferences"] != budget["total_preferences"]:
        raise ValueError("Each direct baseline must sample exactly N preferences")
    if (budget["pilot_preferences"] != 1024
            or budget["acquisition_preferences"] != 8192
            or budget.get("pilot_edges_per_prompt") != 1):
        raise ValueError("This pilot freezes n1=1024 and n2=8192")
    if not math.isclose(budget.get("pilot_fraction", -1), 1 / 9, rel_tol=0, abs_tol=1e-15):
        raise ValueError("The pilot fraction must be n1/N=1/9")
    expected_sampling = (
        (True, True, "graph_dpo_mixed_size_common_uniform_with_replacement_v4")
        if continuation_v3 else
        (False, True, "graph_dpo_mixed_size_common_gumbel_v2")
    )
    if (budget.get("pilot_role") != "adaptive_ours_warmup_only"
            or budget.get("design_ignores_pilot_data") is not True
            or budget.get("pilot_edges_returned_to_pool") is not True
            or (
                budget.get("main_sampling_replacement"),
                budget.get("main_same_random_numbers_across_methods",
                           budget.get("main_same_gumbel_keys_across_methods")),
                budget.get("main_joint_sampling_protocol"),
            ) != expected_sampling):
        raise ValueError("Only ours may use n1 as warmup; main designs remain offset-free")
    if continuation_v3 and (
        budget.get("main_occurrences") != 26624
        or budget.get("independent_label_observations") != 27648
    ):
        raise ValueError("Continuation v3 freezes 26,624 main and 27,648 total occurrences")

    methods = config["methods"]
    if methods.get("names") != ["pilot_graph", "han_goyal_ma_v2_global", "uniform_global"]:
        raise ValueError("Expected exactly the three frozen acquisition methods")
    if (methods.get("adaptive_method") != "pilot_graph"
            or methods.get("direct_methods")
               != ["han_goyal_ma_v2_global", "uniform_global"]
            or methods.get("budget_accounting") != "equal_N_per_arm"
            or methods.get("equal_total_preferences_per_arm") is not True
            or methods.get("adaptive_training_path")
               != "reference_to_n1_pilot_then_n2_continuation"
            or methods.get("direct_training_path") != "reference_to_N_direct"
            or methods.get("main_sampling_seed") != 11):
        raise ValueError("Freeze one adaptive two-stage arm and two direct N-sample baselines")

    uniform = config["uniform_design"]
    if continuation_v3:
        if (uniform.get("distribution") != "global_uniform_eligible_edges"
                or uniform.get("eligible_edge_count") != 15331
                or not math.isclose(
                    uniform.get("edge_probability", -1), 1 / 15331,
                    rel_tol=0, abs_tol=1e-18,
                )
                or uniform.get("sample_size") != budget["direct_preferences"]
                or uniform.get("sampling") != "categorical_with_replacement_common_uniform_v1"
                or uniform.get("same_uniform_draws_as_other_methods") is not True):
            raise ValueError("Continuation uniform must cover exactly the eligible edge set")
    elif (uniform.get("distribution") != "global_uniform_all_edges"
            or not math.isclose(uniform.get("edge_probability", -1), 1 / expected_edges,
                                rel_tol=0, abs_tol=1e-18)
            or uniform.get("sample_size") != budget["direct_preferences"]
            or uniform.get("sampling") != "weighted_without_replacement_gumbel_v1"
            or uniform.get("same_gumbel_keys_as_other_methods") is not True):
        raise ValueError("Uniform must be global over all edges with shared Gumbel keys")

    graph = config["graph_design"]
    for key in ("dpo_beta", "relative_gap", "coverage_tolerance"):
        _positive(graph.get(key), f"graph_design.{key}")
    _integer(graph.get("max_iter"), "graph_design.max_iter")
    if (graph.get("local_solver") != "conditional_gradient_reduced_laplacian"
            or graph.get("prompt_allocation") != "sqrt_local_optimum"
            or graph.get("pilot_offset") != "none"
            or graph.get("sample_size") != budget["acquisition_preferences"]):
        raise ValueError("Graph design must use local solves, square-root allocation, and no n1 offset")

    baseline = config["han_goyal_ma_v2"]
    solver_contract = (
        {
            "solver": "normalized_nonnegative_lbfgsb",
            "solver_initialization": "uniform_eligible",
            "solver_step_rule": "lbfgsb_nonnegative_normalized_coordinates",
            "solver_max_iter": 1000,
            "solver_acceptance": "fresh_original_simplex_frank_wolfe_dual_gap",
            "sampling": "categorical_with_replacement_common_uniform_v1",
        }
        if continuation_v3 else
        {
            "solver": "frank_wolfe",
            "solver_initialization": "uniform",
            "solver_step_rule": "open_loop_with_monotone_backtracking",
            "solver_max_iter": 1000,
            "sampling": "weighted_without_replacement_gumbel_v1",
        }
    )
    if (baseline.get("implementation")
            != "appendix_f2_global_budget_adapted_to_k_candidate_pool"
            or baseline.get("variant") != "loglinear_pca"
            or baseline.get("proxy_checkpoint") != "reference_policy"
            or baseline.get("feature") != "last_token_hidden_state"
            or baseline.get("standardize") is not True
            or baseline.get("pca_dimension") != 128
            or baseline.get("pca_whiten") is not False
            or baseline.get("constant_feature_policy") != "drop"
            or baseline.get("loglinear_target")
               != "prompt_centered_reference_sequence_logp"
            or baseline.get("surrogate_ridge_alpha") != 0.001
            or baseline.get("design_ridge") != 0.001
            or any(baseline.get(key) != value for key, value in solver_contract.items())
            or baseline.get("solver_relative_gap") != 1.0e-6
            or baseline.get("sample_size") != budget["direct_preferences"]):
        raise ValueError("Will-Ma must follow the disclosed frozen implementation")
    if baseline.get("reproducibility_status") != "appendix_f_faithful_reimplementation_with_explicit_local_choices":
        raise ValueError("Do not claim an exact reproduction without released implementation details")

    labels = config["labels"]
    occurrence_contract = (
        {
            "observation_protocol": "openai_pairwise_abba_occurrence_binary_v2",
            "main_cross_arm_same_edge": "independent_occurrence_labels",
            "main_occurrence_deduplicate": False,
            "max_attempts": 2,
            "phase_settlement_evidence_required": True,
            "shared_budget_ledger": "labels/api_budget.sqlite",
            "worst_case_billed_attempts": 165888,
        }
        if continuation_v3 else
        {
            "main_cross_arm_same_edge": "shared_label",
            "main_union_deduplicate": True,
            "max_attempts": 3,
        }
    )
    if (labels.get("provider") != "openai_responses_preference_judge"
            or labels.get("paid_api") is not True
            or labels.get("api") != "responses"
            or labels.get("base_url") != "https://api.openai.com/v1"
            or labels.get("model") != "gpt-6-luna"
            or labels.get("api_key_env") != "OPENAI_API_KEY"
            or labels.get("reasoning_effort") != "medium"
            or labels.get("service_tier") != "default"
            or labels.get("conservative_max_input_tokens") != (
                2000 if continuation_v3 else 3584
            )
            or labels.get("max_output_tokens") != (
                896 if continuation_v3 else 512
            )
            or labels.get("answer_orders") != ["AB", "BA"]
            or labels.get("tie_allowed") is not True
            or labels.get("single_tie_resolution") != "decisive_vote"
            or labels.get("conflict_resolution") != "third_strict_binary_adjudication"
            or labels.get("double_tie_resolution") != "third_strict_binary_adjudication"
            or labels.get("third_adjudication_order") != (
                "method_blind_observation_id_hash"
                if continuation_v3 else "method_blind_edge_id_hash"
            )
            or labels.get("third_adjudication_tie_allowed") is not False
            or labels.get("ours_warmup_and_adaptive_same_edge") != "independent_phase_observations"
            or any(labels.get(key) != value for key, value in occurrence_contract.items())
            or labels.get("pilot_labeling_precedes_pilot_training") is not True
            or labels.get("main_labeling_after_manifests_frozen") is not True
            or labels.get("usd_soft_stop") != 108.0
            or labels.get("usd_hard_cap") != 120.0
            or labels.get("execution_blocked_until_rotated_key_is_in_environment") is not True):
        raise ValueError("Use the frozen, budget-capped Luna API labeling protocol")
    if continuation_v3:
        if (type(labels.get("worst_case_usd")) not in (int, float)
                or not math.isclose(labels["worst_case_usd"], 107.495424,
                                    rel_tol=0, abs_tol=1e-9)
                or labels["worst_case_usd"] >= labels["usd_soft_stop"]):
            raise ValueError("Continuation API worst case must remain below the soft stop")

        eligibility = config["eligibility"]
        if eligibility != {
            "protocol": "graph_dpo_api_distinguishable_edges_v1",
            "canonical_edges": 15360,
            "eligible_edges": 15331,
            "ineligible_edges": 29,
            "mask_shape": [1024, 15],
            "mask_dtype": "uint8",
            "mask_sha256": "b0196cb00df5693cf16bea4530bf7883d708108a93723e3d820011d1a1470063",
            "invalid_when": "exact_token_sequence_or_exact_stored_string_equal",
            "normalization": None,
            "every_prompt_connected": True,
        }:
            raise ValueError("Continuation eligibility contract changed")
        continuation = config["continuation"]
        required_hashes = (
            "source_plan_sha256", "source_plan_file_sha256",
            "source_config_sha256",
            "source_config_file_sha256", "source_profile_sha256",
            "source_profile_file_sha256", "source_authorization_sha256",
            "source_authorization_file_sha256", "source_manifest_sha256",
            "source_candidate_pool_dag_receipt_sha256",
            "source_candidate_pool_dag_receipt_file_sha256",
            "source_candidate_pool_internal_receipt_sha256",
            "source_candidate_pool_internal_receipt_file_sha256",
            "source_pool_sha256",
        )
        if (continuation.get("protocol") != "graph_dpo_candidate_pool_handoff_v1"
                or continuation.get("source_experiment_protocol")
                   != "hh_fixed_pool_graph_dpo_v2"
                or any(continuation.get(key) != value
                       for key, value in CONTINUATION_SOURCE.items())
                or not isinstance(continuation.get("source_run_root"), str)
                or not PurePosixPath(continuation["source_run_root"]).is_absolute()
                or ".." in PurePosixPath(continuation["source_run_root"]).parts
                or continuation.get("import_cutoff_stage") != "candidate_pool_merge"
                or continuation.get("copy_mode") != "byte_exact_new_run_receipt"
                or continuation.get("later_stage_receipts_forbidden") is not True
                or any(not re.fullmatch(r"[0-9a-f]{64}", str(continuation.get(key)))
                       for key in required_hashes)):
            raise ValueError("Continuation provenance hashes are incomplete or changed")
    dpo = config["dpo"]
    lora, batch = dpo.get("lora"), dpo.get("batch")
    common = dpo.get("common_schedule")
    adaptive, direct = dpo.get("adaptive_ours"), dpo.get("direct_baselines")
    if any(not isinstance(section, dict) for section in (lora, batch, common, adaptive, direct)):
        raise ValueError("DPO requires LoRA, batch, common, adaptive, and direct sections")
    if (dpo.get("objective") != "standard_binary_sigmoid_dpo"
            or dpo.get("reference_policy") != "fixed_start_model"
            or dpo.get("fairness")
               != "equal_labels_example_exposures_and_optimizer_steps_per_arm"
            or dpo.get("final_adapter_save") != "explicit_no_overwrite_hashed_receipt"
            or dpo.get("beta") != graph.get("dpo_beta")
            or dpo.get("seed") != 11
            or dpo.get("precision") != "bfloat16"
            or dpo.get("max_prompt_tokens") != 2048
            or dpo.get("max_response_tokens") != 512
            or dpo.get("max_length") != 2560
            or dpo.get("max_grad_norm") != 1.0):
        raise ValueError("DPO training must be identical across acquisition arms")
    if lora != {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear"}:
        raise ValueError("Use the frozen LoRA adapter")
    if batch != {
        "num_gpus": 4,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "effective_batch_size": 64,
    }:
        raise ValueError("Use the frozen four-GPU effective batch of 64")
    if batch["num_gpus"] * batch["per_device_train_batch_size"] * batch["gradient_accumulation_steps"] != batch["effective_batch_size"]:
        raise ValueError("DPO effective batch arithmetic is inconsistent")
    if common != {
        "optimizer": "adamw", "learning_rate": 3.0e-6,
        "epochs_per_example": 2, "scheduler": "cosine",
        "warmup_ratio": 0.05, "total_optimizer_steps_per_arm": 288,
    }:
        raise ValueError("Use one frozen 288-step DPO schedule in every arm")
    if adaptive != {
        "warmup_examples": 1024, "warmup_optimizer_steps": 32,
        "continuation_examples": 8192, "continuation_optimizer_steps": 256,
        "reset_optimizer_at_boundary": False,
        "reset_scheduler_at_boundary": False,
    }:
        raise ValueError("Ours must continue the same optimizer and scheduler after warmup")
    if direct != {"examples": 9216, "optimizer_steps": 288}:
        raise ValueError("Each direct baseline must train from pi_0 on N examples")
    epochs, effective = common["epochs_per_example"], batch["effective_batch_size"]
    if (adaptive["warmup_examples"] * epochs // effective
            != adaptive["warmup_optimizer_steps"]
            or adaptive["continuation_examples"] * epochs // effective
            != adaptive["continuation_optimizer_steps"]
            or direct["examples"] * epochs // effective != direct["optimizer_steps"]
            or adaptive["warmup_optimizer_steps"]
               + adaptive["continuation_optimizer_steps"]
               != common["total_optimizer_steps_per_arm"]
            or direct["optimizer_steps"] != common["total_optimizer_steps_per_arm"]):
        raise ValueError("DPO example exposure and optimizer-step fairness is inconsistent")
    return config


def load_config(path):
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    validate(raw)
    result = deepcopy(raw)
    result["_config_path"] = str(path)
    return result
