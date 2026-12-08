"""Strict plan-only contract for the fixed-pool graph-DPO experiment."""

from copy import deepcopy
import math
from pathlib import Path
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
    if (config.get("schema_version") != 1
            or config.get("protocol") != "hh_fixed_pool_graph_dpo_v1"):
        raise ValueError("Expected the fixed-pool graph-DPO v1 protocol")
    required = (
        "execution", "model", "data", "candidate_pool", "budget", "methods",
        "graph_design", "han_goyal_ma_v2", "labels", "dpo",
    )
    if any(not isinstance(config.get(section), dict) for section in required):
        raise ValueError("Graph-DPO configuration is missing a required section")

    execution = config["execution"]
    if execution != {
        "mode": "plan_only",
        "allow_training": False,
        "allow_paid_api_calls": False,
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
    for key in ("candidates_per_prompt", "response_tokens"):
        _integer(pool.get(key), f"candidate_pool.{key}")
    if (pool.get("generated_once_from") != "reference_policy"
            or pool.get("fixed_across_methods") is not True
            or pool.get("temperature") != 1.0
            or pool.get("top_p") != 1.0
            or pool.get("top_k") != 0):
        raise ValueError("Candidate generation must use one shared untruncated reference rollout")
    if data["prompt_count"] != 512 or pool["candidates_per_prompt"] != 8:
        raise ValueError("This pilot freezes M=512 and k=8")

    budget = config["budget"]
    for key in ("total_preferences", "pilot_preferences", "acquisition_preferences"):
        _integer(budget.get(key), f"budget.{key}")
    if budget["total_preferences"] != 8192:
        raise ValueError("This pilot freezes N=8192")
    if budget["pilot_preferences"] + budget["acquisition_preferences"] != budget["total_preferences"]:
        raise ValueError("n1+n2 must equal N")
    if budget["pilot_preferences"] != 1024 or budget["acquisition_preferences"] != 7168:
        raise ValueError("This pilot freezes n1=1024 and n2=7168")
    if not math.isclose(budget.get("pilot_fraction", -1), 1 / 8, rel_tol=0, abs_tol=1e-15):
        raise ValueError("The pilot fraction must be n1/N=1/8")
    if (budget.get("pilot_role") != "shared_checkpoint_only"
            or budget.get("design_ignores_pilot_data") is not True
            or budget.get("pilot_edges_returned_to_pool") is not True
            or budget.get("phase2_sampling_replacement") is not False):
        raise ValueError("n1 may create the shared pilot but must not offset either design")

    methods = config["methods"]
    if methods.get("names") != ["pilot_graph", "han_goyal_ma_v2_global"]:
        raise ValueError("Expected exactly the two frozen acquisition methods")
    if (methods.get("share_pilot_checkpoint") is not True
            or methods.get("only_acquisition_distribution_differs") is not True
            or methods.get("final_initialization") != "shared_pilot"
            or methods.get("phase2_training_data") != "acquisition_only"):
        raise ValueError("Both arms must differ only in phase-2 acquisition")

    graph = config["graph_design"]
    for key in ("dpo_beta", "relative_gap", "coverage_tolerance"):
        _positive(graph.get(key), f"graph_design.{key}")
    _integer(graph.get("max_iter"), "graph_design.max_iter")
    if (graph.get("local_solver") != "conditional_gradient_reduced_laplacian"
            or graph.get("prompt_allocation") != "sqrt_local_optimum"
            or graph.get("pilot_offset") != "none"):
        raise ValueError("Graph design must use local solves, square-root allocation, and no n1 offset")

    baseline = config["han_goyal_ma_v2"]
    if (baseline.get("implementation")
            != "appendix_f2_global_budget_adapted_to_k_candidate_pool"
            or baseline.get("feature") != "last_token_hidden_state"
            or baseline.get("standardize") is not True
            or baseline.get("pca_dimension") != 128
            or baseline.get("pca_whiten") is not False
            or baseline.get("constant_feature_policy") != "drop"
            or baseline.get("surrogate_ridge_alpha") != 0.001
            or baseline.get("design_ridge") != 0.001
            or baseline.get("solver") != "frank_wolfe"
            or baseline.get("solver_initialization") != "uniform"
            or baseline.get("solver_step_rule") != "open_loop_with_monotone_backtracking"
            or baseline.get("solver_max_iter") != 1000
            or baseline.get("solver_relative_gap") != 1.0e-6
            or baseline.get("sampling") != "weighted_without_replacement_gumbel_v1"):
        raise ValueError("Will-Ma must follow the disclosed v2 Appendix-F implementation")
    if baseline.get("reproducibility_status") != "appendix_f_faithful_reimplementation_with_explicit_local_choices":
        raise ValueError("Do not claim an exact reproduction without released implementation details")

    labels = config["labels"]
    if (labels.get("provider") != "unresolved_offline_oracle"
            or labels.get("paid_api") is not False
            or labels.get("execution_blocked_until_checkpoint_is_bound") is not True):
        raise ValueError("Execution must remain blocked until one offline label oracle is frozen")
    dpo = config["dpo"]
    if (dpo.get("policy_initialization") != "shared_pilot"
            or dpo.get("reference_policy") != "fixed_start_model"
            or dpo.get("identical_optimizer_and_schedule_across_methods") is not True
            or dpo.get("beta") != graph.get("dpo_beta")):
        raise ValueError("DPO training must be identical across acquisition arms")
    return config


def load_config(path):
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    validate(raw)
    result = deepcopy(raw)
    result["_config_path"] = str(path)
    return result
