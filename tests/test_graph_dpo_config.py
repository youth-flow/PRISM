from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from prism.graph_dpo.config import load_config, validate


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiment.graph-dpo.yaml"


def test_committed_graph_dpo_contract_is_plan_only_and_frozen():
    config = load_config(CONFIG)
    assert config["schema_version"] == 2
    assert config["protocol"] == "hh_fixed_pool_graph_dpo_v2"
    assert config["data"]["prompt_count"] == 1024
    assert config["candidate_pool"]["candidates_per_prompt"] == 6
    assert config["candidate_pool"]["candidate_edge_count"] == 15360
    assert config["candidate_pool"]["seed"] == 11
    assert config["candidate_pool"]["seed_protocol"] == "global_prompt_index_times_k_plus_candidate_v1"
    assert config["budget"] == {
        "total_preferences": 9216,
        "pilot_preferences": 1024,
        "acquisition_preferences": 8192,
        "direct_preferences": 9216,
        "pilot_fraction": 1 / 9,
        "pilot_edges_per_prompt": 1,
        "pilot_role": "adaptive_ours_warmup_only",
        "design_ignores_pilot_data": True,
        "pilot_edges_returned_to_pool": True,
        "main_sampling_replacement": False,
        "main_same_gumbel_keys_across_methods": True,
        "main_joint_sampling_protocol": "graph_dpo_mixed_size_common_gumbel_v2",
    }
    assert config["methods"]["names"] == [
        "pilot_graph", "han_goyal_ma_v2_global", "uniform_global",
    ]
    assert config["methods"]["adaptive_method"] == "pilot_graph"
    assert config["methods"]["direct_methods"] == [
        "han_goyal_ma_v2_global", "uniform_global",
    ]
    assert config["methods"]["budget_accounting"] == "equal_N_per_arm"
    assert config["methods"]["adaptive_training_path"] == "reference_to_n1_pilot_then_n2_continuation"
    assert config["methods"]["direct_training_path"] == "reference_to_N_direct"
    assert config["execution"]["allow_training"] is False
    assert config["execution"]["allow_paid_api_calls"] is False
    assert config["labels"]["model"] == "gpt-6-luna"
    assert config["labels"]["api_key_env"] == "OPENAI_API_KEY"
    assert config["labels"]["conservative_max_input_tokens"] == 3584
    assert config["labels"]["third_adjudication_order"] == "method_blind_edge_id_hash"
    assert config["budget"]["main_joint_sampling_protocol"] == "graph_dpo_mixed_size_common_gumbel_v2"
    assert config["labels"]["usd_soft_stop"] == 108.0
    assert config["labels"]["usd_hard_cap"] == 120.0
    assert config["labels"]["execution_blocked_until_rotated_key_is_in_environment"] is True
    assert config["han_goyal_ma_v2"]["pca_whiten"] is False
    assert config["han_goyal_ma_v2"]["variant"] == "loglinear_pca"
    assert config["han_goyal_ma_v2"]["proxy_checkpoint"] == "reference_policy"
    assert config["han_goyal_ma_v2"]["loglinear_target"] == "prompt_centered_reference_sequence_logp"
    assert config["han_goyal_ma_v2"]["surrogate_ridge_alpha"] == 0.001
    assert config["han_goyal_ma_v2"]["sampling"] == "weighted_without_replacement_gumbel_v1"
    assert config["dpo"]["lora"] == {
        "r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear",
    }
    assert config["dpo"]["batch"]["effective_batch_size"] == 64
    assert config["dpo"]["final_adapter_save"] == "explicit_no_overwrite_hashed_receipt"
    assert config["dpo"]["common_schedule"]["epochs_per_example"] == 2
    assert config["dpo"]["common_schedule"]["total_optimizer_steps_per_arm"] == 288
    assert config["dpo"]["adaptive_ours"]["warmup_optimizer_steps"] == 32
    assert config["dpo"]["adaptive_ours"]["continuation_optimizer_steps"] == 256
    assert config["dpo"]["direct_baselines"]["optimizer_steps"] == 288


@pytest.mark.parametrize(
    "mutation", ["budget", "direct_budget", "pilot_offset", "training", "label"]
)
def test_contract_rejects_budget_leakage_or_accidental_execution(mutation):
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    config = deepcopy(raw)
    if mutation == "budget":
        config["budget"]["acquisition_preferences"] -= 1
    elif mutation == "direct_budget":
        config["budget"]["direct_preferences"] -= 1
    elif mutation == "pilot_offset":
        config["graph_design"]["pilot_offset"] = "observed_fisher"
    elif mutation == "training":
        config["execution"]["allow_training"] = True
    else:
        config["labels"]["usd_hard_cap"] = 121.0
    with pytest.raises(ValueError):
        validate(config)


def test_will_ma_proxy_is_bound_to_the_start_policy():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    config["han_goyal_ma_v2"]["proxy_checkpoint"] = "shared_pilot"
    with pytest.raises(ValueError, match="Will-Ma"):
        validate(config)
