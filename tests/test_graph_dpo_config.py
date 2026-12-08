from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from prism.graph_dpo.config import load_config, validate


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiment.graph-dpo.yaml"


def test_committed_graph_dpo_contract_is_plan_only_and_frozen():
    config = load_config(CONFIG)
    assert config["data"]["prompt_count"] == 1024
    assert config["candidate_pool"]["candidates_per_prompt"] == 6
    assert config["candidate_pool"]["candidate_edge_count"] == 15360
    assert config["budget"] == {
        "total_preferences": 9216,
        "pilot_preferences": 1024,
        "acquisition_preferences": 8192,
        "pilot_fraction": 1 / 9,
        "pilot_edges_per_prompt": 1,
        "pilot_role": "shared_checkpoint_only",
        "design_ignores_pilot_data": True,
        "pilot_edges_returned_to_pool": True,
        "phase2_sampling_replacement": False,
        "phase2_same_gumbel_keys_across_methods": True,
        "phase2_joint_sampling_protocol": "graph_dpo_three_arm_common_gumbel_v1",
    }
    assert config["methods"]["names"] == [
        "pilot_graph", "han_goyal_ma_v2_global", "uniform_global",
    ]
    assert config["execution"]["allow_training"] is False
    assert config["execution"]["allow_paid_api_calls"] is False
    assert config["labels"]["model"] == "gpt-6-luna"
    assert config["labels"]["api_key_env"] == "OPENAI_API_KEY"
    assert config["labels"]["conservative_max_input_tokens"] == 3584
    assert config["labels"]["third_adjudication_order"] == "method_blind_edge_id_hash"
    assert config["budget"]["phase2_joint_sampling_protocol"] == "graph_dpo_three_arm_common_gumbel_v1"
    assert config["labels"]["usd_soft_stop"] == 108.0
    assert config["labels"]["usd_hard_cap"] == 120.0
    assert config["labels"]["execution_blocked_until_rotated_key_is_in_environment"] is True
    assert config["han_goyal_ma_v2"]["pca_whiten"] is False
    assert config["han_goyal_ma_v2"]["surrogate_ridge_alpha"] == 0.001
    assert config["han_goyal_ma_v2"]["sampling"] == "weighted_without_replacement_gumbel_v1"
    assert config["dpo"]["lora"] == {
        "r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear",
    }
    assert config["dpo"]["batch"]["effective_batch_size"] == 64
    assert config["dpo"]["final_adapter_save"] == "explicit_no_overwrite_hashed_receipt"
    assert config["dpo"]["pilot"]["epochs"] == 3
    assert config["dpo"]["phase2"]["epochs"] == 2


@pytest.mark.parametrize("mutation", ["budget", "pilot_offset", "training", "label"])
def test_contract_rejects_budget_leakage_or_accidental_execution(mutation):
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    config = deepcopy(raw)
    if mutation == "budget":
        config["budget"]["acquisition_preferences"] -= 1
    elif mutation == "pilot_offset":
        config["graph_design"]["pilot_offset"] = "observed_fisher"
    elif mutation == "training":
        config["execution"]["allow_training"] = True
    else:
        config["labels"]["usd_hard_cap"] = 121.0
    with pytest.raises(ValueError):
        validate(config)
