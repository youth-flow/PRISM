from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from prism.graph_dpo.config import load_config, validate


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiment.graph-dpo.yaml"


def test_committed_graph_dpo_contract_is_plan_only_and_frozen():
    config = load_config(CONFIG)
    assert config["data"]["prompt_count"] == 512
    assert config["candidate_pool"]["candidates_per_prompt"] == 8
    assert config["budget"] == {
        "total_preferences": 8192,
        "pilot_preferences": 1024,
        "acquisition_preferences": 7168,
        "pilot_fraction": 0.125,
        "pilot_role": "shared_checkpoint_only",
        "design_ignores_pilot_data": True,
        "pilot_edges_returned_to_pool": True,
        "phase2_sampling_replacement": False,
    }
    assert config["execution"]["allow_training"] is False
    assert config["labels"]["execution_blocked_until_checkpoint_is_bound"] is True
    assert config["han_goyal_ma_v2"]["pca_whiten"] is False
    assert config["han_goyal_ma_v2"]["surrogate_ridge_alpha"] == 0.001
    assert config["han_goyal_ma_v2"]["sampling"] == "weighted_without_replacement_gumbel_v1"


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
        config["labels"]["provider"] = "paid_judge"
    with pytest.raises(ValueError):
        validate(config)
