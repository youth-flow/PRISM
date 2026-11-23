import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def test_formal_evaluation_summary_covers_all_headline_experiments():
    summary = _read("results/v6/formal-evaluation-summary.json")
    assert [item["preference_pairs_per_method"]
            for item in summary["formal_linear_experiments"]] == [10000, 14000, 20000]
    assert [item["episodes"] for item in
            summary["full_pool_lora_reward_control"]["policy_checkpoints"]] == [
                16384, 32768, 65536]
    assert summary["supplemental_failure_boundary"]["id"] == "v5-n8000"


@pytest.mark.parametrize("budget", [10000, 14000])
@pytest.mark.parametrize("method", ["empirical", "prism"])
def test_formal_v5_metrics_match_registry(budget, method):
    summary = _read("results/v6/formal-evaluation-summary.json")
    registry = _read("results/v5/evaluation-registry.json")
    aggregate = next(item for item in summary["formal_linear_experiments"]
                     if item["preference_pairs_per_method"] == budget)
    source = next(item for item in registry["ppo_runs"]
                  if item["preference_pairs"] == budget and item["method"] == method)
    target = aggregate["policies"][method]
    assert target["generation"]["sequence_kl_mc"] == pytest.approx(
        source["metrics"]["generation"]["sequence_kl_mc"])
    assert target["generation"]["mean_response_tokens"] == pytest.approx(
        source["metrics"]["generation"]["mean_response_tokens"])
    assert target["ifeval"]["prompt_strict"] == pytest.approx(
        source["metrics"]["ifeval"]["actor_prompt_strict"])
    assert target["luna_vs_sft"]["win_rate"] == pytest.approx(
        source["metrics"]["luna_vs_sft"]["win_rate"])


@pytest.mark.parametrize("method", ["empirical", "prism"])
def test_formal_v6_metrics_match_registry(method):
    summary = _read("results/v6/formal-evaluation-summary.json")
    registry = _read("results/v6/evaluation-registry.json")
    aggregate = next(item for item in summary["formal_linear_experiments"]
                     if item["preference_pairs_per_method"] == 20000)
    source = next(item for item in registry["ppo_runs"] if item["method"] == method)
    target = aggregate["policies"][method]
    assert target["generation"]["sequence_kl_mc"] == pytest.approx(
        source["metrics"]["sequence_kl"])
    assert target["generation"]["truncation_rate"] == pytest.approx(
        source["metrics"]["truncation_rate"])
    assert target["ifeval"]["prompt_strict"] == pytest.approx(
        source["metrics"]["ifeval_prompt_strict"])
    assert target["ifeval"]["paired_delta_ci95"] == pytest.approx(
        source["metrics"]["ifeval_delta_ci95"])


def test_every_formal_policy_has_complete_external_metrics():
    summary = _read("results/v6/formal-evaluation-summary.json")
    policies = []
    for experiment in summary["formal_linear_experiments"]:
        policies.extend(experiment["policies"].values())
    policies.extend(summary["full_pool_lora_reward_control"]["policy_checkpoints"])
    for policy in policies:
        assert {"win_rate", "ci95"} <= policy["luna_vs_sft"].keys()
        assert {"sequence_kl_mc", "mean_response_tokens", "eos_rate",
                "truncation_rate"} <= policy["generation"].keys()
        assert {"prompt_strict", "instruction_strict", "prompt_loose",
                "instruction_loose", "paired_prompt_strict_delta_vs_sft",
                "paired_delta_ci95"} <= policy["ifeval"].keys()
