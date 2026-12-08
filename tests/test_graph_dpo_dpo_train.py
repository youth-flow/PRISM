import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from prism.graph_dpo.dpo_train import (
    DIRECT_METHODS,
    OURS_CONTINUATION,
    OURS_WARMUP,
    adapter_save_contract,
    artifact_tree_sha256,
    assert_equal_arm_budgets,
    create_dpo_trainer,
    direct_contract,
    dpo_recipe,
    finalize_trained_adapter,
    phase2_contract,
    pilot_contract,
    validate_trainer_bindings,
    validate_dpo_execution_authorization,
    validate_warmup_checkpoint,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiment.graph-dpo.yaml"


def config():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


class Parameter:
    def __init__(self, requires_grad):
        self.requires_grad = requires_grad


class Model:
    def __init__(self, *, frozen=False, peft=None):
        c = config()["model"]
        self.config = SimpleNamespace(_name_or_path=c["id"], _commit_hash=c["revision"])
        self._parameters = [Parameter(not frozen)]
        if peft is not None:
            self.peft_config = {"default": peft}
            self.active_adapter = "default"

    def parameters(self):
        return iter(self._parameters)

    def get_base_model(self):
        return self


class Peft:
    r = 16
    lora_alpha = 32
    lora_dropout = 0.05
    target_modules = "all-linear"
    task_type = "CAUSAL_LM"
    bias = "none"


class InjectedPeft(Peft):
    target_modules = {"q_proj", "k_proj", "v_proj", "o_proj"}


def args_for(c, run, output_dir):
    return SimpleNamespace(**dpo_recipe(c, run, output_dir)["dpo_config_kwargs"])


def dataset_binding(contract):
    return {
        "candidate_pool_sha256": contract["candidate_pool_sha256"],
        "selection_manifest_sha256": contract["selection_manifest_sha256"],
        "label_ledger_sha256": contract["label_ledger_sha256"],
        "examples": contract["examples"],
    }


def make_warmup_checkpoint(path, *, global_step=32, max_steps=288):
    path.mkdir()
    (path / "adapter_config.json").write_text("{}", encoding="utf-8")
    (path / "adapter_model.safetensors").write_bytes(b"pilot")
    (path / "optimizer.pt").write_bytes(b"optimizer")
    (path / "scheduler.pt").write_bytes(b"scheduler")
    (path / "rng_state.pth").write_bytes(b"rng")
    (path / "trainer_state.json").write_text(
        json.dumps({"global_step": global_step, "max_steps": max_steps}),
        encoding="utf-8",
    )
    return path


def test_all_arms_have_equal_labels_exposures_and_optimizer_steps(tmp_path):
    c = config()
    recipes = {
        run: dpo_recipe(c, run, tmp_path / run)
        for run in (OURS_WARMUP, OURS_CONTINUATION, *DIRECT_METHODS)
    }
    warmup, continuation = recipes[OURS_WARMUP], recipes[OURS_CONTINUATION]
    assert (warmup["examples"], warmup["optimizer_steps"]) == (1024, 32)
    assert (continuation["examples"], continuation["optimizer_steps"]) == (8192, 256)
    for run in DIRECT_METHODS:
        assert (recipes[run]["examples"], recipes[run]["optimizer_steps"]) == (9216, 288)
    assert warmup["optimizer_step_end"] == continuation["optimizer_step_start"] == 32
    assert continuation["optimizer_step_end"] == 288
    for recipe in recipes.values():
        args = recipe["dpo_config_kwargs"]
        assert args["learning_rate"] == 3e-6
        assert args["lr_scheduler_type"] == "cosine"
        assert args["warmup_ratio"] == .05
        assert args["max_steps"] == 288
        assert args["num_train_epochs"] == 2
        assert recipe["reset_optimizer"] is recipe["reset_scheduler"] is False
    assert warmup["final_adapter_save"] is None
    assert continuation["final_adapter_save"] == adapter_save_contract(tmp_path / OURS_CONTINUATION)


def test_sealed_contracts_prove_equal_per_arm_budgets():
    c = config()
    warmup = pilot_contract(
        c, candidate_pool_sha256="1" * 64,
        pilot_manifest_sha256="2" * 64, pilot_label_ledger_sha256="3" * 64,
    )
    continuation = phase2_contract(
        c, method="pilot_graph", candidate_pool_sha256="1" * 64,
        pilot_checkpoint_sha256="4" * 64,
        phase2_manifest_sha256="5" * 64, phase2_label_ledger_sha256="6" * 64,
    )
    direct = {
        method: direct_contract(
            c, method=method, candidate_pool_sha256="1" * 64,
            direct_manifest_sha256=f"{index + 7:064x}",
            direct_label_ledger_sha256="9" * 64,
        )
        for index, method in enumerate(DIRECT_METHODS)
    }
    assert assert_equal_arm_budgets(warmup, continuation, direct) == {
        "labels_per_arm": 9216,
        "example_exposures_per_arm": 18432,
        "optimizer_steps_per_arm": 288,
    }
    with pytest.raises(ValueError, match="adaptive continuation"):
        phase2_contract(
            c, method="uniform_global", candidate_pool_sha256="1" * 64,
            pilot_checkpoint_sha256="4" * 64,
            phase2_manifest_sha256="5" * 64, phase2_label_ledger_sha256="6" * 64,
        )


def test_start_policy_runs_use_new_lora_and_no_warmup_checkpoint(tmp_path):
    c = config()
    for run in (OURS_WARMUP, *DIRECT_METHODS):
        recipe = dpo_recipe(c, run, tmp_path / run)
        kwargs = {
            "model": Model(), "ref_model": Model(frozen=True),
            "args": args_for(c, run, tmp_path / run), "peft_config": Peft(),
            "train_dataset": list(range(recipe["examples"])),
        }
        contract = (
            pilot_contract(
                c, candidate_pool_sha256="1" * 64,
                pilot_manifest_sha256="2" * 64,
                pilot_label_ledger_sha256="3" * 64,
            ) if run == OURS_WARMUP else direct_contract(
                c, method=run, candidate_pool_sha256="1" * 64,
                direct_manifest_sha256="2" * 64,
                direct_label_ledger_sha256="3" * 64,
            )
        )
        receipt = validate_trainer_bindings(
            c, run, contract=contract, dataset_binding=dataset_binding(contract),
            trainer_kwargs=kwargs,
        )
        assert receipt["optimizer_step_start"] == 0
        assert receipt["resume_from_checkpoint"] is None


def test_start_policy_and_reference_reject_hidden_pilot_adapters(tmp_path):
    c = config()
    run = "han_goyal_ma_v2_global"
    contract = direct_contract(
        c, method=run, candidate_pool_sha256="1" * 64,
        direct_manifest_sha256="2" * 64,
        direct_label_ledger_sha256="3" * 64,
    )
    base = {
        "model": Model(), "ref_model": Model(frozen=True),
        "args": args_for(c, run, tmp_path / run), "peft_config": Peft(),
        "train_dataset": list(range(9216)),
    }
    hidden_policy = dict(base, model=Model(peft=InjectedPeft()))
    with pytest.raises(ValueError, match="pure pi_0"):
        validate_trainer_bindings(
            c, run, contract=contract, dataset_binding=dataset_binding(contract),
            trainer_kwargs=hidden_policy,
        )
    hidden_reference = dict(base, ref_model=Model(frozen=True, peft=InjectedPeft()))
    with pytest.raises(ValueError, match="Reference model.*pure pi_0"):
        validate_trainer_bindings(
            c, run, contract=contract, dataset_binding=dataset_binding(contract),
            trainer_kwargs=hidden_reference,
        )


def test_continuation_requires_optimizer_scheduler_and_rng_state(tmp_path):
    c = config()
    checkpoint = make_warmup_checkpoint(tmp_path / "checkpoint-32")
    sha = validate_warmup_checkpoint(checkpoint)
    contract = phase2_contract(
        c, method="pilot_graph", candidate_pool_sha256="1" * 64,
        pilot_checkpoint_sha256=sha,
        phase2_manifest_sha256="2" * 64, phase2_label_ledger_sha256="3" * 64,
    )
    kwargs = {
        "model": Model(peft=InjectedPeft()), "ref_model": Model(frozen=True),
        "args": args_for(c, OURS_CONTINUATION, tmp_path / "continuation"),
        "peft_config": None, "train_dataset": list(range(8192)),
    }
    receipt = validate_trainer_bindings(
        c, OURS_CONTINUATION, contract=contract,
        dataset_binding=dataset_binding(contract), trainer_kwargs=kwargs,
        warmup_checkpoint_path=checkpoint,
    )
    assert receipt["optimizer_step_start"] == 32
    assert receipt["optimizer_step_end"] == 288
    assert receipt["resume_from_checkpoint"] == str(checkpoint)
    (checkpoint / "scheduler.pt").unlink()
    with pytest.raises(ValueError, match="optimizer/scheduler"):
        validate_trainer_bindings(
            c, OURS_CONTINUATION, contract=contract,
            dataset_binding=dataset_binding(contract), trainer_kwargs=kwargs,
            warmup_checkpoint_path=checkpoint,
        )


def test_plan_only_entry_fails_before_optional_imports():
    with pytest.raises(PermissionError, match="hash-bound"):
        create_dpo_trainer(config(), OURS_WARMUP, execution_authorized=True)


def test_external_authorization_activates_without_mutating_frozen_config():
    from prism.graph_dpo.orchestrator import (
        build_plan,
        make_execution_authorization,
    )

    c = config()
    assert c["execution"]["allow_training"] is False
    plan = build_plan(c)
    authorization = make_execution_authorization(
        plan, stages=["dpo_ours_warmup"], scopes=["stage_execute"],
        authority_note="User explicitly authorized the new graph experiment",
        nonce="dpo-activation-test-0001",
    )
    value = validate_dpo_execution_authorization(
        c, OURS_WARMUP, execution_plan=plan,
        execution_authorization=authorization,
        authorization_token=authorization["authorization_sha256"],
        confirm_plan_sha256=plan["plan_sha256"],
    )
    assert value["stage"] == "dpo_ours_warmup"
    assert c["execution"]["allow_training"] is False


def test_final_adapter_is_saved_hashed_and_never_overwritten(tmp_path):
    class Trainer:
        def save_model(self, path):
            target = Path(path)
            (target / "adapter_config.json").write_text("{}", encoding="utf-8")
            (target / "adapter_model.safetensors").write_bytes(b"weights")

    contract = adapter_save_contract(tmp_path / "run")
    receipt = finalize_trained_adapter(Trainer(), contract)
    assert receipt["tree_sha256"] == artifact_tree_sha256(contract["directory"])
    assert json.loads(Path(contract["receipt"]).read_text(encoding="utf-8")) == receipt
    with pytest.raises(FileExistsError, match="overwrite"):
        finalize_trained_adapter(Trainer(), contract)


@pytest.mark.parametrize("run", ["pilot", "phase2", "", None])
def test_recipe_rejects_unknown_run(run, tmp_path):
    with pytest.raises(ValueError, match="run"):
        dpo_recipe(config(), run, tmp_path)
