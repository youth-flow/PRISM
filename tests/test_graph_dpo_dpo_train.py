from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from prism.graph_dpo.dpo_train import (
    PHASE2_METHODS,
    adapter_save_contract,
    artifact_tree_sha256,
    assert_only_selection_differs,
    create_dpo_trainer,
    dpo_recipe,
    finalize_trained_adapter,
    phase2_contract,
    pilot_contract,
    validate_trainer_bindings,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiment.graph-dpo.yaml"
SHA = "a" * 64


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
    # PEFT 0.15.2 expands the all-linear shorthand during adapter injection.
    target_modules = {"q_proj", "k_proj", "v_proj", "o_proj"}


def args_for(c, stage, output_dir):
    values = dpo_recipe(c, stage, output_dir)["dpo_config_kwargs"]
    return SimpleNamespace(**values)


def dataset_binding(contract):
    return {
        "candidate_pool_sha256": contract["candidate_pool_sha256"],
        "selection_manifest_sha256": contract["selection_manifest_sha256"],
        "label_ledger_sha256": contract["label_ledger_sha256"],
        "examples": contract["examples"],
    }


def test_pilot_and_phase2_recipes_freeze_lora_batch_and_optimizer_steps(tmp_path):
    c = config()
    pilot = dpo_recipe(c, "pilot", tmp_path / "pilot")
    phase2 = dpo_recipe(c, "phase2", tmp_path / "phase2")
    assert pilot["expected_examples"] == 1024
    assert pilot["steps_per_epoch"] == 16
    assert pilot["optimizer_steps"] == 48
    assert phase2["expected_examples"] == 8192
    assert phase2["steps_per_epoch"] == 128
    assert phase2["optimizer_steps"] == 256
    assert phase2["reset_optimizer"]
    assert pilot["effective_batch_size"] == phase2["effective_batch_size"] == 64
    assert pilot["lora_config_kwargs"] == phase2["lora_config_kwargs"] == {
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": "all-linear",
        "task_type": "CAUSAL_LM",
        "bias": "none",
    }
    assert pilot["dpo_config_kwargs"]["learning_rate"] == 5e-6
    assert phase2["dpo_config_kwargs"]["learning_rate"] == 3e-6
    assert pilot["dpo_config_kwargs"]["loss_type"] == "sigmoid"
    assert pilot["dpo_config_kwargs"]["beta"] == 0.1
    assert pilot["dpo_config_kwargs"]["max_prompt_length"] == 2048
    assert pilot["dpo_config_kwargs"]["max_completion_length"] == 512
    assert pilot["dpo_config_kwargs"]["max_length"] == 2560
    assert pilot["dpo_config_kwargs"]["force_use_ref_model"] is True
    assert pilot["dpo_config_kwargs"]["reference_free"] is False
    assert pilot["dpo_config_kwargs"]["sync_ref_model"] is False
    assert pilot["dpo_config_kwargs"]["bf16"]
    assert not pilot["dpo_config_kwargs"]["fp16"]
    assert pilot["final_adapter_save"] == adapter_save_contract(tmp_path / "pilot")
    assert pilot["final_adapter_save"]["save_after_train_required"] is True


def test_three_arm_contract_allows_only_method_and_selection_manifest_to_differ():
    c = config()
    contracts = {}
    for index, method in enumerate(PHASE2_METHODS):
        contracts[method] = phase2_contract(
            c,
            method=method,
            candidate_pool_sha256=SHA,
            pilot_checkpoint_sha256="b" * 64,
            phase2_manifest_sha256=f"{index + 1:064x}",
            phase2_label_ledger_sha256="c" * 64,
        )
    assert assert_only_selection_differs(contracts)
    broken = deepcopy(contracts)
    broken["uniform_global"]["dpo"]["phase2"]["learning_rate"] = 9e-6
    with pytest.raises(ValueError, match="outside acquisition"):
        assert_only_selection_differs(broken)


def test_plan_only_trainer_entry_fails_before_importing_optional_llm_dependencies():
    with pytest.raises(PermissionError, match="plan-only"):
        create_dpo_trainer(config(), "pilot", execution_authorized=True)


def test_pilot_runtime_validates_reference_peft_dataset_and_contract(tmp_path):
    c = config()
    contract = pilot_contract(
        c,
        candidate_pool_sha256="1" * 64,
        pilot_manifest_sha256="2" * 64,
        pilot_label_ledger_sha256="3" * 64,
    )
    kwargs = {
        "model": Model(),
        "ref_model": Model(frozen=True),
        "args": args_for(c, "pilot", tmp_path / "pilot"),
        "peft_config": Peft(),
        "train_dataset": list(range(1024)),
    }
    receipt = validate_trainer_bindings(
        c,
        "pilot",
        contract=contract,
        dataset_binding=dataset_binding(contract),
        trainer_kwargs=kwargs,
    )
    assert receipt["contract_sha256"] == contract["contract_sha256"]
    assert receipt["reference_frozen"] is True

    broken = dict(kwargs)
    broken["ref_model"] = Model(frozen=False)
    with pytest.raises(ValueError, match="explicitly frozen"):
        validate_trainer_bindings(
            c, "pilot", contract=contract,
            dataset_binding=dataset_binding(contract), trainer_kwargs=broken,
        )

    broken = dict(kwargs)
    broken["model"] = Model(frozen=True)
    with pytest.raises(ValueError, match="trainable parameters"):
        validate_trainer_bindings(
            c, "pilot", contract=contract,
            dataset_binding=dataset_binding(contract), trainer_kwargs=broken,
        )


def test_phase2_continues_exact_pilot_adapter_without_peft_rewrap(tmp_path):
    c = config()
    pilot = tmp_path / "loaded-pilot"
    pilot.mkdir()
    (pilot / "adapter_config.json").write_text("{}", encoding="utf-8")
    (pilot / "adapter_model.safetensors").write_bytes(b"pilot")
    contract = phase2_contract(
        c,
        method="pilot_graph",
        candidate_pool_sha256="1" * 64,
        pilot_checkpoint_sha256=artifact_tree_sha256(pilot),
        phase2_manifest_sha256="2" * 64,
        phase2_label_ledger_sha256="3" * 64,
    )
    kwargs = {
        "model": Model(peft=InjectedPeft()),
        "ref_model": Model(frozen=True),
        "args": args_for(c, "phase2", tmp_path / "phase2"),
        "peft_config": None,
        "train_dataset": list(range(8192)),
    }
    validate_trainer_bindings(
        c, "phase2", contract=contract,
        dataset_binding=dataset_binding(contract), trainer_kwargs=kwargs,
        pilot_checkpoint_path=pilot,
    )

    rewrapped = dict(kwargs, peft_config=Peft())
    with pytest.raises(ValueError, match="without re-wrapping"):
        validate_trainer_bindings(
            c, "phase2", contract=contract,
            dataset_binding=dataset_binding(contract), trainer_kwargs=rewrapped,
            pilot_checkpoint_path=pilot,
        )
    (pilot / "adapter_model.safetensors").write_bytes(b"different")
    with pytest.raises(ValueError, match="checkpoint tree"):
        validate_trainer_bindings(
            c, "phase2", contract=contract,
            dataset_binding=dataset_binding(contract), trainer_kwargs=kwargs,
            pilot_checkpoint_path=pilot,
        )


def test_runtime_rejects_dataset_or_dpo_drift(tmp_path):
    c = config()
    contract = pilot_contract(
        c,
        candidate_pool_sha256="1" * 64,
        pilot_manifest_sha256="2" * 64,
        pilot_label_ledger_sha256="3" * 64,
    )
    kwargs = {
        "model": Model(), "ref_model": Model(frozen=True),
        "args": args_for(c, "pilot", tmp_path / "pilot"),
        "peft_config": Peft(), "train_dataset": list(range(1024)),
    }
    bad_binding = dataset_binding(contract)
    bad_binding["selection_manifest_sha256"] = "4" * 64
    with pytest.raises(ValueError, match="dataset binding"):
        validate_trainer_bindings(
            c, "pilot", contract=contract, dataset_binding=bad_binding,
            trainer_kwargs=kwargs,
        )
    kwargs["args"].beta = 0.2
    with pytest.raises(ValueError, match="argument beta"):
        validate_trainer_bindings(
            c, "pilot", contract=contract,
            dataset_binding=dataset_binding(contract), trainer_kwargs=kwargs,
        )


def test_final_adapter_is_explicitly_saved_hashed_and_never_overwritten(tmp_path):
    class Trainer:
        def save_model(self, path):
            target = Path(path)
            (target / "adapter_config.json").write_text("{}", encoding="utf-8")
            (target / "adapter_model.safetensors").write_bytes(b"weights")

    contract = adapter_save_contract(tmp_path / "run")
    receipt = finalize_trained_adapter(Trainer(), contract)
    assert receipt["tree_sha256"] == artifact_tree_sha256(contract["directory"])
    stored = json.loads(Path(contract["receipt"]).read_text(encoding="utf-8"))
    assert stored == receipt
    with pytest.raises(FileExistsError, match="overwrite"):
        finalize_trained_adapter(Trainer(), contract)


@pytest.mark.parametrize("stage", ["", "final", None])
def test_recipe_rejects_unknown_stage(stage, tmp_path):
    with pytest.raises(ValueError, match="stage"):
        dpo_recipe(config(), stage, tmp_path)
