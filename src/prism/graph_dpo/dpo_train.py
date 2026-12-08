"""Frozen LoRA-DPO recipes for one adaptive and two direct arms.

Every arm consumes exactly N=9,216 preference observations, exposes every
observation for two epochs, and performs 288 optimizer steps. The adaptive
arm alone splits this path into a 32-step uniform warmup and a 256-step
continuation on graph-selected data. Its optimizer and cosine scheduler must
resume at step 32; both baselines train directly from pi_0 for all 288 steps.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import tempfile

from .config import validate
from .orchestrator import (
    hash_json,
    validate_execution_authorization,
    validate_plan,
)
from prism.io import digest, dump


TRL_VERSION = "0.15.2"
PEFT_VERSION = "0.15.2"
OURS_WARMUP = "ours_warmup"
OURS_CONTINUATION = "ours_continuation"
DIRECT_METHODS = ("han_goyal_ma_v2_global", "uniform_global")
RUNS = (OURS_WARMUP, OURS_CONTINUATION, *DIRECT_METHODS)
DPO_STAGE_BY_RUN = {
    OURS_WARMUP: "dpo_ours_warmup",
    OURS_CONTINUATION: "dpo_ours_continuation",
    "han_goyal_ma_v2_global": "dpo_willma_direct",
    "uniform_global": "dpo_uniform_direct",
}
ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = ("adapter_model.safetensors", "adapter_model.bin")


def _sha(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _run_spec(config, run):
    validate(config)
    if run not in RUNS:
        raise ValueError(f"run must be one of {RUNS}")
    dpo = config["dpo"]
    common = dpo["common_schedule"]
    adaptive = dpo["adaptive_ours"]
    direct = dpo["direct_baselines"]
    total = common["total_optimizer_steps_per_arm"]
    if run == OURS_WARMUP:
        return {
            "run": run, "method": "pilot_graph", "phase": "warmup",
            "examples": adaptive["warmup_examples"],
            "optimizer_step_start": 0,
            "optimizer_steps": adaptive["warmup_optimizer_steps"],
            "optimizer_step_end": adaptive["warmup_optimizer_steps"],
            "initialization": "reference_policy", "new_lora_adapter": True,
            "resume_required": False, "is_final": False,
        }
    if run == OURS_CONTINUATION:
        start = adaptive["warmup_optimizer_steps"]
        return {
            "run": run, "method": "pilot_graph", "phase": "adaptive",
            "examples": adaptive["continuation_examples"],
            "optimizer_step_start": start,
            "optimizer_steps": adaptive["continuation_optimizer_steps"],
            "optimizer_step_end": total,
            "initialization": "warmup_checkpoint_with_optimizer_scheduler",
            "new_lora_adapter": False, "resume_required": True,
            "is_final": True,
        }
    return {
        "run": run, "method": run, "phase": "direct",
        "examples": direct["examples"], "optimizer_step_start": 0,
        "optimizer_steps": direct["optimizer_steps"],
        "optimizer_step_end": total, "initialization": "reference_policy",
        "new_lora_adapter": True, "resume_required": False, "is_final": True,
    }


def adapter_save_contract(output_dir):
    """Return the explicit, no-overwrite final-adapter artifact contract."""
    if not isinstance(output_dir, (str, Path)) or not str(output_dir).strip():
        raise ValueError("output_dir must be nonempty")
    root = Path(output_dir)
    return {
        "protocol": "graph_dpo_peft_adapter_save_v1",
        "directory": str(root / "final_adapter"),
        "receipt": str(root / "final_adapter.receipt.json"),
        "required_config": ADAPTER_CONFIG,
        "allowed_weight_files": list(ADAPTER_WEIGHTS),
        "save_after_train_required": True,
        "overwrite": False,
    }


def dpo_recipe(config, run, output_dir):
    """Return the pinned TRL/PEFT recipe for one concrete training run."""
    spec = _run_spec(config, run)
    dpo = config["dpo"]
    common, batch = dpo["common_schedule"], dpo["batch"]
    effective_batch = batch["effective_batch_size"]
    if spec["examples"] % effective_batch:
        raise ValueError("Each DPO run must contain complete effective batches")
    steps_per_epoch = spec["examples"] // effective_batch
    if steps_per_epoch * common["epochs_per_example"] != spec["optimizer_steps"]:
        raise ValueError("Example exposure and optimizer-step accounting disagree")
    if not isinstance(output_dir, (str, Path)) or not str(output_dir).strip():
        raise ValueError("output_dir must be nonempty")
    output_dir = str(Path(output_dir))
    total_steps = common["total_optimizer_steps_per_arm"]
    warmup_steps = dpo["adaptive_ours"]["warmup_optimizer_steps"]
    dpo_kwargs = {
        "output_dir": output_dir, "seed": dpo["seed"], "data_seed": dpo["seed"],
        "beta": dpo["beta"], "loss_type": "sigmoid", "label_smoothing": 0.0,
        "learning_rate": common["learning_rate"], "optim": "adamw_torch",
        "lr_scheduler_type": common["scheduler"],
        "warmup_ratio": common["warmup_ratio"],
        "num_train_epochs": common["epochs_per_example"],
        # The 32-step warmup builds the same full 288-step schedule as every
        # direct run; a callback stops it and continuation restores all state.
        "max_steps": total_steps, "ignore_data_skip": True,
        "per_device_train_batch_size": batch["per_device_train_batch_size"],
        "gradient_accumulation_steps": batch["gradient_accumulation_steps"],
        "max_length": dpo["max_length"],
        "max_prompt_length": dpo["max_prompt_tokens"],
        "max_completion_length": dpo["max_response_tokens"],
        "max_grad_norm": dpo["max_grad_norm"], "bf16": True, "fp16": False,
        "tf32": False, "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "disable_dropout": False, "force_use_ref_model": True,
        "reference_free": False, "sync_ref_model": False,
        "report_to": "none", "save_strategy": "steps",
        "save_steps": warmup_steps, "save_total_limit": 1,
        "save_only_model": False, "logging_steps": 1,
        "remove_unused_columns": False,
    }
    lora = dpo["lora"]
    lora_kwargs = {
        "r": lora["r"], "lora_alpha": lora["alpha"],
        "lora_dropout": lora["dropout"],
        "target_modules": lora["target_modules"],
        "task_type": "CAUSAL_LM", "bias": "none",
    }
    return {
        **spec, "steps_per_epoch": steps_per_epoch,
        "effective_batch_size": effective_batch, "world_size": batch["num_gpus"],
        "planned_total_optimizer_steps": total_steps,
        "stop_after_optimizer_step": spec["optimizer_step_end"],
        "reset_optimizer": False, "reset_scheduler": False,
        "dpo_config_kwargs": dpo_kwargs, "lora_config_kwargs": lora_kwargs,
        "reference_policy": {
            "id": config["model"]["id"], "revision": config["model"]["revision"],
            "frozen": True,
        },
        "final_adapter_save": adapter_save_contract(output_dir) if spec["is_final"] else None,
    }


def instantiate_runtime_configs(config, run, output_dir):
    """Instantiate pinned TRL/PEFT configs through delayed imports."""
    recipe = dpo_recipe(config, run, output_dir)
    try:
        import trl
        import peft
        from trl import DPOConfig
        from peft import LoraConfig
    except ImportError as error:
        raise RuntimeError("Install the pinned project llm extra before DPO execution") from error
    if trl.__version__ != TRL_VERSION or peft.__version__ != PEFT_VERSION:
        raise RuntimeError(
            f"Expected trl=={TRL_VERSION} and peft=={PEFT_VERSION}; "
            f"found trl=={trl.__version__}, peft=={peft.__version__}"
        )
    peft_config = LoraConfig(**recipe["lora_config_kwargs"]) if recipe["new_lora_adapter"] else None
    return DPOConfig(**recipe["dpo_config_kwargs"]), peft_config, recipe


def training_contract(config, *, run, candidate_pool_sha256,
                      selection_manifest_sha256, label_ledger_sha256,
                      warmup_checkpoint_sha256=None):
    """Seal one run's data, initialization and optimizer-step interval."""
    spec = _run_spec(config, run)
    if spec["resume_required"]:
        warmup_sha = _sha(warmup_checkpoint_sha256, "warmup_checkpoint_sha256")
    elif warmup_checkpoint_sha256 is not None:
        raise ValueError("Only ours_continuation may bind a warmup checkpoint")
    else:
        warmup_sha = None
    contract = {
        "protocol": config["protocol"], "run": run, "method": spec["method"],
        "phase": spec["phase"],
        "candidate_pool_sha256": _sha(candidate_pool_sha256, "candidate_pool_sha256"),
        "selection_manifest_sha256": _sha(selection_manifest_sha256, "selection_manifest_sha256"),
        "label_ledger_sha256": _sha(label_ledger_sha256, "label_ledger_sha256"),
        "warmup_checkpoint_sha256": warmup_sha, "examples": spec["examples"],
        "optimizer_step_start": spec["optimizer_step_start"],
        "optimizer_steps": spec["optimizer_steps"],
        "optimizer_step_end": spec["optimizer_step_end"],
        "initialization": spec["initialization"],
        "reference": deepcopy(config["model"]), "dpo": deepcopy(config["dpo"]),
    }
    canonical = json.dumps(contract, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    contract["contract_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return contract


def pilot_contract(config, *, candidate_pool_sha256, pilot_manifest_sha256,
                   pilot_label_ledger_sha256):
    return training_contract(
        config, run=OURS_WARMUP, candidate_pool_sha256=candidate_pool_sha256,
        selection_manifest_sha256=pilot_manifest_sha256,
        label_ledger_sha256=pilot_label_ledger_sha256,
    )


def phase2_contract(config, *, method, candidate_pool_sha256,
                    pilot_checkpoint_sha256, phase2_manifest_sha256,
                    phase2_label_ledger_sha256):
    if method != "pilot_graph":
        raise ValueError("Only pilot_graph has an adaptive continuation")
    return training_contract(
        config, run=OURS_CONTINUATION,
        candidate_pool_sha256=candidate_pool_sha256,
        selection_manifest_sha256=phase2_manifest_sha256,
        label_ledger_sha256=phase2_label_ledger_sha256,
        warmup_checkpoint_sha256=pilot_checkpoint_sha256,
    )


def direct_contract(config, *, method, candidate_pool_sha256,
                    direct_manifest_sha256, direct_label_ledger_sha256):
    if method not in DIRECT_METHODS:
        raise ValueError("Direct contract method must be WillMa or uniform")
    return training_contract(
        config, run=method, candidate_pool_sha256=candidate_pool_sha256,
        selection_manifest_sha256=direct_manifest_sha256,
        label_ledger_sha256=direct_label_ledger_sha256,
    )


def assert_equal_arm_budgets(warmup, continuation, direct_contracts):
    """Verify equal labels, example exposures and optimizer steps per arm."""
    if (not isinstance(warmup, dict) or warmup.get("run") != OURS_WARMUP
            or not isinstance(continuation, dict)
            or continuation.get("run") != OURS_CONTINUATION):
        raise ValueError("The adaptive arm requires sealed warmup and continuation")
    if not isinstance(direct_contracts, dict) or tuple(direct_contracts) != DIRECT_METHODS:
        raise ValueError("Direct contracts must contain WillMa then uniform")
    for contract in (warmup, continuation, *direct_contracts.values()):
        if not isinstance(contract, dict) or not re.fullmatch(
                r"[0-9a-f]{64}", str(contract.get("contract_sha256"))):
            raise ValueError("Every run must have a sealed contract")
    adaptive_labels = warmup["examples"] + continuation["examples"]
    adaptive_steps = warmup["optimizer_steps"] + continuation["optimizer_steps"]
    epochs = warmup["dpo"]["common_schedule"]["epochs_per_example"]
    adaptive_exposures = adaptive_labels * epochs
    pool = warmup["candidate_pool_sha256"]
    if (continuation["candidate_pool_sha256"] != pool
            or warmup["optimizer_step_end"] != continuation["optimizer_step_start"]
            or continuation["optimizer_step_end"] != adaptive_steps
            or continuation["reference"] != warmup["reference"]
            or continuation["dpo"] != warmup["dpo"]):
        raise ValueError("Adaptive warmup and continuation contracts are inconsistent")
    for method, contract in direct_contracts.items():
        direct_epochs = contract["dpo"]["common_schedule"]["epochs_per_example"]
        if (contract.get("run") != method or contract["candidate_pool_sha256"] != pool
                or contract["reference"] != warmup["reference"]
                or contract["dpo"] != warmup["dpo"]
                or contract["examples"] != adaptive_labels
                or contract["optimizer_steps"] != adaptive_steps
                or contract["examples"] * direct_epochs != adaptive_exposures):
            raise ValueError("The three arms do not have equal training budgets")
    return {
        "labels_per_arm": adaptive_labels,
        "example_exposures_per_arm": adaptive_exposures,
        "optimizer_steps_per_arm": adaptive_steps,
    }


def _validated_training_contract(config, run, contract):
    if not isinstance(contract, dict) or contract.get("run") != run:
        raise ValueError("A sealed contract for the requested run is required")
    expected = training_contract(
        config, run=run,
        candidate_pool_sha256=contract.get("candidate_pool_sha256"),
        selection_manifest_sha256=contract.get("selection_manifest_sha256"),
        label_ledger_sha256=contract.get("label_ledger_sha256"),
        warmup_checkpoint_sha256=contract.get("warmup_checkpoint_sha256"),
    )
    if contract != expected:
        raise ValueError("Training contract is mutated or differs from frozen config")
    return expected


def artifact_tree_sha256(path):
    root = Path(path)
    if not root.is_dir():
        raise ValueError("artifact path must be an existing directory")
    files = sorted(item for item in root.rglob("*") if item.is_file())
    if not files:
        raise ValueError("artifact directory is empty")
    value = hashlib.sha256()
    for item in files:
        relative = item.relative_to(root).as_posix().encode("utf-8")
        value.update(len(relative).to_bytes(8, "big"))
        value.update(relative)
        value.update(bytes.fromhex(digest(item)))
    return value.hexdigest()


def validate_warmup_checkpoint(path, *, expected_global_step=32,
                               expected_max_steps=288):
    """Verify a resumable Trainer checkpoint, not merely a PEFT adapter."""
    root = Path(path)
    required = (ADAPTER_CONFIG, "optimizer.pt", "scheduler.pt", "trainer_state.json")
    if not root.is_dir() or any(not (root / name).is_file() for name in required):
        raise ValueError("Warmup checkpoint lacks adapter/optimizer/scheduler/trainer state")
    if len([name for name in ADAPTER_WEIGHTS if (root / name).is_file()]) != 1:
        raise ValueError("Warmup checkpoint must contain exactly one adapter weight file")
    if not list(root.glob("rng_state*.pth")):
        raise ValueError("Warmup checkpoint lacks RNG state")
    state = json.loads((root / "trainer_state.json").read_text(encoding="utf-8"))
    if (state.get("global_step") != expected_global_step
            or state.get("max_steps") != expected_max_steps):
        raise ValueError("Warmup checkpoint has the wrong global/max step")
    return artifact_tree_sha256(root)


def _normal(value):
    return getattr(value, "value", value)


def _attribute(value, name):
    if not hasattr(value, name):
        raise ValueError(f"Runtime object is missing required attribute {name}")
    return _normal(getattr(value, name))


def _base_model_identity(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    configuration = getattr(base, "config", None)
    if configuration is None:
        raise ValueError("Model has no inspectable base configuration")
    return getattr(configuration, "_name_or_path", None), getattr(configuration, "_commit_hash", None)


def _assert_model_identity(model, expected, name):
    if _base_model_identity(model) != (expected["id"], expected["revision"]):
        raise ValueError(f"{name} is not the pinned model id and revision")


def _has_peft_adapter(model):
    configurations = getattr(model, "peft_config", None)
    return isinstance(configurations, dict) and bool(configurations)


def _peft_values(peft_config):
    target = _normal(_attribute(peft_config, "target_modules"))
    if isinstance(target, (set, list, tuple)):
        target = next(iter(target)) if len(target) == 1 else tuple(sorted(target))
    return {
        "r": _attribute(peft_config, "r"),
        "lora_alpha": _attribute(peft_config, "lora_alpha"),
        "lora_dropout": _attribute(peft_config, "lora_dropout"),
        "target_modules": target,
        "task_type": _normal(_attribute(peft_config, "task_type")),
        "bias": _attribute(peft_config, "bias"),
    }


def _assert_peft_config(peft_config, expected, *, expanded_all_linear=False):
    actual = _peft_values(peft_config)
    normalized = dict(expected)
    normalized["task_type"] = _normal(normalized["task_type"])
    if (expanded_all_linear and normalized["target_modules"] == "all-linear"
            and isinstance(actual["target_modules"], tuple) and actual["target_modules"]):
        actual["target_modules"] = "all-linear"
    if actual != normalized:
        raise ValueError("Runtime PEFT configuration differs from frozen LoRA recipe")


def _active_peft_config(model):
    configurations = getattr(model, "peft_config", None)
    active = getattr(model, "active_adapter", None)
    if not isinstance(configurations, dict) or not configurations:
        raise ValueError("Adaptive continuation requires loaded warmup PEFT model")
    if active in configurations:
        return configurations[active]
    if len(configurations) == 1:
        return next(iter(configurations.values()))
    raise ValueError("Policy has no unique active adapter")


_RUNTIME_DPO_KEYS = (
    "seed", "data_seed", "beta", "loss_type", "label_smoothing",
    "learning_rate", "lr_scheduler_type", "warmup_ratio", "num_train_epochs",
    "max_steps", "ignore_data_skip", "per_device_train_batch_size",
    "gradient_accumulation_steps", "max_length", "max_prompt_length",
    "max_completion_length", "max_grad_norm", "bf16", "fp16",
    "force_use_ref_model", "reference_free", "sync_ref_model", "save_strategy",
    "save_steps", "save_total_limit", "save_only_model",
)


def validate_trainer_bindings(config, run, *, contract, dataset_binding,
                              trainer_kwargs, warmup_checkpoint_path=None):
    """Validate actual Trainer inputs against one sealed run contract."""
    sealed = _validated_training_contract(config, run, contract)
    if not isinstance(trainer_kwargs, dict):
        raise ValueError("trainer_kwargs must be a mapping")
    required = {"model", "ref_model", "args", "peft_config", "train_dataset"}
    if not required.issubset(trainer_kwargs):
        raise ValueError("Trainer inputs omit a required model/args/data binding")
    expected_dataset = {
        "candidate_pool_sha256": sealed["candidate_pool_sha256"],
        "selection_manifest_sha256": sealed["selection_manifest_sha256"],
        "label_ledger_sha256": sealed["label_ledger_sha256"],
        "examples": sealed["examples"],
    }
    if dataset_binding != expected_dataset:
        raise ValueError("Materialized dataset binding differs from contract")
    try:
        examples = len(trainer_kwargs["train_dataset"])
    except TypeError as error:
        raise ValueError("train_dataset must expose exact row count") from error
    if examples != sealed["examples"]:
        raise ValueError("train_dataset row count differs from budget")
    args = trainer_kwargs["args"]
    recipe = dpo_recipe(config, run, _attribute(args, "output_dir"))
    for key in _RUNTIME_DPO_KEYS:
        if _attribute(args, key) != recipe["dpo_config_kwargs"][key]:
            raise ValueError(f"Runtime DPO argument {key} differs from recipe")
    policy, reference = trainer_kwargs["model"], trainer_kwargs["ref_model"]
    _assert_model_identity(policy, config["model"], "Policy model")
    _assert_model_identity(reference, config["model"], "Reference model")
    if _has_peft_adapter(reference):
        raise ValueError("Reference model must be the pure pi_0 without a PEFT adapter")
    policy_parameters, reference_parameters = list(policy.parameters()), list(reference.parameters())
    if not policy_parameters or not any(p.requires_grad for p in policy_parameters):
        raise ValueError("Policy model must expose trainable parameters")
    if not reference_parameters or any(p.requires_grad for p in reference_parameters):
        raise ValueError("Reference model must be explicitly frozen")
    expected_peft = recipe["lora_config_kwargs"]
    if recipe["new_lora_adapter"]:
        if warmup_checkpoint_path is not None:
            raise ValueError("Direct/start-policy runs cannot load warmup checkpoint")
        if _has_peft_adapter(policy):
            raise ValueError("Start-policy run must begin from pure pi_0 without an existing adapter")
        _assert_peft_config(trainer_kwargs["peft_config"], expected_peft)
        resume = None
    else:
        if trainer_kwargs["peft_config"] is not None:
            raise ValueError("Continuation must update loaded adapter in place")
        _assert_peft_config(_active_peft_config(policy), expected_peft,
                            expanded_all_linear=True)
        checkpoint_sha = validate_warmup_checkpoint(
            warmup_checkpoint_path,
            expected_global_step=recipe["optimizer_step_start"],
            expected_max_steps=recipe["planned_total_optimizer_steps"],
        )
        if checkpoint_sha != sealed["warmup_checkpoint_sha256"]:
            raise ValueError("Loaded warmup checkpoint tree differs from contract")
        resume = str(Path(warmup_checkpoint_path))
    return {
        "contract_sha256": sealed["contract_sha256"], "run": run,
        "examples": examples, "optimizer_step_start": recipe["optimizer_step_start"],
        "optimizer_step_end": recipe["optimizer_step_end"],
        "resume_from_checkpoint": resume, "reference_frozen": True,
        "final_adapter_save": recipe["final_adapter_save"],
    }


def finalize_trained_adapter(trainer, save_contract):
    """Persist exactly one final PEFT adapter and immutable hash receipt."""
    expected_keys = {
        "protocol", "directory", "receipt", "required_config",
        "allowed_weight_files", "save_after_train_required", "overwrite",
    }
    if (not isinstance(save_contract, dict) or set(save_contract) != expected_keys
            or save_contract.get("protocol") != "graph_dpo_peft_adapter_save_v1"
            or save_contract.get("required_config") != ADAPTER_CONFIG
            or save_contract.get("allowed_weight_files") != list(ADAPTER_WEIGHTS)
            or save_contract.get("save_after_train_required") is not True
            or save_contract.get("overwrite") is not False):
        raise ValueError("Invalid final-adapter save contract")
    target, receipt_path = Path(save_contract["directory"]), Path(save_contract["receipt"])
    if target.exists() or receipt_path.exists():
        raise FileExistsError("Final adapter or receipt already exists; overwrite forbidden")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".graph-dpo-adapter-", dir=target.parent))
    if not hasattr(trainer, "save_model"):
        raise ValueError("Trainer has no save_model finalizer")
    trainer.save_model(str(temporary))
    if not (temporary / ADAPTER_CONFIG).is_file():
        raise RuntimeError("Final adapter is missing adapter_config.json")
    if len([name for name in ADAPTER_WEIGHTS if (temporary / name).is_file()]) != 1:
        raise RuntimeError("Final adapter must contain exactly one weight file")
    tree_sha256 = artifact_tree_sha256(temporary)
    temporary.replace(target)
    receipt = {
        "protocol": save_contract["protocol"], "directory": str(target),
        "tree_sha256": tree_sha256,
        "files": {
            item.relative_to(target).as_posix(): digest(item)
            for item in sorted(target.rglob("*")) if item.is_file()
        },
    }
    dump(receipt_path, receipt)
    return receipt


def validate_dpo_execution_authorization(config, run, *, execution_plan,
                                         execution_authorization,
                                         authorization_token,
                                         confirm_plan_sha256):
    """Bind DPO activation to the frozen config, DAG, stage and user token."""
    _run_spec(config, run)
    validate_plan(execution_plan)
    frozen = {key: deepcopy(value) for key, value in config.items()
              if not key.startswith("_")}
    if execution_plan.get("config_sha256") != hash_json(frozen):
        raise PermissionError("DPO activation plan is bound to a different config")
    stage = DPO_STAGE_BY_RUN[run]
    specs = [value for value in execution_plan["stages"]
             if value.get("stage") == stage]
    if (len(specs) != 1 or specs[0].get("run") != run
            or stage not in execution_plan.get("dpo_stages", [])):
        raise PermissionError("DPO run/stage binding changed")
    validate_execution_authorization(
        execution_plan, execution_authorization, token=authorization_token,
        confirm_plan_sha256=confirm_plan_sha256, stage=stage,
        required_scope="stage_execute",
    )
    return {
        "stage": stage, "run": run,
        "plan_sha256": execution_plan["plan_sha256"],
        "config_sha256": execution_plan["config_sha256"],
        "authorization_sha256": execution_authorization["authorization_sha256"],
    }


def create_dpo_trainer(config, run, *, execution_authorized=False,
                       execution_plan=None, execution_authorization=None,
                       authorization_token=None, confirm_plan_sha256=None,
                       contract=None,
                       dataset_binding=None, warmup_checkpoint_path=None,
                       **trainer_kwargs):
    """Create a contract-bound Trainer under an external activation manifest.

    ``execution_authorized=True`` is retained only as a fail-closed legacy
    argument.  A mutable boolean or a mutation of the frozen plan-only config
    is never sufficient authority.
    """
    if execution_plan is None or execution_authorization is None:
        raise PermissionError(
            "DPO execution requires a hash-bound external authorization; "
            "the legacy execution_authorized boolean is insufficient"
        )
    activation = validate_dpo_execution_authorization(
        config, run, execution_plan=execution_plan,
        execution_authorization=execution_authorization,
        authorization_token=authorization_token,
        confirm_plan_sha256=confirm_plan_sha256,
    )
    validation = validate_trainer_bindings(
        config, run, contract=contract, dataset_binding=dataset_binding,
        trainer_kwargs=trainer_kwargs,
        warmup_checkpoint_path=warmup_checkpoint_path,
    )
    try:
        import trl
        from trl import DPOTrainer
        from transformers import TrainerCallback
    except ImportError as error:
        raise RuntimeError("Install pinned project llm extra before DPO execution") from error
    if trl.__version__ != TRL_VERSION:
        raise RuntimeError(f"Expected trl=={TRL_VERSION}, found {trl.__version__}")
    if run == OURS_WARMUP:
        stop_step = validation["optimizer_step_end"]

        class StopAtWarmupBoundary(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step >= stop_step:
                    control.should_training_stop = True
                return control

        trainer_kwargs["callbacks"] = [
            *trainer_kwargs.get("callbacks", []), StopAtWarmupBoundary()
        ]
    trainer = DPOTrainer(**trainer_kwargs)
    trainer.prism_training_contract_sha256 = validation["contract_sha256"]
    trainer.prism_execution_authorization_sha256 = activation["authorization_sha256"]
    trainer.prism_execution_plan_sha256 = activation["plan_sha256"]
    trainer.prism_run = run
    trainer.prism_optimizer_step_end = validation["optimizer_step_end"]
    trainer.prism_resume_from_checkpoint = validation["resume_from_checkpoint"]
    trainer.prism_final_adapter_save_contract = validation["final_adapter_save"]
    return trainer


def train_bound_run(trainer):
    """Train the sealed interval and publish artifacts once under torchrun.

    ``Trainer`` saves its ordinary checkpoints on the world process zero.  The
    explicit PRISM validation/final-adapter publication must follow the same
    rule; otherwise four ranks race to create the immutable directory.  Every
    rank waits before validation and again after publication, then reads the
    rank-zero receipt so callers observe the same artifact identity.
    """
    _sha(getattr(trainer, "prism_training_contract_sha256", None),
         "prism_training_contract_sha256")
    run = getattr(trainer, "prism_run", None)
    result = trainer.train(
        resume_from_checkpoint=getattr(trainer, "prism_resume_from_checkpoint", None)
    )
    state = getattr(trainer, "state", None)
    expected_end = getattr(trainer, "prism_optimizer_step_end", None)
    if state is None or getattr(state, "global_step", None) != expected_end:
        raise RuntimeError("Trainer stopped at wrong optimizer step")
    accelerator = getattr(trainer, "accelerator", None)

    def barrier():
        if accelerator is not None and hasattr(accelerator, "wait_for_everyone"):
            accelerator.wait_for_everyone()

    main = (trainer.is_world_process_zero()
            if hasattr(trainer, "is_world_process_zero") else True)
    barrier()
    if run == OURS_WARMUP:
        checkpoint = Path(trainer.args.output_dir) / f"checkpoint-{expected_end}"
        checkpoint_sha = validate_warmup_checkpoint(checkpoint) if main else None
        barrier()
        if not main:
            checkpoint_sha = validate_warmup_checkpoint(checkpoint)
        return {
            "run": run, "train_result": result, "warmup_checkpoint": str(checkpoint),
            "warmup_checkpoint_sha256": checkpoint_sha,
        }
    save_contract = getattr(trainer, "prism_final_adapter_save_contract", None)
    receipt = finalize_trained_adapter(trainer, save_contract) if main else None
    barrier()
    if not main:
        receipt_path = Path(save_contract["receipt"])
        if not receipt_path.is_file():
            raise RuntimeError("Rank-zero final adapter receipt is missing")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (receipt.get("protocol") != save_contract["protocol"]
                or artifact_tree_sha256(save_contract["directory"])
                   != receipt.get("tree_sha256")):
            raise RuntimeError("Rank-zero final adapter receipt changed")
    return {"run": run, "train_result": result, "adapter_receipt": receipt}


def train_and_save_bound_adapter(trainer):
    """Compatibility alias restricted to final runs."""
    if getattr(trainer, "prism_run", None) == OURS_WARMUP:
        raise ValueError("Warmup must produce resumable checkpoint, not final adapter")
    return train_bound_run(trainer)
