"""Frozen LoRA-DPO recipes and cross-arm fairness contracts.

This module intentionally performs no model loading at import time.  The
committed graph-DPO configuration remains plan-only; the delayed runtime
entrypoint fails closed until a separate execution authorization is bound.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import tempfile

from .config import validate
from prism.io import digest, dump


TRL_VERSION = "0.15.2"
PEFT_VERSION = "0.15.2"
PHASE2_METHODS = (
    "pilot_graph",
    "han_goyal_ma_v2_global",
    "uniform_global",
)
ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = ("adapter_model.safetensors", "adapter_model.bin")


def _sha(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _stage(config, stage):
    validate(config)
    if stage not in ("pilot", "phase2"):
        raise ValueError("stage must be pilot or phase2")
    return config["dpo"][stage]


def dpo_recipe(config, stage, output_dir):
    """Return JSON-safe TRL and PEFT kwargs without importing either package."""
    schedule = _stage(config, stage)
    dpo = config["dpo"]
    batch = dpo["batch"]
    examples = (
        config["budget"]["pilot_preferences"]
        if stage == "pilot" else config["budget"]["acquisition_preferences"]
    )
    effective_batch = batch["effective_batch_size"]
    if examples % effective_batch:
        raise ValueError("Each DPO phase must contain complete effective batches")
    steps_per_epoch = examples // effective_batch
    optimizer_steps = steps_per_epoch * schedule["epochs"]
    if not isinstance(output_dir, (str, Path)) or not str(output_dir).strip():
        raise ValueError("output_dir must be nonempty")
    output_dir = str(Path(output_dir))

    dpo_kwargs = {
        "output_dir": output_dir,
        "seed": dpo["seed"],
        "data_seed": dpo["seed"],
        "beta": dpo["beta"],
        "loss_type": "sigmoid",
        "label_smoothing": 0.0,
        "learning_rate": schedule["learning_rate"],
        "optim": "adamw_torch",
        "lr_scheduler_type": schedule["scheduler"],
        "warmup_ratio": schedule["warmup_ratio"],
        "num_train_epochs": schedule["epochs"],
        "per_device_train_batch_size": batch["per_device_train_batch_size"],
        "gradient_accumulation_steps": batch["gradient_accumulation_steps"],
        "max_length": dpo["max_length"],
        "max_prompt_length": dpo["max_prompt_tokens"],
        "max_completion_length": dpo["max_response_tokens"],
        "max_grad_norm": dpo["max_grad_norm"],
        "bf16": True,
        "fp16": False,
        "tf32": False,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "disable_dropout": False,
        # An explicit, separately loaded pi_0 is required for both stages.
        # In particular, phase 2 must not silently use the pilot as reference.
        "force_use_ref_model": True,
        "reference_free": False,
        "sync_ref_model": False,
        "report_to": "none",
        "save_strategy": "no",
        "logging_steps": 1,
        "remove_unused_columns": False,
    }
    lora = dpo["lora"]
    lora_kwargs = {
        "r": lora["r"],
        "lora_alpha": lora["alpha"],
        "lora_dropout": lora["dropout"],
        "target_modules": lora["target_modules"],
        "task_type": "CAUSAL_LM",
        "bias": "none",
    }
    return {
        "stage": stage,
        "expected_examples": examples,
        "steps_per_epoch": steps_per_epoch,
        "optimizer_steps": optimizer_steps,
        "reset_optimizer": bool(schedule.get("reset_optimizer", stage == "phase2")),
        "world_size": batch["num_gpus"],
        "effective_batch_size": effective_batch,
        "dpo_config_kwargs": dpo_kwargs,
        "lora_config_kwargs": lora_kwargs,
        "reference_policy": {
            "id": config["model"]["id"],
            "revision": config["model"]["revision"],
            "frozen": True,
        },
        # Checkpointing during the short run stays disabled, but completion is
        # not allowed to rely on Trainer's implicit save behaviour.  The
        # contract-bound finalizer below must persist and hash the one adapter.
        "final_adapter_save": adapter_save_contract(output_dir),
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


def instantiate_runtime_configs(config, stage, output_dir):
    """Instantiate pinned TRL/PEFT configs through delayed imports."""
    recipe = dpo_recipe(config, stage, output_dir)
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
    # Pilot wraps the pinned base model with a new adapter.  Phase 2 receives
    # the already-loaded pilot PeftModel and must continue that adapter in
    # place; passing another LoraConfig would re-wrap it.
    peft_config = (
        LoraConfig(**recipe["lora_config_kwargs"])
        if stage == "pilot" else None
    )
    return DPOConfig(**recipe["dpo_config_kwargs"]), peft_config, recipe


def phase2_contract(
    config,
    *,
    method,
    candidate_pool_sha256,
    pilot_checkpoint_sha256,
    phase2_manifest_sha256,
    phase2_label_ledger_sha256,
):
    """Create the immutable per-arm contract; only selection may differ."""
    validate(config)
    if method not in PHASE2_METHODS or method not in config["methods"]["names"]:
        raise ValueError("Unknown phase-2 acquisition method")
    contract = {
        "protocol": config["protocol"],
        "stage": "phase2",
        "method": method,
        "candidate_pool_sha256": _sha(candidate_pool_sha256, "candidate_pool_sha256"),
        "pilot_checkpoint_sha256": _sha(pilot_checkpoint_sha256, "pilot_checkpoint_sha256"),
        "selection_manifest_sha256": _sha(phase2_manifest_sha256, "phase2_manifest_sha256"),
        "label_ledger_sha256": _sha(phase2_label_ledger_sha256, "phase2_label_ledger_sha256"),
        "examples": config["budget"]["acquisition_preferences"],
        "initialization": config["methods"]["final_initialization"],
        "training_data": config["methods"]["phase2_training_data"],
        "optimizer_reset": config["dpo"]["phase2"]["reset_optimizer"],
        "reference": deepcopy(config["model"]),
        "dpo": deepcopy(config["dpo"]),
    }
    canonical = json.dumps(contract, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    contract["contract_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return contract


def pilot_contract(
    config,
    *,
    candidate_pool_sha256,
    pilot_manifest_sha256,
    pilot_label_ledger_sha256,
):
    """Create the immutable shared-pilot training contract."""
    validate(config)
    contract = {
        "protocol": config["protocol"],
        "stage": "pilot",
        "method": "shared_pilot",
        "candidate_pool_sha256": _sha(candidate_pool_sha256, "candidate_pool_sha256"),
        "selection_manifest_sha256": _sha(pilot_manifest_sha256, "pilot_manifest_sha256"),
        "label_ledger_sha256": _sha(
            pilot_label_ledger_sha256, "pilot_label_ledger_sha256"
        ),
        "examples": config["budget"]["pilot_preferences"],
        "initialization": "reference_policy",
        "training_data": "pilot_only",
        "reference": deepcopy(config["model"]),
        "dpo": deepcopy(config["dpo"]),
    }
    canonical = json.dumps(contract, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    contract["contract_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return contract


def _validated_training_contract(config, stage, contract):
    if not isinstance(contract, dict):
        raise ValueError("A sealed training contract is required")
    if stage == "pilot":
        expected = pilot_contract(
            config,
            candidate_pool_sha256=contract.get("candidate_pool_sha256"),
            pilot_manifest_sha256=contract.get("selection_manifest_sha256"),
            pilot_label_ledger_sha256=contract.get("label_ledger_sha256"),
        )
    else:
        expected = phase2_contract(
            config,
            method=contract.get("method"),
            candidate_pool_sha256=contract.get("candidate_pool_sha256"),
            pilot_checkpoint_sha256=contract.get("pilot_checkpoint_sha256"),
            phase2_manifest_sha256=contract.get("selection_manifest_sha256"),
            phase2_label_ledger_sha256=contract.get("label_ledger_sha256"),
        )
    if contract != expected:
        raise ValueError("Training contract is mutated or does not match the frozen config")
    return expected


def artifact_tree_sha256(path):
    """Hash a checkpoint tree by relative path and file bytes."""
    root = Path(path)
    if not root.is_dir():
        raise ValueError("checkpoint path must be an existing directory")
    files = sorted(item for item in root.rglob("*") if item.is_file())
    if not files:
        raise ValueError("checkpoint directory is empty")
    value = hashlib.sha256()
    for item in files:
        relative = item.relative_to(root).as_posix().encode("utf-8")
        value.update(len(relative).to_bytes(8, "big"))
        value.update(relative)
        value.update(bytes.fromhex(digest(item)))
    return value.hexdigest()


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
    name = getattr(configuration, "_name_or_path", None)
    revision = getattr(configuration, "_commit_hash", None)
    return name, revision


def _assert_model_identity(model, expected, name):
    identity = _base_model_identity(model)
    if identity != (expected["id"], expected["revision"]):
        raise ValueError(f"{name} is not the pinned model id and revision")


def _peft_values(peft_config):
    target = _normal(_attribute(peft_config, "target_modules"))
    if isinstance(target, (set, list, tuple)):
        target = next(iter(target)) if len(target) == 1 else tuple(sorted(target))
    task = _normal(_attribute(peft_config, "task_type"))
    return {
        "r": _attribute(peft_config, "r"),
        "lora_alpha": _attribute(peft_config, "lora_alpha"),
        "lora_dropout": _attribute(peft_config, "lora_dropout"),
        "target_modules": target,
        "task_type": task,
        "bias": _attribute(peft_config, "bias"),
    }


def _assert_peft_config(peft_config, expected, *, allow_expanded_all_linear=False):
    actual = _peft_values(peft_config)
    normalized = dict(expected)
    normalized["task_type"] = _normal(normalized["task_type"])
    if (allow_expanded_all_linear
            and normalized.get("target_modules") == "all-linear"
            and isinstance(actual.get("target_modules"), tuple)
            and actual["target_modules"]
            and all(isinstance(name, str) and name for name in actual["target_modules"])):
        # PEFT 0.15.2 expands the ``all-linear`` shorthand in place while
        # injecting the pilot adapter.  The phase-2 checkpoint tree hash binds
        # that expanded module set; compare the remaining LoRA fields here.
        actual["target_modules"] = "all-linear"
    if actual != normalized:
        raise ValueError("Runtime PEFT configuration differs from the frozen LoRA recipe")


def _active_peft_config(model):
    configurations = getattr(model, "peft_config", None)
    active = getattr(model, "active_adapter", None)
    if not isinstance(configurations, dict) or not configurations:
        raise ValueError("Phase-2 policy must be a loaded PEFT pilot model")
    if active in configurations:
        return configurations[active]
    if len(configurations) == 1:
        return next(iter(configurations.values()))
    raise ValueError("Phase-2 policy has no unique active pilot adapter")


_RUNTIME_DPO_KEYS = (
    "seed", "data_seed", "beta", "loss_type", "label_smoothing",
    "learning_rate", "lr_scheduler_type", "warmup_ratio", "num_train_epochs",
    "per_device_train_batch_size", "gradient_accumulation_steps", "max_length",
    "max_prompt_length", "max_completion_length", "max_grad_norm", "bf16", "fp16",
    "force_use_ref_model", "reference_free", "sync_ref_model",
)


def validate_trainer_bindings(
    config,
    stage,
    *,
    contract,
    dataset_binding,
    trainer_kwargs,
    pilot_checkpoint_path=None,
):
    """Validate actual Trainer inputs against one sealed training contract.

    Phase 2 continues the already-loaded pilot adapter in place, so it must
    pass ``peft_config=None``.  Re-wrapping a merged pilot with a new adapter
    would save only the phase-2 delta and make the final adapter unreloadable
    from the pinned reference checkpoint.
    """
    _stage(config, stage)
    sealed = _validated_training_contract(config, stage, contract)
    if not isinstance(trainer_kwargs, dict):
        raise ValueError("trainer_kwargs must be a mapping")
    required = {"model", "ref_model", "args", "peft_config", "train_dataset"}
    if not required.issubset(trainer_kwargs):
        raise ValueError("Trainer inputs must include model, ref_model, args, peft_config, and train_dataset")

    expected_dataset = {
        "candidate_pool_sha256": sealed["candidate_pool_sha256"],
        "selection_manifest_sha256": sealed["selection_manifest_sha256"],
        "label_ledger_sha256": sealed["label_ledger_sha256"],
        "examples": sealed["examples"],
    }
    if dataset_binding != expected_dataset:
        raise ValueError("Materialized dataset binding does not match the training contract")
    try:
        examples = len(trainer_kwargs["train_dataset"])
    except TypeError as error:
        raise ValueError("train_dataset must expose its exact row count") from error
    if examples != sealed["examples"]:
        raise ValueError("train_dataset row count differs from the frozen budget")

    args = trainer_kwargs["args"]
    output_dir = _attribute(args, "output_dir")
    recipe = dpo_recipe(config, stage, output_dir)
    for key in _RUNTIME_DPO_KEYS:
        if _attribute(args, key) != recipe["dpo_config_kwargs"][key]:
            raise ValueError(f"Runtime DPO argument {key} differs from the frozen recipe")

    policy = trainer_kwargs["model"]
    reference = trainer_kwargs["ref_model"]
    _assert_model_identity(policy, config["model"], "Policy model")
    _assert_model_identity(reference, config["model"], "Reference model")
    try:
        policy_parameters = list(policy.parameters())
    except (AttributeError, TypeError) as error:
        raise ValueError("Policy model parameters are not inspectable") from error
    if not policy_parameters or not any(parameter.requires_grad for parameter in policy_parameters):
        raise ValueError("Policy model must expose trainable parameters")
    try:
        reference_parameters = list(reference.parameters())
    except (AttributeError, TypeError) as error:
        raise ValueError("Reference model parameters are not inspectable") from error
    if not reference_parameters or any(parameter.requires_grad for parameter in reference_parameters):
        raise ValueError("Reference model must be explicitly frozen")

    expected_peft = recipe["lora_config_kwargs"]
    if stage == "pilot":
        if pilot_checkpoint_path is not None:
            raise ValueError("Pilot training cannot initialize from a pilot checkpoint")
        _assert_peft_config(trainer_kwargs["peft_config"], expected_peft)
    else:
        if trainer_kwargs["peft_config"] is not None:
            raise ValueError("Phase-2 must continue the loaded pilot adapter without re-wrapping PEFT")
        _assert_peft_config(
            _active_peft_config(policy), expected_peft,
            allow_expanded_all_linear=True,
        )
        checkpoint = artifact_tree_sha256(pilot_checkpoint_path)
        if checkpoint != sealed["pilot_checkpoint_sha256"]:
            raise ValueError("Loaded pilot checkpoint tree does not match the phase-2 contract")
    return {
        "contract_sha256": sealed["contract_sha256"],
        "stage": stage,
        "examples": examples,
        "reference_frozen": True,
        "policy_base": deepcopy(config["model"]),
        "final_adapter_save": recipe["final_adapter_save"],
    }


def finalize_trained_adapter(trainer, save_contract):
    """Persist exactly one final PEFT adapter and an immutable hash receipt."""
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
    target = Path(save_contract["directory"])
    receipt_path = Path(save_contract["receipt"])
    if target.exists() or receipt_path.exists():
        raise FileExistsError("Final adapter or receipt already exists; overwrite is forbidden")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".graph-dpo-adapter-", dir=target.parent))
    if not hasattr(trainer, "save_model"):
        raise ValueError("Trainer has no save_model finalizer")
    trainer.save_model(str(temporary))
    if not (temporary / ADAPTER_CONFIG).is_file():
        raise RuntimeError("Final adapter is missing adapter_config.json")
    weights = [name for name in ADAPTER_WEIGHTS if (temporary / name).is_file()]
    if len(weights) != 1:
        raise RuntimeError("Final adapter must contain exactly one recognized weight file")
    tree_sha256 = artifact_tree_sha256(temporary)
    temporary.replace(target)
    receipt = {
        "protocol": save_contract["protocol"],
        "directory": str(target),
        "tree_sha256": tree_sha256,
        "files": {
            item.relative_to(target).as_posix(): digest(item)
            for item in sorted(target.rglob("*")) if item.is_file()
        },
    }
    dump(receipt_path, receipt)
    return receipt


def train_and_save_bound_adapter(trainer):
    """Run one contract-bound Trainer and immediately persist its adapter."""
    contract_sha256 = getattr(trainer, "prism_training_contract_sha256", None)
    save_contract = getattr(trainer, "prism_final_adapter_save_contract", None)
    _sha(contract_sha256, "prism_training_contract_sha256")
    if not hasattr(trainer, "train"):
        raise ValueError("Trainer has no train entrypoint")
    train_result = trainer.train()
    adapter_receipt = finalize_trained_adapter(trainer, save_contract)
    return {
        "contract_sha256": contract_sha256,
        "train_result": train_result,
        "adapter_receipt": adapter_receipt,
    }


def assert_only_selection_differs(contracts):
    """Reject any three-arm difference outside method and selected manifest."""
    if not isinstance(contracts, dict) or tuple(contracts) != PHASE2_METHODS:
        raise ValueError("contracts must contain the three methods in frozen order")
    normalized = []
    for method, original in contracts.items():
        if not isinstance(original, dict) or original.get("method") != method:
            raise ValueError("Contract key and embedded method disagree")
        value = deepcopy(original)
        value.pop("method", None)
        value.pop("selection_manifest_sha256", None)
        value.pop("contract_sha256", None)
        normalized.append(value)
    if normalized[1:] != normalized[:-1]:
        raise ValueError("Phase-2 contracts differ outside acquisition selection")
    return True


def create_dpo_trainer(
    config,
    stage,
    *,
    execution_authorized=False,
    contract=None,
    dataset_binding=None,
    pilot_checkpoint_path=None,
    **trainer_kwargs,
):
    """Create only a contract-bound Trainer after separate authorization."""
    _stage(config, stage)
    if not execution_authorized or config["execution"]["allow_training"] is not True:
        raise PermissionError("DPO execution is not authorized by the committed plan-only config")
    validation = validate_trainer_bindings(
        config,
        stage,
        contract=contract,
        dataset_binding=dataset_binding,
        trainer_kwargs=trainer_kwargs,
        pilot_checkpoint_path=pilot_checkpoint_path,
    )
    try:
        import trl
        from trl import DPOTrainer
    except ImportError as error:
        raise RuntimeError("Install the pinned project llm extra before DPO execution") from error
    if trl.__version__ != TRL_VERSION:
        raise RuntimeError(f"Expected trl=={TRL_VERSION}, found {trl.__version__}")
    trainer = DPOTrainer(**trainer_kwargs)
    # Callers must use this exact contract with ``finalize_trained_adapter``
    # after ``train``; no periodic checkpoint can silently stand in for it.
    trainer.prism_training_contract_sha256 = validation["contract_sha256"]
    trainer.prism_final_adapter_save_contract = validation["final_adapter_save"]
    return trainer
