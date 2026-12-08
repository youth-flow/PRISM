from copy import deepcopy
from pathlib import Path

import pytest
from types import SimpleNamespace

from prism.graph_dpo.config import load_config
from prism.graph_dpo.evaluation_runtime import IFEVAL_INPUT_SHA256
from prism.graph_dpo.orchestrator import (
    build_plan,
    hash_json,
    make_execution_authorization,
)
from prism.graph_dpo.saltcity import (
    dispatch_manifest,
    make_profile,
    stage_command,
    submit_dispatch,
    validate_gpu_allocation,
    validate_profile,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiment.graph-dpo.yaml"


def setup_contract():
    plan = build_plan(load_config(CONFIG), run_root="/storage/prism/graph-v2")
    authorization = make_execution_authorization(
        plan, stages=plan["topological_order"],
        scopes=["cluster_commands", "cluster_submit", "stage_execute"],
        authority_note="User explicitly authorized the new graph experiment",
        nonce="unit-test-saltcity-0001",
    )
    profile = make_profile(
        account="research", gpu_partition="gpu_a800",
        cpu_partition="q_amd_share", gpu_gres_base="gpu:a800",
        source_dir="/storage/prism/releases/" + "a" * 40,
        container_source_dir="/opt/prism", run_dir="/storage/prism/graph-v2",
        logs_dir="/storage/prism/logs", job_work_dir="/storage/prism/jobs",
        hf_cache_dir="/storage/prism/hf", runtime_cache_dir="/storage/prism/apptainer-cache",
        source_manifest_path="/storage/prism/hf/graph-dpo/source.manifest.json",
        ifeval_input_path="/storage/prism/hf/ifeval/input.jsonl",
        ifeval_official_source_path="/storage/prism/hf/ifeval/source",
        ifeval_nltk_data_path="/storage/prism/hf/ifeval/nltk_data",
        ifeval_assets_manifest_path="/storage/prism/hf/ifeval/assets.manifest.json",
        image_path="/storage/prism/images/runtime.sif", image_sha256="c" * 64,
        plan_path="/storage/prism/graph-v2/plan.json",
        profile_path="/storage/prism/graph-v2/profile.json",
        authorization_path="/storage/prism/graph-v2/authorization.json",
        config_path="/storage/prism/graph-v2/experiment.yaml",
        container_runtime_kind="singularity",
        container_runtime_executable="/usr/local/bin/singularity",
        container_python="python", container_torchrun="torchrun",
        bash_executable="/usr/bin/bash", sha256sum_executable="/usr/bin/sha256sum",
        sbatch_executable="/usr/bin/sbatch", source_commit="a" * 40,
        source_manifest_sha256="b" * 64,
        ifeval_input_sha256=IFEVAL_INPUT_SHA256,
        ifeval_assets_manifest_sha256="d" * 64,
        expected_gpu_model="A800",
    )
    return plan, authorization, profile


def test_strict_array_and_torchrun_command_templates():
    plan, authorization, profile = setup_contract()
    token = authorization["authorization_sha256"]

    rollout = stage_command(
        plan, "candidate_rollout_shards", profile, authorization,
        token=token, confirm_plan_sha256=plan["plan_sha256"],
    )
    assert rollout["submittable"] is True
    assert "--array=0-31%8" in rollout["argv"]
    assert "--gres=gpu:a800:1" in rollout["argv"]
    assert "--export=NONE" in rollout["argv"]
    assert rollout["container"]["cuda_nv"] is True
    assert rollout["container"]["offline"] is True
    assert rollout["container"]["source_bind"].endswith(":/opt/prism:ro")
    assert "--cleanenv" in rollout["host_wrapper_argv"][-1]
    assert "--nv" in rollout["host_wrapper_argv"][-1]
    assert "HF_HUB_OFFLINE=1" in rollout["host_wrapper_argv"][-1]
    assert "HF_HUB_CACHE=/hf" in rollout["host_wrapper_argv"][-1]
    assert '${SLURM_JOB_ID:?}/home:/prism-home' in rollout["host_wrapper_argv"][-1]

    dpo = stage_command(
        plan, "dpo_ours_warmup", profile, authorization,
        token=token, confirm_plan_sha256=plan["plan_sha256"],
    )
    assert "--gres=gpu:a800:4" in dpo["argv"]
    assert dpo["payload_argv"][:3] == [
        "torchrun", "--standalone", "--nproc_per_node=4",
    ]

    graph = stage_command(
        plan, "graph_design_solve", profile, authorization,
        token=token, confirm_plan_sha256=plan["plan_sha256"],
    )
    assert "OMP_NUM_THREADS=1" in graph["host_wrapper_argv"][-1]

    willma = stage_command(
        plan, "willma_design_solve", profile, authorization,
        token=token, confirm_plan_sha256=plan["plan_sha256"],
    )
    assert "OMP_NUM_THREADS=32" in willma["host_wrapper_argv"][-1]

    evaluation = stage_command(
        plan, "evaluation_generate_pi0", profile, authorization,
        token=token, confirm_plan_sha256=plan["plan_sha256"],
    )
    evaluation_wrapper = evaluation["host_wrapper_argv"][-1]
    assert profile["ifeval_assets_manifest_path"] in evaluation_wrapper
    assert profile["ifeval_assets_manifest_sha256"] in evaluation_wrapper
    assert profile["ifeval_input_sha256"] in evaluation_wrapper
    assert profile["ifeval_assets_manifest_path"] not in rollout["host_wrapper_argv"][-1]


def test_gpu_allocation_gate_checks_count_and_model_before_loading():
    plan, _, profile = setup_contract()

    class Cuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def device_count():
            return 4

        @staticmethod
        def get_device_name(index):
            return f"NVIDIA A800 device {index}"

    torch = SimpleNamespace(cuda=Cuda())
    env = {"PRISM_EXPECTED_GPU_COUNT": "4", "PRISM_GPU_MODEL": "A800"}
    assert validate_gpu_allocation(
        plan, "dpo_ours_warmup", profile, environ=env,
        torch_module=torch,
    )["count"] == 4

    env["PRISM_EXPECTED_GPU_COUNT"] = "1"
    try:
        validate_gpu_allocation(
            plan, "dpo_ours_warmup", profile, environ=env,
            torch_module=torch,
        )
    except RuntimeError as error:
        assert "metadata" in str(error)
    else:
        raise AssertionError("GPU allocation mismatch must fail closed")


def test_profile_rejects_ifeval_assets_outside_hf_cache():
    _, _, profile = setup_contract()
    changed = deepcopy(profile)
    changed["ifeval_nltk_data_path"] = "/storage/prism/unbound/nltk"
    changed["profile_sha256"] = hash_json({
        key: value for key, value in changed.items()
        if key != "profile_sha256"
    })
    with pytest.raises(ValueError, match="inside hf_cache_dir"):
        validate_profile(changed)


def test_resumable_dispatch_submits_only_implemented_preflight(tmp_path):
    plan, authorization, profile = setup_contract()
    token = authorization["authorization_sha256"]
    dispatch = dispatch_manifest(
        plan, {}, profile, authorization, token=token,
        confirm_plan_sha256=plan["plan_sha256"],
    )
    assert [row["stage"] for row in dispatch["commands"]] == ["preflight"]
    assert dispatch["jobs_submitted"] is False

    calls = []

    def runner(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(stdout="12345\n")

    state_path = tmp_path / "dispatch-state.json"
    result = submit_dispatch(
        dispatch, plan, profile, authorization, token=token,
        confirm_plan_sha256=plan["plan_sha256"], state_path=state_path,
        runner=runner,
    )
    assert result["submitted"] == [{
        "stage": "preflight", "job_id": "12345",
        "command_sha256": dispatch["commands"][0]["command_sha256"],
    }]
    assert len(calls) == 1
    assert state_path.is_file()

    repeated = submit_dispatch(
        dispatch, plan, profile, authorization, token=token,
        confirm_plan_sha256=plan["plan_sha256"], state_path=state_path,
        runner=runner,
    )
    assert repeated["submitted"] == []
    assert len(calls) == 1

