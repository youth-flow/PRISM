from pathlib import Path
from types import SimpleNamespace

from prism.graph_dpo.config import load_config
from prism.graph_dpo.orchestrator import (
    build_plan,
    make_execution_authorization,
)
from prism.graph_dpo.saltcity import (
    dispatch_manifest,
    make_profile,
    stage_command,
    submit_dispatch,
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
        source_manifest_sha256="b" * 64, expected_gpu_model="A800",
    )
    return plan, authorization, profile


def test_strict_array_and_torchrun_command_templates():
    plan, authorization, profile = setup_contract()
    token = authorization["authorization_sha256"]

    rollout = stage_command(
        plan, "candidate_rollout_shards", profile, authorization,
        token=token, confirm_plan_sha256=plan["plan_sha256"],
    )
    assert rollout["submittable"] is False
    assert "scientific runtime adapter missing" in rollout["blocked_reason"]
    assert "--array=0-31%8" in rollout["argv"]
    assert "--gres=gpu:a800:1" in rollout["argv"]
    assert "--export=NONE" in rollout["argv"]
    assert rollout["container"]["cuda_nv"] is True
    assert rollout["container"]["offline"] is True
    assert rollout["container"]["source_bind"].endswith(":/opt/prism:ro")
    assert "--cleanenv" in rollout["host_wrapper_argv"][-1]
    assert "--nv" in rollout["host_wrapper_argv"][-1]
    assert "HF_HUB_OFFLINE=1" in rollout["host_wrapper_argv"][-1]
    assert '${SLURM_JOB_ID:?}/home:/prism-home' in rollout["host_wrapper_argv"][-1]

    dpo = stage_command(
        plan, "dpo_ours_warmup", profile, authorization,
        token=token, confirm_plan_sha256=plan["plan_sha256"],
    )
    assert "--gres=gpu:a800:4" in dpo["argv"]
    assert dpo["payload_argv"][:3] == [
        "torchrun", "--standalone", "--nproc_per_node=4",
    ]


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

