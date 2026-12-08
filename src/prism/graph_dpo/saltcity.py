"""Saltcity command planning and resumable submission for graph-DPO.

Dry-run command generation is the default.  ``submit_dispatch`` is the only
function that invokes ``sbatch``; callers must pass a plan-bound authorization
with the separate ``cluster_submit`` scope.  Paid API work is never part of
this adapter and ``--export=NONE`` prevents credentials from leaking into
compute jobs.
"""

from copy import deepcopy
import hashlib
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess

from prism.io import digest
from prism.v3.artifacts import read_json, write_json

from .config import load_config
from .orchestrator import (
    hash_json,
    make_stage_receipt,
    ready_stages,
    stage_admission,
    validate_execution_authorization,
    validate_plan,
)


PROFILE_PROTOCOL = "graph_dpo_saltcity_profile_v2"
DISPATCH_PROTOCOL = "graph_dpo_saltcity_dispatch_v1"
STATE_PROTOCOL = "graph_dpo_saltcity_state_v1"
_SAFE = re.compile(r"[A-Za-z0-9_.-]+\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_COMMIT = re.compile(r"[0-9a-f]{40}\Z")
_GRES = re.compile(r"gpu(?::[A-Za-z0-9_-]+)?\Z")


def _absolute_posix(value, name):
    if not isinstance(value, str) or not value.startswith("/"):
        raise ValueError(f"{name} must be an absolute Saltcity POSIX path")
    path = PurePosixPath(value)
    if ".." in path.parts or str(path) != value.rstrip("/"):
        raise ValueError(f"{name} must be a normalized absolute POSIX path")
    return value


def validate_profile(profile):
    """Validate a secret-free, immutable Saltcity release profile."""
    if not isinstance(profile, dict):
        raise ValueError("Saltcity profile must be a mapping")
    expected = {key: value for key, value in profile.items()
                if key != "profile_sha256"}
    if (profile.get("protocol") != PROFILE_PROTOCOL
            or profile.get("profile_sha256") != hash_json(expected)):
        raise ValueError("Saltcity profile hash changed")
    for key in ("account", "gpu_partition", "cpu_partition"):
        if not isinstance(profile.get(key), str) or not _SAFE.fullmatch(profile[key]):
            raise ValueError(f"Invalid Saltcity {key}")
    if (profile["cpu_partition"] == profile["gpu_partition"]
            or profile["cpu_partition"].startswith("FILL_")):
        raise ValueError("CPU and GPU partitions must be distinct verified partitions")
    if not isinstance(profile.get("gpu_gres_base"), str) or not _GRES.fullmatch(
            profile["gpu_gres_base"]):
        raise ValueError("gpu_gres_base must be gpu or gpu:TYPE without a count")
    for key in (
        "source_dir", "container_source_dir", "run_dir", "logs_dir",
        "job_work_dir", "hf_cache_dir", "source_manifest_path",
        "ifeval_input_path", "ifeval_official_source_path",
        "ifeval_nltk_data_path", "ifeval_assets_manifest_path",
        "runtime_cache_dir", "image_path",
        "plan_path", "profile_path", "authorization_path", "config_path",
        "container_runtime_executable", "bash_executable",
        "sha256sum_executable", "sbatch_executable",
    ):
        _absolute_posix(profile.get(key), key)
    continuation_paths = (
        profile.get("continuation_source_run_dir"),
        profile.get("continuation_source_release_dir"),
    )
    if any(value is not None for value in continuation_paths):
        if any(value is None for value in continuation_paths):
            raise ValueError("Both continuation source paths are required together")
        _absolute_posix(continuation_paths[0], "continuation_source_run_dir")
        _absolute_posix(continuation_paths[1], "continuation_source_release_dir")
    source = PurePosixPath(profile["source_dir"])
    if PurePosixPath(profile["authorization_path"]).is_relative_to(source):
        raise ValueError("Execution authorization must stay outside the immutable source release")
    if profile["container_source_dir"] != "/opt/prism":
        raise ValueError("The immutable source must be mounted read-only at /opt/prism")
    run_dir = PurePosixPath(profile["run_dir"])
    if continuation_paths[0] is not None:
        old_run = PurePosixPath(continuation_paths[0])
        old_release = PurePosixPath(continuation_paths[1])
        if (old_run == run_dir or old_run.is_relative_to(run_dir)
                or run_dir.is_relative_to(old_run)
                or old_release == source or old_release.is_relative_to(source)
                or source.is_relative_to(old_release)):
            raise ValueError("Continuation source paths must not overlap the new run/release")
    for key in ("plan_path", "profile_path", "authorization_path", "config_path"):
        if not PurePosixPath(profile[key]).is_relative_to(run_dir):
            raise ValueError(f"{key} must stay inside the read-write run_dir mount")
    hf_cache = PurePosixPath(profile["hf_cache_dir"])
    for key in (
        "source_manifest_path", "ifeval_input_path",
        "ifeval_official_source_path", "ifeval_nltk_data_path",
        "ifeval_assets_manifest_path",
    ):
        if not PurePosixPath(profile[key]).is_relative_to(hf_cache):
            raise ValueError(f"{key} must stay inside hf_cache_dir")
    if profile.get("container_runtime_kind") not in {"apptainer", "singularity"}:
        raise ValueError("container_runtime_kind must be apptainer or singularity")
    if (profile.get("container_python") != "python"
            or profile.get("container_torchrun") != "torchrun"):
        raise ValueError("Use the pinned image's python and torchrun entry points")
    if not _SHA256.fullmatch(str(profile.get("image_sha256"))):
        raise ValueError("image_sha256 must be a SHA-256 digest")
    if (not isinstance(profile.get("expected_gpu_model"), str)
            or not _SAFE.fullmatch(profile["expected_gpu_model"])):
        raise ValueError("expected_gpu_model must be a safe identifier")
    if not _COMMIT.fullmatch(str(profile.get("source_commit"))):
        raise ValueError("source_commit must be a full Git commit")
    if not _SHA256.fullmatch(str(profile.get("source_manifest_sha256"))):
        raise ValueError("source_manifest_sha256 must be a SHA-256 digest")
    if not _SHA256.fullmatch(str(profile.get("ifeval_assets_manifest_sha256"))):
        raise ValueError("ifeval_assets_manifest_sha256 must be a SHA-256 digest")
    from .evaluation_runtime import IFEVAL_INPUT_SHA256
    if profile.get("ifeval_input_sha256") != IFEVAL_INPUT_SHA256:
        raise ValueError("ifeval_input_sha256 must bind the frozen official input")
    if profile.get("export_policy") != "NONE":
        raise ValueError("Saltcity graph jobs must use --export=NONE")
    return profile


def make_profile(*, account, gpu_partition, cpu_partition, gpu_gres_base,
                 source_dir, container_source_dir, run_dir, logs_dir,
                 job_work_dir, hf_cache_dir, source_manifest_path,
                 ifeval_input_path, ifeval_official_source_path,
                 ifeval_nltk_data_path, ifeval_assets_manifest_path,
                 runtime_cache_dir,
                 image_path, image_sha256, plan_path, authorization_path,
                 profile_path, config_path, container_runtime_kind,
                 container_runtime_executable, container_python,
                 container_torchrun, bash_executable, sha256sum_executable,
                 sbatch_executable, source_commit, source_manifest_sha256,
                 ifeval_input_sha256, ifeval_assets_manifest_sha256,
                 expected_gpu_model, continuation_source_run_dir=None,
                 continuation_source_release_dir=None):
    value = {
        "protocol": PROFILE_PROTOCOL,
        "account": account, "gpu_partition": gpu_partition,
        "cpu_partition": cpu_partition, "gpu_gres_base": gpu_gres_base,
        "source_dir": source_dir, "container_source_dir": container_source_dir,
        "run_dir": run_dir, "logs_dir": logs_dir,
        "job_work_dir": job_work_dir, "hf_cache_dir": hf_cache_dir,
        "source_manifest_path": source_manifest_path,
        "ifeval_input_path": ifeval_input_path,
        "ifeval_official_source_path": ifeval_official_source_path,
        "ifeval_nltk_data_path": ifeval_nltk_data_path,
        "ifeval_assets_manifest_path": ifeval_assets_manifest_path,
        "runtime_cache_dir": runtime_cache_dir,
        "image_path": image_path, "image_sha256": image_sha256,
        "plan_path": plan_path, "profile_path": profile_path,
        "authorization_path": authorization_path,
        "config_path": config_path,
        "container_runtime_kind": container_runtime_kind,
        "container_runtime_executable": container_runtime_executable,
        "container_python": container_python,
        "container_torchrun": container_torchrun,
        "bash_executable": bash_executable,
        "sha256sum_executable": sha256sum_executable,
        "sbatch_executable": sbatch_executable,
        "source_commit": source_commit,
        "source_manifest_sha256": source_manifest_sha256,
        "ifeval_input_sha256": ifeval_input_sha256,
        "ifeval_assets_manifest_sha256": ifeval_assets_manifest_sha256,
        "expected_gpu_model": expected_gpu_model,
        "export_policy": "NONE",
    }
    if continuation_source_run_dir is not None:
        value["continuation_source_run_dir"] = continuation_source_run_dir
        value["continuation_source_release_dir"] = continuation_source_release_dir
    value["profile_sha256"] = hash_json(value)
    return validate_profile(value)


def _gres(base, count):
    return f"{base}:{count}"


def _hours(value):
    if type(value) not in (int, float) or value <= 0 or value != int(value):
        raise ValueError("Saltcity time_hours must be a positive whole number")
    return f"{int(value):02d}:00:00"


def _stage_spec(plan, stage):
    matches = [value for value in plan["stages"] if value["stage"] == stage]
    if len(matches) != 1:
        raise ValueError(f"Unknown graph-DPO stage: {stage}")
    return matches[0]


def validate_gpu_allocation(plan, stage, profile, *, environ=None,
                            torch_module=None):
    """Fail before model loading if Slurm exposed the wrong GPU allocation."""
    spec = _stage_spec(plan, stage)
    resource = spec["resource"]
    expected_count = (
        resource.get("gpus_per_task", 0)
        if resource["class"] == "gpu_array" else resource.get("gpus", 0)
    )
    if expected_count == 0:
        return {"count": 0, "models": []}
    source = __import__("os").environ if environ is None else environ
    advertised = source.get("PRISM_EXPECTED_GPU_COUNT")
    advertised_model = source.get("PRISM_GPU_MODEL")
    if (advertised != str(expected_count)
            or advertised_model != profile["expected_gpu_model"]):
        raise RuntimeError("Container GPU allocation metadata is absent or changed")
    if torch_module is None:
        import torch as torch_module
    if (not torch_module.cuda.is_available()
            or torch_module.cuda.device_count() != expected_count):
        raise RuntimeError(
            f"Expected exactly {expected_count} visible CUDA device(s)"
        )
    expected_model = re.sub(
        r"[^a-z0-9]", "", profile["expected_gpu_model"].lower(),
    )
    models = [torch_module.cuda.get_device_name(index)
              for index in range(expected_count)]
    if (not expected_model
            or any(expected_model not in re.sub(
                r"[^a-z0-9]", "", model.lower(),
            ) for model in models)):
        raise RuntimeError(
            "Visible CUDA model differs from the frozen Saltcity profile"
        )
    return {"count": expected_count, "models": models}


def _runtime_argv(plan, spec, profile, authorization_token):
    common = [
        "-m", "prism.graph_dpo", "stage",
        "--plan", profile["plan_path"], "--stage", spec["stage"],
        "--config", profile["config_path"],
        "--profile", profile["profile_path"],
        "--authorization", profile["authorization_path"],
        "--authorization-token", authorization_token,
        "--confirm-plan-sha256", plan["plan_sha256"], "--execute",
        "--receipts-dir", str(PurePosixPath(plan["run_root"]) / "receipts"),
    ]
    resource = spec["resource"]
    if resource["class"] == "gpu_distributed":
        return [
            profile["container_torchrun"], "--standalone",
            f"--nproc_per_node={resource['launcher']['nproc_per_node']}",
            *common,
        ]
    argv = [profile["container_python"], *common]
    if resource["class"] == "gpu_array":
        argv.extend(["--slurm-array-index-env", "SLURM_ARRAY_TASK_ID"])
    return argv


def _container_wrapper(spec, profile, payload):
    """Build a host-side verifier plus pinned, offline container command."""
    resource = spec["resource"]
    gpu_count = (resource.get("gpus_per_task", 0)
                 if resource["class"] == "gpu_array" else resource.get("gpus", 0))
    cpus = resource["cpus_per_task"]
    workers = resource.get("workers", 1) if not gpu_count else gpu_count
    threads = max(1, cpus // max(1, workers))
    jobroot = f"{profile['job_work_dir']}/${{SLURM_JOB_ID:?}}"
    source = profile["source_dir"]
    container_source = profile["container_source_dir"]
    cache_variable = ("APPTAINER_CACHEDIR"
                      if profile["container_runtime_kind"] == "apptainer"
                      else "SINGULARITY_CACHEDIR")
    tmp_variable = ("APPTAINER_TMPDIR"
                    if profile["container_runtime_kind"] == "apptainer"
                    else "SINGULARITY_TMPDIR")
    opts = [
        profile["container_runtime_executable"], "exec", "--cleanenv", "--no-home",
        "--bind", f"{source}:{container_source}:ro",
        "--bind", f"{profile['run_dir']}:{profile['run_dir']}",
        "--bind", f"{profile['hf_cache_dir']}:/hf",
        "--pwd", container_source,
        "--env", "HOME=/prism-home", "--env", "XDG_CACHE_HOME=/prism-home/.cache",
        "--env", f"PYTHONPATH={container_source}/src", "--env", "HF_HOME=/hf",
        "--env", "HF_HUB_CACHE=/hf",
        "--env", "TMPDIR=/prism-tmp", "--env", "HF_HUB_OFFLINE=1",
        "--env", "TRANSFORMERS_OFFLINE=1", "--env", "TOKENIZERS_PARALLELISM=false",
        "--env", f"OMP_NUM_THREADS={threads}",
        "--env", f"OPENBLAS_NUM_THREADS={threads}",
        "--env", f"MKL_NUM_THREADS={threads}",
        "--env", f"PRISM_EXPECTED_GPU_COUNT={gpu_count}",
        "--env", f"PRISM_GPU_MODEL={profile['expected_gpu_model']}",
    ]
    if spec["stage"] == "candidate_pool_handoff_import":
        old_run = profile.get("continuation_source_run_dir")
        old_release = profile.get("continuation_source_release_dir")
        if old_run is None or old_release is None:
            raise ValueError("Candidate-pool handoff requires read-only source binds")
        opts.extend([
            "--bind", f"{old_run}:{old_run}:ro",
            "--bind", f"{old_release}:{old_release}:ro",
        ])
    if gpu_count:
        opts.append("--nv")
    # SLURM_* variables exist even with --export=NONE.  They are the only
    # host variables forwarded through cleanenv; no API credential is copied.
    container_line = shlex.join(opts)
    # These two bind sources contain the Slurm job id and therefore must be
    # expanded by the host shell rather than single-quoted by shlex.join.
    container_line += f' --bind "{jobroot}/home:/prism-home"'
    container_line += f' --bind "{jobroot}/tmp:/prism-tmp"'
    container_line += ' --env "SLURM_JOB_ID=${SLURM_JOB_ID:?}"'
    if resource["class"] == "gpu_array":
        container_line += ' --env "SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID:?}"'
    container_line += " " + shlex.quote(profile["image_path"])
    container_line += " " + shlex.join(payload)

    sha = profile["sha256sum_executable"]
    checks = [
        "set -euo pipefail",
        "umask 027",
        f"test \"$(cat {shlex.quote(source + '/.source.commit')})\" = {shlex.quote(profile['source_commit'])}",
        f"printf '%s  %s\\n' {shlex.quote(profile['source_manifest_sha256'])} {shlex.quote(source + '/.source.sha256')} | {shlex.quote(sha)} --check --status",
        f"(cd {shlex.quote(source)} && {shlex.quote(sha)} --check --status .source.sha256)",
        f"printf '%s  %s\\n' {shlex.quote(profile['image_sha256'])} {shlex.quote(profile['image_path'])} | {shlex.quote(sha)} --check --status",
    ]
    if spec["phase"] == "evaluation":
        checks.extend([
            f"printf '%s  %s\\n' "
            f"{shlex.quote(profile['ifeval_input_sha256'])} "
            f"{shlex.quote(profile['ifeval_input_path'])} | "
            f"{shlex.quote(sha)} --check --status",
            f"printf '%s  %s\\n' "
            f"{shlex.quote(profile['ifeval_assets_manifest_sha256'])} "
            f"{shlex.quote(profile['ifeval_assets_manifest_path'])} | "
            f"{shlex.quote(sha)} --check --status"
        ])
    script = "; ".join([*checks,
        f"test ! -e \"{jobroot}\"",
        f"mkdir -p \"{jobroot}/home\" \"{jobroot}/tmp\"",
        f"export {cache_variable}={shlex.quote(profile['runtime_cache_dir'])}",
        f"export {tmp_variable}=\"{jobroot}/tmp\"",
        "unset OPENAI_API_KEY APPTAINERENV_OPENAI_API_KEY SINGULARITYENV_OPENAI_API_KEY",
        "exec " + container_line,
    ])
    return [profile["bash_executable"], "-lc", script], script


def stage_command(plan, stage, profile, authorization, *, token,
                  confirm_plan_sha256, dependency_job_ids=None):
    """Return one strict ``sbatch`` argv without executing it."""
    validate_plan(plan)
    validate_profile(profile)
    if not PurePosixPath(plan["run_root"]).is_relative_to(PurePosixPath(profile["run_dir"])):
        raise ValueError("Plan run_root must stay inside the profile run_dir mount")
    validate_execution_authorization(
        plan, authorization, token=token,
        confirm_plan_sha256=confirm_plan_sha256, stage=stage,
        required_scope="cluster_commands",
    )
    spec = _stage_spec(plan, stage)
    resource = spec["resource"]
    if resource["class"] == "manual_offline_import":
        return {
            "stage": stage, "kind": "manual", "submittable": False,
            "blocked_reason": spec.get("external_gate", "manual offline import"),
            "dependency_placeholders": list(spec["dependencies"]),
        }
    dependencies = {} if dependency_job_ids is None else dependency_job_ids
    if (not isinstance(dependencies, dict)
            or any(key not in spec["dependencies"] for key in dependencies)
            or any(not re.fullmatch(r"[1-9][0-9]*", str(value))
                   for value in dependencies.values())):
        raise ValueError("dependency_job_ids must map declared dependencies to numeric job IDs")

    if resource["class"] == "gpu_array":
        nodes = resource["nodes_per_task"]
        ntasks = resource["ntasks_per_task"]
        cpus = resource["cpus_per_task"]
        memory = resource["memory_gib_per_task"]
        hours = resource["time_hours_per_task"]
        gpu_count = resource["gpus_per_task"]
    else:
        nodes = resource["nodes"]
        ntasks = resource["ntasks"]
        cpus = resource["cpus_per_task"]
        memory = resource["memory_gib"]
        hours = resource["time_hours"]
        gpu_count = resource["gpus"]
    log_suffix = "%A_%a" if resource["class"] == "gpu_array" else "%j"
    argv = [
        profile["sbatch_executable"], "--parsable", "--export=NONE",
        f"--account={profile['account']}", f"--nodes={nodes}",
        f"--ntasks={ntasks}", f"--cpus-per-task={cpus}",
        f"--mem={memory}G", f"--time={_hours(hours)}",
        f"--chdir={profile['source_dir']}", f"--job-name=prism-graph-{stage}",
        f"--output={profile['logs_dir']}/%x-{log_suffix}.out",
        f"--error={profile['logs_dir']}/%x-{log_suffix}.err",
    ]
    if gpu_count:
        argv.extend([
            f"--partition={profile['gpu_partition']}",
            f"--gres={_gres(profile['gpu_gres_base'], gpu_count)}",
        ])
    else:
        argv.append(f"--partition={profile['cpu_partition']}")
    if resource["class"] == "gpu_array":
        argv.append(f"--array={resource['array']['slurm_expression']}")
    if dependencies:
        ordered = [str(dependencies[name]) for name in spec["dependencies"]
                   if name in dependencies]
        argv.append("--dependency=afterok:" + ":".join(ordered))
    payload = _runtime_argv(plan, spec, profile, token)
    host_wrapper, wrapper_script = _container_wrapper(spec, profile, payload)
    argv.append("--wrap=" + shlex.join(host_wrapper))
    missing = spec["executor"]["status"] != "available"
    value = {
        "stage": stage, "kind": "sbatch", "argv": argv,
        "shell_preview": shlex.join(argv),
        "payload_argv": payload,
        "host_wrapper_argv": host_wrapper,
        "container": {
            "runtime": profile["container_runtime_executable"],
            "image_path": profile["image_path"],
            "image_sha256": profile["image_sha256"],
            "source_bind": f"{profile['source_dir']}:{profile['container_source_dir']}:ro",
            "run_bind": f"{profile['run_dir']}:{profile['run_dir']}",
            "hf_bind": f"{profile['hf_cache_dir']}:/hf",
            "cuda_nv": bool(gpu_count), "offline": True,
            "wrapper_sha256": hashlib.sha256(wrapper_script.encode("utf-8")).hexdigest(),
        },
        "dependency_placeholders": [name for name in spec["dependencies"]
                                    if name not in dependencies],
        "executor_status": spec["executor"]["status"],
        "submittable": not missing,
        "dry_run": True,
    }
    if stage == "candidate_pool_handoff_import":
        value["container"]["continuation_source_binds"] = [
            f"{profile['continuation_source_run_dir']}:{profile['continuation_source_run_dir']}:ro",
            f"{profile['continuation_source_release_dir']}:{profile['continuation_source_release_dir']}:ro",
        ]
    if missing:
        value["blocked_reason"] = f"scientific runtime adapter missing for {stage}"
    value["command_sha256"] = hash_json(value)
    return value


def _validate_state(state, plan, profile, authorization):
    if (not isinstance(authorization, dict)
            or not _SHA256.fullmatch(str(authorization.get("authorization_sha256")))):
        raise PermissionError("A valid execution authorization is required")
    if state is None:
        value = {
            "protocol": STATE_PROTOCOL, "plan_sha256": plan["plan_sha256"],
            "profile_sha256": profile["profile_sha256"],
            "authorization_sha256": authorization["authorization_sha256"],
            "submitted": {},
        }
        value["state_sha256"] = hash_json(value)
        return value
    if not isinstance(state, dict):
        raise ValueError("Dispatch state must be a mapping")
    expected = hash_json({key: value for key, value in state.items()
                          if key != "state_sha256"})
    if (state.get("protocol") != STATE_PROTOCOL
            or state.get("state_sha256") != expected
            or state.get("plan_sha256") != plan["plan_sha256"]
            or state.get("profile_sha256") != profile["profile_sha256"]
            or state.get("authorization_sha256") != authorization["authorization_sha256"]
            or not isinstance(state.get("submitted"), dict)):
        raise ValueError("Dispatch state changed or belongs to another run")
    return state


def dispatch_manifest(plan, completed_receipts, profile, authorization, *,
                      token, confirm_plan_sha256, state=None):
    """Build the next resumable wave of ready Saltcity commands."""
    validate_plan(plan)
    validate_profile(profile)
    state = _validate_state(state, plan, profile, authorization)
    ready = ready_stages(plan, completed_receipts)
    commands, blocked, in_flight = [], [], []
    for stage in ready:
        if stage in state["submitted"]:
            in_flight.append(deepcopy(state["submitted"][stage]))
            continue
        try:
            command = stage_command(
                plan, stage, profile, authorization, token=token,
                confirm_plan_sha256=confirm_plan_sha256,
            )
        except PermissionError as error:
            blocked.append({"stage": stage, "reason": str(error)})
            continue
        if command.get("submittable"):
            commands.append(command)
        else:
            blocked.append({
                "stage": stage, "reason": command.get("blocked_reason"),
                "command_template": command,
            })
    value = {
        "protocol": DISPATCH_PROTOCOL, "plan_sha256": plan["plan_sha256"],
        "profile_sha256": profile["profile_sha256"],
        "authorization_sha256": authorization["authorization_sha256"],
        "ready": ready, "commands": commands, "blocked": blocked,
        "in_flight": in_flight, "dry_run": True,
        "jobs_submitted": False, "network_calls_started": False,
    }
    value["dispatch_sha256"] = hash_json(value)
    return value


def submit_dispatch(dispatch, plan, profile, authorization, *, token,
                    confirm_plan_sha256, state_path, runner=subprocess.run):
    """Submit the eligible dry-run wave and durably record each job ID.

    This function is intentionally never called by command generation.  A CLI
    caller must opt into ``--submit`` after reviewing the exact argv.
    """
    validate_plan(plan)
    from .protocol_guard import require_continuation_execution

    require_continuation_execution(plan=plan, operation="cluster submission")
    validate_profile(profile)
    expected = hash_json({key: value for key, value in dispatch.items()
                          if key != "dispatch_sha256"})
    if (dispatch.get("protocol") != DISPATCH_PROTOCOL
            or dispatch.get("dispatch_sha256") != expected
            or dispatch.get("plan_sha256") != plan["plan_sha256"]):
        raise ValueError("Dispatch manifest changed")
    if not dispatch.get("commands"):
        raise PermissionError("Dispatch contains no eligible implemented stage to submit")
    path = Path(state_path)
    state = _validate_state(read_json(path) if path.is_file() else None,
                            plan, profile, authorization)
    submitted = []
    for command in dispatch.get("commands", []):
        stage = command.get("stage")
        validate_execution_authorization(
            plan, authorization, token=token,
            confirm_plan_sha256=confirm_plan_sha256, stage=stage,
            required_scope="cluster_submit",
        )
        if stage in state["submitted"]:
            continue
        if command.get("submittable") is not True:
            raise PermissionError(f"Stage command is not submittable: {stage}")
        result = runner(command["argv"], check=True, capture_output=True, text=True)
        job_id = str(result.stdout).strip().split(";", 1)[0]
        if not re.fullmatch(r"[1-9][0-9]*", job_id):
            raise RuntimeError(f"sbatch returned an invalid job ID for {stage}")
        record = {
            "stage": stage, "job_id": job_id,
            "command_sha256": command["command_sha256"],
        }
        state["submitted"][stage] = record
        state["state_sha256"] = hash_json({key: value for key, value in state.items()
                                           if key != "state_sha256"})
        write_json(path, state, overwrite=True)
        submitted.append(record)
    return {"submitted": submitted, "state": state}


def _verify_source_release(profile):
    # This function runs inside the clean container, where the immutable host
    # release is exposed only through the read-only /opt/prism bind.
    root = Path(profile["container_source_dir"])
    commit_path, manifest_path = root / ".source.commit", root / ".source.sha256"
    if (not commit_path.is_file()
            or commit_path.read_text(encoding="utf-8").strip() != profile["source_commit"]
            or not manifest_path.is_file()
            or digest(manifest_path) != profile["source_manifest_sha256"]):
        raise ValueError("Saltcity immutable source release identity changed")
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if match is None:
            raise ValueError("Invalid source manifest line")
        target = (root / match.group(2)).resolve()
        if not target.is_relative_to(root.resolve()) or digest(target) != match.group(1):
            raise ValueError("Saltcity source release file changed")


def execute_preflight(plan, config_path, profile, authorization, *, token,
                      confirm_plan_sha256):
    """Execute the one implemented stage: a CPU-only immutable preflight."""
    validate_profile(profile)
    config = load_config(config_path)
    from .protocol_guard import require_continuation_execution

    require_continuation_execution(
        plan=plan, config=config, operation="preflight execution",
    )
    stage = (
        "preflight_new"
        if any(spec.get("stage") == "preflight_new" for spec in plan["stages"])
        else "preflight"
    )
    admission = stage_admission(
        plan, stage, {}, execute=True, authorization=authorization,
        authorization_token=token, confirm_plan_sha256=confirm_plan_sha256,
    )
    contract = {key: deepcopy(value) for key, value in config.items()
                if not key.startswith("_")}
    if hash_json(contract) != plan["config_sha256"]:
        raise ValueError("Preflight config does not match the DAG")
    if (Path(profile["plan_path"]).resolve() != Path(profile["plan_path"])
            or read_json(profile["plan_path"]) != plan
            or read_json(profile["profile_path"]) != profile
            or read_json(profile["authorization_path"]) != authorization):
        raise ValueError("Preflight plan/authorization files changed")
    _verify_source_release(profile)
    root = Path(plan["run_root"])
    if not root.is_absolute():
        root = Path(profile["container_source_dir"]) / root
    report_path = root / "contracts" / "preflight.json"
    report = {
        "protocol": (
            "graph_dpo_continuation_preflight_v1"
            if stage == "preflight_new" else "graph_dpo_preflight_v1"
        ),
        "plan_sha256": plan["plan_sha256"],
        "config_sha256": plan["config_sha256"],
        "profile_sha256": profile["profile_sha256"],
        "authorization_sha256": authorization["authorization_sha256"],
        "source_commit": profile["source_commit"],
        "source_manifest_sha256": profile["source_manifest_sha256"],
        "candidate_shards": plan["dimensions"]["shards"],
        "dpo_world_size": 4,
        "paid_api_calls": False,
        "model_loaded": False,
        "gpu_touched": False,
    }
    write_json(report_path, report)
    receipt = make_stage_receipt(
        plan, stage, {},
        input_sha256={
            profile["config_path"]: digest(profile["config_path"]),
            profile["plan_path"]: digest(profile["plan_path"]),
            profile["authorization_path"]: digest(profile["authorization_path"]),
            str(Path(profile["container_source_dir"]) / ".source.sha256"):
                profile["source_manifest_sha256"],
        },
        output_sha256={str(report_path): digest(report_path)},
    )
    receipt_path = root / "receipts" / f"{stage}.json"
    write_json(receipt_path, receipt)
    return {"admission": admission, "report": report,
            "receipt": receipt, "receipt_path": str(receipt_path)}

