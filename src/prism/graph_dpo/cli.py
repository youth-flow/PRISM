"""Dry-run-first CLI for graph-DPO planning, activation and handoffs."""

import argparse
import json
import os
from pathlib import Path

from prism.v3.artifacts import read_json, write_json

from .config import load_config
from .orchestrator import (
    AUTHORIZATION_SCOPES,
    DEFAULT_ARRAY_PARALLELISM,
    DEFAULT_SHARDS,
    DPO_STAGES,
    build_plan,
    make_execution_authorization,
    ready_stages,
    stage_admission,
    validate_plan,
)
from .saltcity import (
    dispatch_manifest,
    execute_preflight,
    make_profile,
    submit_dispatch,
    validate_gpu_allocation,
    validate_profile,
)


DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "experiment.graph-dpo.yaml"


def _receipts(path):
    if path is None:
        return {}
    root = Path(path)
    if not root.is_dir():
        raise ValueError("--receipts-dir must be an existing directory")
    values = {}
    for receipt_path in sorted(root.glob("*.json")):
        receipt = read_json(receipt_path)
        stage = receipt.get("stage") if isinstance(receipt, dict) else None
        if not isinstance(stage, str) or not stage or stage in values:
            raise ValueError("Receipt directory contains an invalid or duplicate stage")
        values[stage] = receipt
    return values


def _print(value):
    print(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))


def _prompt_records(path):
    value = read_json(path)
    if not isinstance(value, dict):
        raise ValueError("--prompt-records-json must contain a JSON object")
    converted = {}
    for prompt, row in value.items():
        if not isinstance(row, dict) or "candidate_responses" not in row:
            raise ValueError("Each prompt record needs candidate_responses")
        record = dict(row)
        responses = record["candidate_responses"]
        if not isinstance(responses, dict):
            raise ValueError("candidate_responses must be a JSON object")
        record["candidate_responses"] = {int(key): text for key, text in responses.items()}
        converted[int(prompt)] = record
    return converted


def _require_external_authorization_output(path):
    repository = DEFAULT_CONFIG.parent.parent.resolve()
    if Path(path).resolve().is_relative_to(repository):
        raise ValueError("Authorization must be stored outside the repository")


def _parser():
    parser = argparse.ArgumentParser(
        description="Graph-DPO DAG and resumable dispatch; activation is hash-bound and explicit"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="build the deterministic plan-only DAG")
    plan.add_argument("--config", default=str(DEFAULT_CONFIG))
    plan.add_argument("--run-root", default="results/graph-dpo-v2")
    plan.add_argument("--shards", type=int, default=DEFAULT_SHARDS)
    plan.add_argument("--array-parallelism", type=int,
                      default=DEFAULT_ARRAY_PARALLELISM)
    plan.add_argument("--output")

    show = commands.add_parser("show", help="show one hash-bound stage contract")
    show.add_argument("--plan", required=True)
    show.add_argument("--stage", required=True)

    ready = commands.add_parser("ready", help="list dependency-ready stages")
    ready.add_argument("--plan", required=True)
    ready.add_argument("--receipts-dir")

    stage = commands.add_parser(
        "stage", help="inspect admission; --execute additionally requires a bound authorization"
    )
    stage.add_argument("--plan", required=True)
    stage.add_argument("--stage", required=True)
    stage.add_argument("--receipts-dir")
    stage.add_argument("--config")
    stage.add_argument("--profile")
    stage.add_argument("--authorization")
    stage.add_argument("--authorization-token")
    stage.add_argument("--confirm-plan-sha256")
    stage.add_argument("--slurm-array-index-env")
    stage.add_argument("--execute", action="store_true")

    authorize = commands.add_parser(
        "authorize", help="mint a non-secret, plan-bound compute activation token"
    )
    authorize.add_argument("--plan", required=True)
    authorize.add_argument("--stage", action="append")
    authorize.add_argument("--all-stages", action="store_true")
    authorize.add_argument("--scope", action="append", choices=AUTHORIZATION_SCOPES,
                           required=True)
    authorize.add_argument("--authority-note", required=True)
    authorize.add_argument("--nonce", required=True)
    authorize.add_argument("--confirm-plan-sha256", required=True)
    authorize.add_argument("--acknowledge-new-experiment", action="store_true")
    authorize.add_argument("--acknowledge-compute-cost", action="store_true")
    authorize.add_argument("--output", required=True)

    profile = commands.add_parser(
        "saltcity-profile", help="freeze a secret-free Saltcity release profile"
    )
    profile.add_argument("--account", required=True)
    profile.add_argument("--gpu-partition", required=True)
    profile.add_argument("--cpu-partition", required=True)
    profile.add_argument("--gpu-gres-base", required=True)
    for name in (
        "source-dir", "run-dir", "logs-dir", "job-work-dir",
        "hf-cache-dir", "source-manifest-path", "ifeval-input-path",
        "ifeval-official-source-path", "ifeval-nltk-data-path",
        "ifeval-assets-manifest-path", "runtime-cache-dir", "image-path", "plan-path",
        "profile-path", "authorization-path", "config-path",
        "container-runtime-executable", "bash-executable",
        "sha256sum-executable", "sbatch-executable",
    ):
        profile.add_argument("--" + name, required=True)
    profile.add_argument("--container-source-dir", default="/opt/prism")
    profile.add_argument("--container-runtime-kind", choices=("apptainer", "singularity"),
                         required=True)
    profile.add_argument("--container-python", default="python")
    profile.add_argument("--container-torchrun", default="torchrun")
    profile.add_argument("--image-sha256", required=True)
    profile.add_argument("--source-commit", required=True)
    profile.add_argument("--source-manifest-sha256", required=True)
    profile.add_argument("--ifeval-input-sha256", required=True)
    profile.add_argument("--ifeval-assets-manifest-sha256", required=True)
    profile.add_argument("--expected-gpu-model", required=True)
    profile.add_argument("--continuation-source-run-dir")
    profile.add_argument("--continuation-source-release-dir")
    profile.add_argument("--output", required=True)

    dispatch = commands.add_parser(
        "dispatch", help="dry-run the next resumable Saltcity submission wave"
    )
    dispatch.add_argument("--plan", required=True)
    dispatch.add_argument("--profile", required=True)
    dispatch.add_argument("--authorization", required=True)
    dispatch.add_argument("--authorization-token", required=True)
    dispatch.add_argument("--confirm-plan-sha256", required=True)
    dispatch.add_argument("--receipts-dir")
    dispatch.add_argument("--state")
    dispatch.add_argument("--output")
    dispatch.add_argument("--submit", action="store_true")

    export = commands.add_parser("label-export", help="freeze an offline label packet")
    export.add_argument("--pool-sha256", required=True)
    export.add_argument("--phase", choices=("pilot", "main"), required=True)
    export.add_argument("--edges-json", required=True)
    export.add_argument("--observation-ids-json", required=True)
    export.add_argument("--prompt-records-json", required=True)
    export.add_argument("--packet", required=True)

    label_dispatch = commands.add_parser(
        "label-dispatch", help="dry-run by default; paid network use needs --execute"
    )
    label_dispatch.add_argument("--packet", required=True)
    label_dispatch.add_argument("--expected-packet-id")
    label_dispatch.add_argument("--ledger", required=True)
    label_dispatch.add_argument("--results", required=True)
    label_dispatch.add_argument("--timeout-seconds", type=int, default=180)
    label_dispatch.add_argument("--workers", type=int, default=1)
    label_dispatch.add_argument("--execute", action="store_true")

    label_authorize = commands.add_parser(
        "label-authorize",
        help="bind one explicit paid authorization to a formal v3 label phase",
    )
    label_authorize.add_argument("--plan", required=True)
    label_authorize.add_argument(
        "--phase", choices=("pilot", "main"), required=True,
    )
    label_authorize.add_argument("--receipts-dir", required=True)
    label_authorize.add_argument("--physical-run-root")
    label_authorize.add_argument("--authority-note", required=True)
    label_authorize.add_argument("--nonce", required=True)
    label_authorize.add_argument("--output", required=True)

    plan_dispatch = commands.add_parser(
        "plan-label-dispatch",
        help="dispatch only the formal plan-bound packet and shared USD ledger",
    )
    plan_dispatch.add_argument("--plan", required=True)
    plan_dispatch.add_argument(
        "--phase", choices=("pilot", "main"), required=True,
    )
    plan_dispatch.add_argument("--receipts-dir", required=True)
    plan_dispatch.add_argument("--physical-run-root")
    plan_dispatch.add_argument("--api-authorization")
    plan_dispatch.add_argument("--authorization-token")
    plan_dispatch.add_argument("--timeout-seconds", type=int, default=180)
    plan_dispatch.add_argument("--workers", type=int, default=1)
    plan_dispatch.add_argument("--execute", action="store_true")

    label_import = commands.add_parser("label-import", help="validate complete saved labels")
    label_import.add_argument("--packet", required=True)
    label_import.add_argument("--results", required=True)
    label_import.add_argument("--settlement", required=True)
    label_import.add_argument("--output", required=True)

    seal_import = commands.add_parser(
        "seal-manual-import",
        help="locally validate labels and seal a plan-bound import receipt",
    )
    seal_import.add_argument("--plan", required=True)
    seal_import.add_argument(
        "--stage", choices=("pilot_label_import", "main_label_import"), required=True,
    )
    seal_import.add_argument("--receipts-dir", required=True)
    seal_import.add_argument("--authorization", required=True)
    seal_import.add_argument("--authorization-token", required=True)
    seal_import.add_argument("--confirm-plan-sha256", required=True)
    seal_import.add_argument("--ledger")
    seal_import.add_argument("--execute", action="store_true")

    seal_evaluation = commands.add_parser(
        "seal-evaluation-judge-import",
        help=(
            "locally validate a complete evaluation Judge bundle under a "
            "separate budget authorization"
        ),
    )
    seal_evaluation.add_argument("--plan", required=True)
    seal_evaluation.add_argument("--receipts-dir", required=True)
    seal_evaluation.add_argument("--authorization", required=True)
    seal_evaluation.add_argument("--authorization-token", required=True)
    seal_evaluation.add_argument("--confirm-plan-sha256", required=True)
    seal_evaluation.add_argument(
        "--evaluation-budget-authorization", required=True,
    )
    seal_evaluation.add_argument("--execute", action="store_true")

    label_status = commands.add_parser("label-status", help="inspect saved label progress")
    label_status.add_argument("--packet", required=True)
    label_status.add_argument("--results", required=True)
    label_status.add_argument("--ledger")
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            value = build_plan(
                load_config(args.config), run_root=args.run_root,
                shards=args.shards, array_parallelism=args.array_parallelism,
            )
            if args.output:
                write_json(args.output, value)
            _print(value)
            return value

        if args.command == "label-export":
            from .api_dispatch import export_label_packet
            edges = read_json(args.edges_json)
            observation_ids = read_json(args.observation_ids_json)
            value = export_label_packet(
                args.packet, pool_sha256=args.pool_sha256, phase=args.phase,
                edges=edges, observation_ids=observation_ids,
                prompt_records=_prompt_records(args.prompt_records_json),
            )
            _print(value)
            return value
        if args.command == "label-dispatch":
            from .api_dispatch import dispatch_label_packet
            if args.execute:
                parser.error(
                    "generic label-dispatch cannot execute paid calls; use "
                    "plan-label-dispatch"
                )
            value = dispatch_label_packet(
                args.packet, args.ledger, args.results, execute=args.execute,
                expected_packet_id=args.expected_packet_id,
                timeout_seconds=args.timeout_seconds, workers=args.workers,
            )
            _print(value)
            return value
        if args.command == "label-authorize":
            from .api_dispatch import make_plan_api_authorization
            _require_external_authorization_output(args.output)
            plan = validate_plan(read_json(args.plan))
            value = make_plan_api_authorization(
                plan, args.phase, _receipts(args.receipts_dir),
                authority_note=args.authority_note, nonce=args.nonce,
                physical_run_root=args.physical_run_root,
            )
            write_json(args.output, value)
            _print(value)
            return value
        if args.command == "plan-label-dispatch":
            from .api_dispatch import dispatch_plan_label_phase
            if args.execute and (
                not args.api_authorization or not args.authorization_token
            ):
                parser.error(
                    "plan-label-dispatch --execute requires --api-authorization "
                    "and --authorization-token"
                )
            plan = validate_plan(read_json(args.plan))
            api_authorization = (
                read_json(args.api_authorization)
                if args.api_authorization else None
            )
            value = dispatch_plan_label_phase(
                plan, args.phase, _receipts(args.receipts_dir),
                execute=args.execute, api_authorization=api_authorization,
                authorization_token=args.authorization_token,
                timeout_seconds=args.timeout_seconds, workers=args.workers,
                physical_run_root=args.physical_run_root,
            )
            _print(value)
            return value
        if args.command == "label-import":
            from .api_dispatch import import_label_results
            value = import_label_results(
                args.packet, args.results, args.settlement, args.output,
            )
            _print(value)
            return value
        if args.command == "label-status":
            from .api_dispatch import label_status
            value = label_status(args.packet, args.results, args.ledger)
            _print(value)
            return value
        if args.command == "saltcity-profile":
            value = make_profile(
                account=args.account, gpu_partition=args.gpu_partition,
                cpu_partition=args.cpu_partition, gpu_gres_base=args.gpu_gres_base,
                source_dir=args.source_dir,
                container_source_dir=args.container_source_dir,
                run_dir=args.run_dir, logs_dir=args.logs_dir,
                job_work_dir=args.job_work_dir, hf_cache_dir=args.hf_cache_dir,
                source_manifest_path=args.source_manifest_path,
                ifeval_input_path=args.ifeval_input_path,
                ifeval_official_source_path=args.ifeval_official_source_path,
                ifeval_nltk_data_path=args.ifeval_nltk_data_path,
                ifeval_assets_manifest_path=args.ifeval_assets_manifest_path,
                runtime_cache_dir=args.runtime_cache_dir,
                image_path=args.image_path, image_sha256=args.image_sha256,
                plan_path=args.plan_path, profile_path=args.profile_path,
                authorization_path=args.authorization_path,
                config_path=args.config_path,
                container_runtime_kind=args.container_runtime_kind,
                container_runtime_executable=args.container_runtime_executable,
                container_python=args.container_python,
                container_torchrun=args.container_torchrun,
                bash_executable=args.bash_executable,
                sha256sum_executable=args.sha256sum_executable,
                sbatch_executable=args.sbatch_executable,
                source_commit=args.source_commit,
                source_manifest_sha256=args.source_manifest_sha256,
                ifeval_input_sha256=args.ifeval_input_sha256,
                ifeval_assets_manifest_sha256=(
                    args.ifeval_assets_manifest_sha256
                ),
                expected_gpu_model=args.expected_gpu_model,
                continuation_source_run_dir=args.continuation_source_run_dir,
                continuation_source_release_dir=(
                    args.continuation_source_release_dir
                ),
            )
            if Path(args.output).as_posix() != args.profile_path:
                parser.error("--output must equal the cluster --profile-path")
            write_json(args.output, value)
            _print(value)
            return value

        plan = validate_plan(read_json(args.plan))
        if args.command == "authorize":
            _require_external_authorization_output(args.output)
            if args.confirm_plan_sha256 != plan["plan_sha256"]:
                parser.error("--confirm-plan-sha256 does not match the reviewed DAG")
            if not args.acknowledge_new_experiment or not args.acknowledge_compute_cost:
                parser.error("authorization requires both explicit acknowledgement flags")
            if args.all_stages == bool(args.stage):
                parser.error("choose exactly one of --all-stages or one/more --stage")
            stages = plan["topological_order"] if args.all_stages else args.stage
            value = make_execution_authorization(
                plan, stages=stages, scopes=args.scope,
                authority_note=args.authority_note, nonce=args.nonce,
            )
            write_json(args.output, value)
            _print(value)
            return value
        if args.command == "dispatch":
            profile = validate_profile(read_json(args.profile))
            authorization = read_json(args.authorization)
            state = read_json(args.state) if args.state and Path(args.state).is_file() else None
            value = dispatch_manifest(
                plan, _receipts(args.receipts_dir), profile, authorization,
                token=args.authorization_token,
                confirm_plan_sha256=args.confirm_plan_sha256, state=state,
            )
            if args.output:
                write_json(args.output, value)
            if args.submit:
                if not args.state:
                    parser.error("dispatch --submit requires --state")
                value = submit_dispatch(
                    value, plan, profile, authorization,
                    token=args.authorization_token,
                    confirm_plan_sha256=args.confirm_plan_sha256,
                    state_path=args.state,
                )
            _print(value)
            return value
        if args.command == "seal-manual-import":
            if not args.execute:
                parser.error("seal-manual-import requires --execute")
            from .science_runtime import seal_manual_label_import
            value = seal_manual_label_import(
                plan, args.stage, read_json(args.authorization),
                authorization_token=args.authorization_token,
                confirm_plan_sha256=args.confirm_plan_sha256,
                completed_receipts=_receipts(args.receipts_dir),
                ledger_path=args.ledger,
            )
            _print(value)
            return value
        if args.command == "seal-evaluation-judge-import":
            if not args.execute:
                parser.error("seal-evaluation-judge-import requires --execute")
            from .evaluation_runtime import seal_manual_evaluation_judge_import
            value = seal_manual_evaluation_judge_import(
                plan, read_json(args.authorization),
                args.evaluation_budget_authorization,
                authorization_token=args.authorization_token,
                confirm_plan_sha256=args.confirm_plan_sha256,
                completed_receipts=_receipts(args.receipts_dir),
            )
            _print(value)
            return value
        if args.command == "show":
            matches = [spec for spec in plan["stages"] if spec["stage"] == args.stage]
            if not matches:
                parser.error(f"unknown graph-DPO stage: {args.stage}")
            value = matches[0]
        elif args.command == "ready":
            receipts = _receipts(args.receipts_dir)
            value = {"ready": ready_stages(plan, receipts),
                     "completed": sorted(receipts)}
        else:
            receipts = _receipts(args.receipts_dir)
            authorization = read_json(args.authorization) if args.authorization else None
            value = stage_admission(
                plan, args.stage, receipts, execute=args.execute,
                authorization=authorization,
                authorization_token=args.authorization_token,
                confirm_plan_sha256=args.confirm_plan_sha256,
            )
            if args.execute:
                if not args.config or not args.profile or not args.authorization:
                    parser.error("stage --execute requires --config, --profile and --authorization")
                array_index = None
                if args.slurm_array_index_env:
                    index = os.environ.get(args.slurm_array_index_env)
                    if index is None or not index.isdigit():
                        parser.error("Slurm array index environment is absent or invalid")
                    array_index = int(index)
                profile = validate_profile(read_json(args.profile))
                validate_gpu_allocation(plan, args.stage, profile)
                if args.stage in {"preflight", "preflight_new"}:
                    value = execute_preflight(
                        plan, args.config, profile,
                        authorization, token=args.authorization_token,
                        confirm_plan_sha256=args.confirm_plan_sha256,
                    )
                elif args.stage == "candidate_pool_handoff_import":
                    from .continuation import execute_candidate_pool_handoff
                    value = execute_candidate_pool_handoff(
                        plan, load_config(args.config), authorization,
                        authorization_token=args.authorization_token,
                        confirm_plan_sha256=args.confirm_plan_sha256,
                        completed_receipts=receipts,
                    )
                elif args.stage in DPO_STAGES:
                    from .training_runtime import execute_training_stage
                    value = execute_training_stage(
                        plan, args.stage, load_config(args.config), authorization,
                        authorization_token=args.authorization_token,
                        confirm_plan_sha256=args.confirm_plan_sha256,
                        completed_receipts=receipts,
                    )
                elif args.stage.startswith("evaluation_"):
                    from .evaluation_runtime import execute_evaluation_stage
                    value = execute_evaluation_stage(
                        plan, args.stage, load_config(args.config), profile,
                        authorization,
                        authorization_token=args.authorization_token,
                        confirm_plan_sha256=args.confirm_plan_sha256,
                        completed_receipts=receipts,
                        array_index=array_index,
                    )
                else:
                    from .science_runtime import execute_science_stage
                    value = execute_science_stage(
                        plan, args.stage, load_config(args.config),
                        profile, authorization,
                        authorization_token=args.authorization_token,
                        confirm_plan_sha256=args.confirm_plan_sha256,
                        completed_receipts=receipts, array_index=array_index,
                    )
        _print(value)
        return value
    except (
        ValueError, PermissionError, RuntimeError, NotImplementedError, OSError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

