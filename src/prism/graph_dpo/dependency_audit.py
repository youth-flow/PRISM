"""Physical verification for direct graph-DPO DAG dependencies."""

from pathlib import Path, PurePosixPath

from prism.io import digest


def _dependency_output_path(plan, filename, physical_run_root):
    """Map one logical POSIX receipt path into a local physical mirror."""
    if physical_run_root is None:
        return Path(filename)

    mirror = Path(physical_run_root)
    if not mirror.is_absolute():
        raise ValueError("physical_run_root must be an absolute native path")
    mirror = mirror.resolve()

    logical_root = PurePosixPath(plan.get("run_root", ""))
    logical_target = PurePosixPath(filename)
    if (
        not logical_root.is_absolute()
        or ".." in logical_root.parts
        or not logical_target.is_absolute()
        or ".." in logical_target.parts
    ):
        raise ValueError(
            "Physical dependency mapping requires absolute logical POSIX paths"
        )
    try:
        relative = logical_target.relative_to(logical_root)
    except ValueError as exc:
        raise ValueError(
            "Dependency output is outside the logical plan run_root: "
            f"{filename}"
        ) from exc
    target = mirror.joinpath(*relative.parts).resolve()
    if target != mirror and mirror not in target.parents:
        raise ValueError(
            "Mapped dependency output escapes the physical run_root: "
            f"{filename}"
        )
    return target


def verify_stage_dependency_outputs(
    plan, stage, completed_receipts, *, physical_run_root=None,
):
    """Re-hash every output of each direct dependency before stage work.

    Logical receipt validation alone cannot detect a receipt-bound file that
    was replaced after the receipt was written.  This check deliberately
    covers direct dependencies only; recursively validated receipt identities
    preserve the rest of the DAG chain.
    """
    from .orchestrator import validate_plan, validate_stage_receipt

    validate_plan(plan)
    if not isinstance(completed_receipts, dict):
        raise ValueError("completed_receipts must be a mapping")
    specs = {spec["stage"]: spec for spec in plan["stages"]}
    if stage not in specs:
        raise ValueError(f"Unknown graph-DPO stage: {stage}")
    verified = {}
    for dependency in specs[stage]["dependencies"]:
        receipt = completed_receipts.get(dependency)
        validate_stage_receipt(
            plan,
            receipt,
            expected_stage=dependency,
            completed_receipts=completed_receipts,
        )
        outputs = receipt["output_sha256"]
        for filename, expected_sha256 in outputs.items():
            target = _dependency_output_path(
                plan, filename, physical_run_root,
            )
            if not target.is_file():
                raise FileNotFoundError(
                    f"Dependency output is missing for {dependency}: {target}"
                )
            if digest(target) != expected_sha256:
                raise ValueError(
                    f"Dependency output changed for {dependency}: {target}"
                )
        verified[dependency] = dict(outputs)
    return verified
