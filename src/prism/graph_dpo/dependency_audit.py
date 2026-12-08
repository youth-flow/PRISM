"""Physical verification for direct graph-DPO DAG dependencies."""

from pathlib import Path

from prism.io import digest


def verify_stage_dependency_outputs(plan, stage, completed_receipts):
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
            target = Path(filename)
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
