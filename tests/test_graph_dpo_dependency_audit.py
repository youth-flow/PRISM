from copy import deepcopy
from pathlib import Path

import pytest

from prism.graph_dpo.config import load_config
from prism.graph_dpo.dependency_audit import verify_stage_dependency_outputs
from prism.graph_dpo.orchestrator import build_plan, hash_json, make_stage_receipt
from prism.io import digest


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiment.graph-dpo.yaml"


def _fixture(tmp_path):
    plan = build_plan(load_config(CONFIG), run_root=str((tmp_path / "run").resolve()))
    output = (tmp_path / "preflight.json").resolve()
    output.write_text("verified", encoding="utf-8")
    receipt = make_stage_receipt(
        plan,
        "preflight",
        {},
        input_sha256={},
        output_sha256={str(output): digest(output)},
    )
    return plan, output, {"preflight": receipt}


def test_dependency_audit_rehashes_direct_outputs(tmp_path):
    plan, output, completed = _fixture(tmp_path)
    assert verify_stage_dependency_outputs(
        plan, "prompt_pool_prepare", completed,
    ) == {"preflight": {str(output): digest(output)}}
    output.write_text("mutated", encoding="utf-8")
    with pytest.raises(ValueError, match="output changed"):
        verify_stage_dependency_outputs(plan, "prompt_pool_prepare", completed)


def test_dependency_audit_rejects_missing_output(tmp_path):
    plan, output, completed = _fixture(tmp_path)
    output.unlink()
    with pytest.raises(FileNotFoundError, match="output is missing"):
        verify_stage_dependency_outputs(plan, "prompt_pool_prepare", completed)


def test_dependency_audit_rejects_wrong_direct_dependency_set(tmp_path):
    plan, _, completed = _fixture(tmp_path)
    broken = deepcopy(completed["preflight"])
    broken["dependency_receipts"] = {"unexpected": "0" * 64}
    broken["receipt_sha256"] = hash_json({
        key: value for key, value in broken.items() if key != "receipt_sha256"
    })
    with pytest.raises(ValueError, match="dependency table"):
        verify_stage_dependency_outputs(
            plan, "prompt_pool_prepare", {"preflight": broken},
        )


def _mirror_fixture(tmp_path):
    logical_root = "/online1/unit/graph-dpo-run"
    plan = build_plan(load_config(CONFIG), run_root=logical_root)
    mirror = (tmp_path / "mirror").resolve()
    output = mirror / "contracts" / "preflight.json"
    output.parent.mkdir(parents=True)
    output.write_text("verified mirror", encoding="utf-8")
    logical_output = f"{logical_root}/contracts/preflight.json"
    receipt = make_stage_receipt(
        plan,
        "preflight",
        {},
        input_sha256={},
        output_sha256={logical_output: digest(output)},
    )
    return plan, mirror, output, logical_output, {"preflight": receipt}


def test_dependency_audit_rehashes_physical_mirror_for_logical_receipt(tmp_path):
    plan, mirror, output, logical_output, completed = _mirror_fixture(tmp_path)
    assert verify_stage_dependency_outputs(
        plan,
        "prompt_pool_prepare",
        completed,
        physical_run_root=mirror,
    ) == {"preflight": {logical_output: digest(output)}}
    output.write_text("mutated mirror", encoding="utf-8")
    with pytest.raises(ValueError, match="output changed"):
        verify_stage_dependency_outputs(
            plan,
            "prompt_pool_prepare",
            completed,
            physical_run_root=mirror,
        )


@pytest.mark.parametrize(
    "logical_output",
    [
        "/online1/unit/other-run/preflight.json",
        "/online1/unit/graph-dpo-run/../outside.json",
    ],
)
def test_dependency_audit_rejects_logical_path_outside_mirror_root(
    tmp_path, logical_output,
):
    plan, mirror, _, _, completed = _mirror_fixture(tmp_path)
    broken = deepcopy(completed["preflight"])
    broken["output_sha256"] = {logical_output: "0" * 64}
    broken["receipt_sha256"] = hash_json({
        key: value for key, value in broken.items() if key != "receipt_sha256"
    })
    with pytest.raises(ValueError, match="outside|absolute logical"):
        verify_stage_dependency_outputs(
            plan,
            "prompt_pool_prepare",
            {"preflight": broken},
            physical_run_root=mirror,
        )


def test_dependency_audit_rejects_relative_physical_mirror(tmp_path):
    plan, _, _, _, completed = _mirror_fixture(tmp_path)
    with pytest.raises(ValueError, match="absolute native path"):
        verify_stage_dependency_outputs(
            plan,
            "prompt_pool_prepare",
            completed,
            physical_run_root="relative-mirror",
        )
