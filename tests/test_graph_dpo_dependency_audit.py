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
