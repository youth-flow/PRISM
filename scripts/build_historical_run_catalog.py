"""Build a deterministic, machine-readable catalog of every PRISM Slurm row.

This is an archival utility.  It does not submit work, load models, or call APIs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


FAMILIES = (
    (0, 1975434, "platform-validation"),
    (1975434, 1980960, "v1-formal-diagnostics-pilots"),
    (1980960, 1986890, "v2-two-budget"),
    (1986890, 1989000, "v3-design-reward"),
    (1989000, 1991000, "v4-7b-reward-curve"),
    (1991000, 1994600, "lora-reward-ppo"),
    (1994600, 1995170, "linear-14k"),
    (1995490, 1996053, "v5-8k"),
    (1996146, 1996708, "v5-10k"),
    (1997160, 10**10, "v6-20k"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def base_job_id(value: str) -> int:
    match = re.match(r"(\d+)", value)
    if not match:
        raise ValueError(f"cannot parse JobID: {value!r}")
    return int(match.group(1))


def family_for(job_id: int) -> str:
    for lower, upper, family in FAMILIES:
        if lower <= job_id < upper:
            return family
    return "historical-unassigned"


def outcome_for(state: str) -> str:
    upper = state.upper()
    if upper.startswith("COMPLETED"):
        return "completed"
    if upper.startswith("FAILED"):
        return "failed"
    if upper.startswith("CANCELLED"):
        return "cancelled"
    return "other"


def elapsed_seconds(value: str) -> int:
    value = value.strip()
    if not value or value in {"Unknown", "N/A"}:
        return 0
    days = 0
    if "-" in value:
        day_text, value = value.split("-", 1)
        days = int(day_text)
    parts = value.split(":")
    if len(parts) != 3:
        raise ValueError(f"unexpected Elapsed value: {value!r}")
    hours, minutes, seconds = (int(part) for part in parts)
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def tres_map(value: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for item in value.split(","):
        if "=" not in item:
            continue
        key, raw = item.rsplit("=", 1)
        try:
            result[key] = float(raw)
        except ValueError:
            continue
    return result


def gpu_count(tres: dict[str, float]) -> float:
    if "gres/gpu" in tres:
        return tres["gres/gpu"]
    typed = [value for key, value in tres.items() if key.startswith("gres/gpu:")]
    return max(typed, default=0.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()

    with args.source.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="|"))
    if not rows:
        raise SystemExit("accounting snapshot is empty")

    original_fields = list(rows[0])
    required = {"JobID", "JobName", "State", "ExitCode", "Elapsed", "AllocTRES", "Start", "End"}
    missing = sorted(required - set(original_fields))
    if missing:
        raise SystemExit(f"accounting snapshot is missing columns: {missing}")

    enriched = []
    family_rows: dict[str, list[dict[str, object]]] = defaultdict(list)
    total_cpu_hours = 0.0
    total_gpu_hours = 0.0
    for row in rows:
        job_id = base_job_id(row["JobID"])
        family = family_for(job_id)
        outcome = outcome_for(row["State"])
        seconds = elapsed_seconds(row["Elapsed"])
        tres = tres_map(row["AllocTRES"])
        cpus = tres.get("cpu", 0.0)
        gpus = gpu_count(tres)
        cpu_hours = seconds * cpus / 3600.0
        gpu_hours = seconds * gpus / 3600.0
        item: dict[str, object] = {
            "base_job_id": job_id,
            "experiment_family": family,
            "outcome_class": outcome,
            "elapsed_seconds": seconds,
            "cpu_core_hours": f"{cpu_hours:.6f}",
            "gpu_card_hours": f"{gpu_hours:.6f}",
            **row,
        }
        enriched.append(item)
        family_rows[family].append(item)
        total_cpu_hours += cpu_hours
        total_gpu_hours += gpu_hours

    unassigned = family_rows.get("historical-unassigned", [])
    if unassigned:
        ids = ", ".join(str(item["JobID"]) for item in unassigned[:20])
        raise SystemExit(f"unassigned historical jobs: {ids}")

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    leading_fields = [
        "base_job_id",
        "experiment_family",
        "outcome_class",
        "elapsed_seconds",
        "cpu_core_hours",
        "gpu_card_hours",
    ]
    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=leading_fields + original_fields)
        writer.writeheader()
        writer.writerows(enriched)

    families = {}
    for family in [item[2] for item in FAMILIES]:
        items = family_rows.get(family, [])
        states = Counter(str(item["outcome_class"]) for item in items)
        start_values = [str(item["Start"]) for item in items if str(item["Start"]) not in {"", "Unknown", "N/A"}]
        end_values = [str(item["End"]) for item in items if str(item["End"]) not in {"", "Unknown", "N/A"}]
        families[family] = {
            "rows": len(items),
            "base_jobs": len({int(item["base_job_id"]) for item in items}),
            "outcomes": dict(sorted(states.items())),
            "cpu_core_hours": round(sum(float(item["cpu_core_hours"]) for item in items), 6),
            "gpu_card_hours": round(sum(float(item["gpu_card_hours"]) for item in items), 6),
            "first_start": min(start_values) if start_values else None,
            "last_end": max(end_values) if end_values else None,
        }

    outcomes = Counter(str(item["outcome_class"]) for item in enriched)
    summary = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": "Every PRISM row retained by the Yancheng Slurm accounting database; includes successful, failed, retried, and cancelled attempts.",
        "source": {
            "path": args.source.as_posix(),
            "sha256": sha256(args.source),
            "columns": original_fields,
        },
        "totals": {
            "rows": len(enriched),
            "base_jobs": len({int(item["base_job_id"]) for item in enriched}),
            "outcomes": dict(sorted(outcomes.items())),
            "cpu_core_hours": round(total_cpu_hours, 6),
            "gpu_card_hours": round(total_gpu_hours, 6),
        },
        "families": families,
        "interpretation": {
            "row_semantics": "One sacct row per base or array-task record returned by the archival query; not one scientific experiment.",
            "resource_semantics": "Allocated TRES multiplied by elapsed wall time. Generic gres/gpu is used once; typed GPU entries are fallback only.",
            "cancelled_semantics": "Cancelled rows include both allocated cancellations and zero-allocation jobs that never ran.",
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
