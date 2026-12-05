"""Inventory and hash retained private PRISM evidence before archival."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    root = args.root.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir == root or root not in output_dir.parents:
        raise SystemExit("output_dir must be a child of root so it can be excluded safely")
    if args.workers < 1:
        raise SystemExit("workers must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)

    files = []
    for path in root.rglob("*"):
        if not path.is_file() or output_dir in path.parents:
            continue
        files.append(path)
    files.sort(key=lambda path: path.relative_to(root).as_posix())

    top_level: dict[str, dict[str, int]] = defaultdict(lambda: {"files": 0, "bytes": 0})
    manifest_path = output_dir / "LOCAL_FILES.sha256.tsv"
    archive_list_path = output_dir / "archive-paths.txt"
    cached: dict[str, tuple[str, int, int]] = {}
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8", newline="") as existing:
            for row in csv.DictReader(existing, delimiter="\t"):
                try:
                    cached[row["path"]] = (row["sha256"], int(row["bytes"]), int(row["mtime_ns"]))
                except (KeyError, TypeError, ValueError):
                    continue
    def inspect(path: Path) -> tuple[Path, str, str, int, int, str]:
        relative = path.relative_to(root.parent).as_posix()
        local_relative = path.relative_to(root).as_posix()
        stat = path.stat()
        prior = cached.get(relative)
        file_digest = prior[0] if prior and prior[1:] == (stat.st_size, stat.st_mtime_ns) else digest(path)
        return path, relative, local_relative, stat.st_size, stat.st_mtime_ns, file_digest

    total_bytes = 0
    with manifest_path.open("w", encoding="utf-8", newline="") as manifest, archive_list_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as archive_list, ThreadPoolExecutor(max_workers=args.workers) as executor:
        writer = csv.writer(manifest, delimiter="\t", lineterminator="\n")
        writer.writerow(["sha256", "bytes", "mtime_ns", "path"])
        for _, relative, local_relative, size, mtime_ns, file_digest in executor.map(inspect, files):
            writer.writerow([file_digest, size, mtime_ns, relative])
            archive_list.write(relative + "\n")
            top = local_relative.split("/", 1)[0]
            top_level[top]["files"] += 1
            top_level[top]["bytes"] += size
            total_bytes += size

    inventory_path = output_dir / "top-level-inventory.csv"
    with inventory_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["name", "files", "bytes"])
        for name, values in sorted(top_level.items(), key=lambda item: (-item[1]["bytes"], item[0])):
            writer.writerow([name, values["files"], values["bytes"]])

    summary = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_root": root.as_posix(),
        "excluded_output_directory": output_dir.as_posix(),
        "files": len(files),
        "bytes": total_bytes,
        "manifest_sha256": digest(manifest_path),
        "archive_paths_sha256": digest(archive_list_path),
        "top_level_entries": len(top_level),
        "note": "The output directory is excluded to prevent recursive self-archival.",
    }
    (output_dir / "local-evidence-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
