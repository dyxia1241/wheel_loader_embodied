#!/usr/bin/env python3
"""Create a compact audit summary for a completed randomized LeRobot batch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--conversion-report", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    plan = load_json(args.plan)
    conversion = load_json(args.conversion_report)
    validation = load_json(args.validation_report)
    count = int(plan["count"])
    collection_reports = [
        load_json(args.log_dir / "episodes" / f"episode_{index:03d}.json")
        for index in range(count)
    ]
    manifests = [
        load_json(args.staging_root / f"episode_{index:03d}" / "manifest.json")
        for index in range(count)
    ]
    if any(report.get("status") != "passed" for report in collection_reports):
        raise ValueError("A collection report did not pass.")
    if conversion.get("status") != "passed" or validation.get("status") != "passed":
        raise ValueError("Batch conversion or validation did not pass.")
    source_commits = {
        manifest["runtime"]["project_git_commit"] for manifest in manifests
    }
    source_dirty = {bool(manifest["runtime"]["project_git_dirty"]) for manifest in manifests}
    if len(source_commits) != 1 or source_dirty != {False}:
        raise ValueError("Batch episodes were not collected from one clean source commit.")

    summary = {
        "schema": "wheel_loader_lerobot_batch_summary_v1",
        "status": "passed",
        "plan": str(args.plan.resolve()),
        "plan_sha256": plan["sha256"],
        "staging_root": str(args.staging_root.resolve()),
        "dataset_dir": validation["dataset_dir"],
        "source_git_commit": next(iter(source_commits)),
        "episodes": validation["episodes"],
        "successful_episodes": validation["successful_episodes"],
        "split_counts": validation["split_counts"],
        "frames": validation["frames"],
        "fps": validation["fps"],
        "staging_bytes": directory_bytes(args.staging_root),
        "dataset_bytes": validation["dataset_bytes"],
        "unique_randomization_specs": validation["unique_randomization_specs"],
        "unique_action_trajectories": validation["unique_action_trajectories"],
        "lifted_contained_count_min": validation["lifted_contained_count_min"],
        "lifted_contained_count_max": validation["lifted_contained_count_max"],
        "peak_total_gpu_mib": validation["peak_total_gpu_mib"],
        "minimum_available_memory_gib": validation["minimum_available_memory_gib"],
        "total_collection_wall_seconds": round(
            sum(float(report["wall_seconds"]) for report in collection_reports), 3
        ),
        "conversion_wall_seconds": conversion["wall_seconds"],
        "validation_wall_seconds": validation["wall_seconds"],
        "privileged_state_excluded_from_training": validation[
            "privileged_state_excluded_from_training"
        ],
        "conversion_report": str(args.conversion_report.resolve()),
        "validation_report": str(args.validation_report.resolve()),
        "hub_upload": False,
        "training_started": False,
    }
    write_json(args.output, summary)
    print("LEROBOT_BATCH_SUMMARY_PASS " + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
