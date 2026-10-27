#!/usr/bin/env python3
"""Validate and summarize the 15-episode camera-free hopper geometry canary."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from lerobot_bridge import (  # noqa: E402
    HOPPER_GEOMETRY_CANARY_EPISODES,
    load_hopper_geometry_canary_plan,
)


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--reports-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    plan, specs = load_hopper_geometry_canary_plan(args.plan)
    nominal_center = plan["sampling"]["nominal_hopper_center_xy_m"]
    reports: list[dict[str, Any]] = []
    conditions = Counter()
    condition_steps: dict[str, list[int]] = defaultdict(list)
    action_digests: set[str] = set()
    source_commits: set[str] = set()
    peak_gpu: list[int] = []
    available_memory: list[float] = []

    for index, (record, spec) in enumerate(zip(plan["episodes"], specs, strict=True)):
        path = args.reports_dir / f"episode_{index:03d}.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        expected_center = [
            round(nominal_center[0] + spec["parameters"]["hopper_offset_x_m"], 6),
            round(nominal_center[1] + spec["parameters"]["hopper_offset_y_m"], 6),
        ]
        if (
            report.get("status") != "passed"
            or report.get("success") is not True
            or report.get("episode_randomization") != spec
            or report.get("randomization_sha256") != spec["sha256"]
            or report.get("hopper_center_xy") != expected_center
            or int(report.get("delivered_count", 0)) < 2
            or report.get("hopper_safety_violation") is not False
            or float(report.get("minimum_hopper_clearance_m", -1.0)) < 0.30
            or report.get("cameras_enabled") is not False
            or report.get("num_envs") != 1
            or report.get("source_git_dirty") is not False
        ):
            raise ValueError(f"Geometry canary episode {index} failed its contract.")
        runtime = report.get("runtime", {})
        if "peak_total_gpu_mib" not in runtime or "minimum_available_memory_gib" not in runtime:
            raise ValueError(f"Geometry canary episode {index} lacks resource measurements.")
        condition = record["condition"]
        conditions[condition] += 1
        condition_steps[condition].append(int(report["steps"]))
        action_digests.add(str(report["action_trajectory_sha256"]))
        source_commits.add(str(report["source_git_commit"]))
        peak_gpu.append(int(runtime["peak_total_gpu_mib"]))
        available_memory.append(float(runtime["minimum_available_memory_gib"]))
        reports.append(report)

    expected_conditions = {entry["condition"] for entry in plan["sampling"]["positions"]}
    if len(reports) != HOPPER_GEOMETRY_CANARY_EPISODES:
        raise ValueError("Geometry canary report count is not 15.")
    if set(conditions) != expected_conditions or set(conditions.values()) != {3}:
        raise ValueError("Geometry canary does not contain three runs per position.")
    minimum_unique = int(
        plan["acceptance_criteria"]["minimum_unique_action_trajectories"]
    )
    if len(action_digests) < minimum_unique:
        raise ValueError("Geometry canary did not create enough distinct action trajectories.")
    if len(source_commits) != 1:
        raise ValueError("Geometry canary reports were collected from different source commits.")
    if max(peak_gpu) >= 18000 or min(available_memory) <= 4.0:
        raise ValueError("Geometry canary exceeded its resource envelope.")

    summary = {
        "schema": "wheel_loader_hopper_geometry_canary_summary_v1",
        "status": "passed",
        "purpose": "target_coupled_hopper_position_randomization_gate",
        "plan": str(args.plan.resolve()),
        "plan_sha256": plan["sha256"],
        "source_git_commit": next(iter(source_commits)),
        "episodes": len(reports),
        "successful_episodes": len(reports),
        "condition_counts": dict(sorted(conditions.items())),
        "condition_steps": dict(sorted(condition_steps.items())),
        "unique_action_trajectories": len(action_digests),
        "delivered_count_min": min(int(report["delivered_count"]) for report in reports),
        "minimum_hopper_clearance_m": min(
            float(report["minimum_hopper_clearance_m"]) for report in reports
        ),
        "peak_total_gpu_mib": max(peak_gpu),
        "minimum_available_memory_gib": min(available_memory),
        "total_wall_seconds": round(
            sum(float(report["wall_seconds"]) for report in reports), 3
        ),
        "cameras_enabled": False,
        "training_started": False,
        "geometry_canary_passed": True,
    }
    write_json(args.output, summary)
    print("HOPPER_GEOMETRY_CANARY_SUMMARY_PASS " + json.dumps(summary))


if __name__ == "__main__":
    main()
