#!/usr/bin/env python3
"""Create the audit summary for the completed three-episode hopper canary gate."""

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
        load_json(args.log_dir / "episodes" / f"episode_{index:03d}_collection.json")
        for index in range(count)
    ]
    replay_reports = [
        load_json(args.log_dir / "episodes" / f"episode_{index:03d}_replay.json")
        for index in range(count)
    ]
    manifests = [
        load_json(args.staging_root / f"episode_{index:03d}" / "manifest.json")
        for index in range(count)
    ]
    specs = [
        load_json(args.plan.parent / f"episode_{index:03d}.json")
        for index in range(count)
    ]
    if conversion.get("status") != "passed" or validation.get("status") != "passed":
        raise ValueError("Hopper canary conversion or validation did not pass.")
    for index, (collection, replay, manifest, spec) in enumerate(
        zip(collection_reports, replay_reports, manifests, specs, strict=True)
    ):
        if collection.get("status") != "passed" or replay.get("status") != "passed":
            raise ValueError(f"Hopper canary episode {index} did not pass.")
        if (
            manifest.get("episode_randomization") != spec
            or collection.get("randomization_sha256") != spec["sha256"]
            or replay.get("randomization_sha256") != spec["sha256"]
        ):
            raise ValueError(f"Hopper canary episode {index} binding drifted.")
        if (
            float(replay["max_observation_error"]) > 1.0e-3
            or float(replay["max_interval_reward_error"]) > 1.0e-3
        ):
            raise ValueError(f"Hopper canary replay {index} exceeded tolerance.")

    source_commits = {
        manifest["runtime"]["project_git_commit"] for manifest in manifests
    }
    source_hash_sets = {
        json.dumps(manifest["source_sha256"], sort_keys=True)
        for manifest in manifests
    }
    if len(source_commits) != 1 or len(source_hash_sets) != 1:
        raise ValueError("Hopper canary episodes were collected from different sources.")
    peak_gpu = max(
        [
            int(report["runtime"]["peak_total_gpu_mib"])
            for report in collection_reports
        ]
        + [int(report["peak_total_gpu_mib"]) for report in replay_reports]
    )
    minimum_memory = min(
        [
            float(report["runtime"]["minimum_available_memory_gib"])
            for report in collection_reports
        ]
        + [
            float(report["minimum_available_memory_gib"])
            for report in replay_reports
        ]
    )
    summary = {
        "schema": "wheel_loader_hopper_lerobot_canary_summary_v1",
        "status": "passed",
        "purpose": "pre_30_episode_randomization_and_pipeline_gate",
        "plan": str(args.plan.resolve()),
        "plan_sha256": plan["sha256"],
        "staging_root": str(args.staging_root.resolve()),
        "dataset_dir": validation["dataset_dir"],
        "source_git_commit": next(iter(source_commits)),
        "source_git_dirty": any(
            bool(manifest["runtime"]["project_git_dirty"]) for manifest in manifests
        ),
        "episodes": validation["episodes"],
        "successful_episodes": validation["successful_episodes"],
        "frames": validation["frames"],
        "frames_per_episode": validation["frames_per_episode"],
        "fps": validation["fps"],
        "action_dim": validation["action_dim"],
        "deployable_state_dim": validation["deployable_state_dim"],
        "privileged_state_dim": validation["privileged_state_dim"],
        "staging_bytes": directory_bytes(args.staging_root),
        "dataset_bytes": validation["dataset_bytes"],
        "unique_randomization_specs": validation["unique_randomization_specs"],
        "unique_action_trajectories": validation["unique_action_trajectories"],
        "unique_frame_trees": validation["unique_frame_trees"],
        "delivered_count_min": validation["delivered_count_min"],
        "delivered_count_max": validation["delivered_count_max"],
        "minimum_hopper_clearance_m": validation["minimum_hopper_clearance_m"],
        "replay_max_observation_error": max(
            float(report["max_observation_error"]) for report in replay_reports
        ),
        "replay_max_interval_reward_error": max(
            float(report["max_interval_reward_error"]) for report in replay_reports
        ),
        "peak_total_gpu_mib": peak_gpu,
        "minimum_available_memory_gib": minimum_memory,
        "total_collection_wall_seconds": round(
            sum(float(report["wall_seconds"]) for report in collection_reports), 3
        ),
        "total_replay_wall_seconds": round(
            sum(float(report["wall_seconds"]) for report in replay_reports), 3
        ),
        "conversion_wall_seconds": conversion["wall_seconds"],
        "validation_wall_seconds": validation["wall_seconds"],
        "privileged_state_excluded_from_training": validation[
            "privileged_state_excluded_from_training"
        ],
        "conversion_report": str(args.conversion_report.resolve()),
        "validation_report": str(args.validation_report.resolve()),
        "formal_30_episode_gate_passed": False,
        "hub_upload": False,
        "training_started": False,
    }
    write_json(args.output, summary)
    print("HOPPER_CANARY_SUMMARY_PASS " + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
