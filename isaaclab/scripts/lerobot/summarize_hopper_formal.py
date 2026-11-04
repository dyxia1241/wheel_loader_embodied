#!/usr/bin/env python3
"""Create the audit summary for the completed 30-episode hopper formal gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from lerobot_bridge import (  # noqa: E402
    HOPPER_FORMAL_EPISODES,
    HOPPER_FORMAL_SPLIT_COUNTS,
    is_hopper_formal_plan,
    load_hopper_collection_plan,
)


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

    plan, specs = load_hopper_collection_plan(args.plan)
    if not is_hopper_formal_plan(plan):
        raise ValueError("Expected a formal hopper collection plan.")
    conversion = load_json(args.conversion_report)
    validation = load_json(args.validation_report)
    collection_reports = [
        load_json(args.log_dir / "episodes" / f"episode_{index:03d}_collection.json")
        for index in range(HOPPER_FORMAL_EPISODES)
    ]
    replay_reports = [
        load_json(args.log_dir / "episodes" / f"episode_{index:03d}_replay.json")
        for index in range(HOPPER_FORMAL_EPISODES)
    ]
    manifests = [
        load_json(args.staging_root / f"episode_{index:03d}" / "manifest.json")
        for index in range(HOPPER_FORMAL_EPISODES)
    ]
    if conversion.get("status") != "passed" or validation.get("status") != "passed":
        raise ValueError("Hopper formal conversion or validation did not pass.")
    if (
        validation.get("episodes") != HOPPER_FORMAL_EPISODES
        or validation.get("successful_episodes") != HOPPER_FORMAL_EPISODES
        or validation.get("split_counts") != HOPPER_FORMAL_SPLIT_COUNTS
    ):
        raise ValueError("Hopper formal episode or split gate failed.")

    criteria = plan["acceptance_criteria"]
    for index, (collection, replay, manifest, spec) in enumerate(
        zip(collection_reports, replay_reports, manifests, specs, strict=True)
    ):
        if collection.get("status") != "passed" or replay.get("status") != "passed":
            raise ValueError(f"Hopper formal episode {index} did not pass.")
        if (
            manifest.get("episode_randomization") != spec
            or collection.get("randomization_sha256") != spec["sha256"]
            or replay.get("randomization_sha256") != spec["sha256"]
        ):
            raise ValueError(f"Hopper formal episode {index} binding drifted.")
        if (
            float(replay["max_observation_error"])
            > criteria["maximum_replay_observation_error"]
            or float(replay["max_interval_reward_error"])
            > criteria["maximum_replay_interval_reward_error"]
        ):
            raise ValueError(f"Hopper formal replay {index} exceeded tolerance.")

    source_commits = {
        manifest["runtime"]["project_git_commit"] for manifest in manifests
    }
    source_hash_sets = {
        json.dumps(manifest["source_sha256"], sort_keys=True)
        for manifest in manifests
    }
    if len(source_commits) != 1 or len(source_hash_sets) != 1:
        raise ValueError("Hopper formal episodes were collected from different sources.")
    if any(bool(manifest["runtime"]["project_git_dirty"]) for manifest in manifests):
        raise ValueError("Hopper formal collection source must be a clean Git commit.")

    peak_gpu = max(
        [int(report["runtime"]["peak_total_gpu_mib"]) for report in collection_reports]
        + [int(report["peak_total_gpu_mib"]) for report in replay_reports]
    )
    minimum_memory = min(
        [
            float(report["runtime"]["minimum_available_memory_gib"])
            for report in collection_reports
        ]
        + [float(report["minimum_available_memory_gib"]) for report in replay_reports]
    )
    if (
        peak_gpu >= criteria["maximum_total_gpu_mib"]
        or minimum_memory <= criteria["minimum_available_memory_gib"]
    ):
        raise ValueError("Hopper formal resource gate failed.")

    split_frames = {name: 0 for name in HOPPER_FORMAL_SPLIT_COUNTS}
    for spec, manifest in zip(specs, manifests, strict=True):
        split_frames[spec["split"]] += int(manifest["samples"])

    summary = {
        "schema": "wheel_loader_hopper_lerobot_formal_summary_v1",
        "status": "passed",
        "purpose": "formal_30_episode_pretraining_data_gate",
        "plan": str(args.plan.resolve()),
        "plan_sha256": plan["sha256"],
        "staging_root": str(args.staging_root.resolve()),
        "dataset_dir": validation["dataset_dir"],
        "source_git_commit": next(iter(source_commits)),
        "source_git_dirty": False,
        "episodes": validation["episodes"],
        "successful_episodes": validation["successful_episodes"],
        "split_counts": validation["split_counts"],
        "split_frames": split_frames,
        "frames": validation["frames"],
        "frames_per_episode": validation["frames_per_episode"],
        "fps": validation["fps"],
        "action_dim": validation["action_dim"],
        "deployable_state_dim": validation["deployable_state_dim"],
        "privileged_state_dim": validation["privileged_state_dim"],
        "staging_bytes": directory_bytes(args.staging_root),
        "dataset_bytes": validation["dataset_bytes"],
        "dataset_tree_sha256": validation["dataset_tree_sha256"],
        "unique_randomization_specs": validation["unique_randomization_specs"],
        "unique_action_trajectories": validation["unique_action_trajectories"],
        "unique_frame_trees": validation["unique_frame_trees"],
        "parameter_coverage": validation["parameter_coverage"],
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
        "formal_30_episode_gate_passed": True,
        "hub_upload": False,
        "training_started": False,
    }
    write_json(args.output, summary)
    print("HOPPER_FORMAL_SUMMARY_PASS " + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
