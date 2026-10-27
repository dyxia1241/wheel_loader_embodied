#!/usr/bin/env python3
"""Summarize one RGB episode for each accepted hopper geometry condition."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from lerobot_bridge import (  # noqa: E402
    load_hopper_geometry_canary_plan,
    load_hopper_staged_episode,
)


PROBE_INDICES = (0, 3, 6, 9, 12)


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--reports-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    plan, specs = load_hopper_geometry_canary_plan(args.plan)
    nominal_center = plan["sampling"]["nominal_hopper_center_xy_m"]
    source_commits: set[str] = set()
    action_digests: set[str] = set()
    frame_digests: set[str] = set()
    peak_gpu: list[int] = []
    available_memory: list[float] = []
    episodes: list[dict[str, Any]] = []

    for probe_index, episode_index in enumerate(PROBE_INDICES):
        spec = specs[episode_index]
        plan_record = plan["episodes"][episode_index]
        staging_dir = args.staging_root / f"probe_{probe_index:03d}"
        report_path = args.reports_dir / f"probe_{probe_index:03d}.json"
        manifest, arrays = load_hopper_staged_episode(staging_dir)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        expected_center = [
            round(nominal_center[0] + spec["parameters"]["hopper_offset_x_m"], 6),
            round(nominal_center[1] + spec["parameters"]["hopper_offset_y_m"], 6),
        ]
        if (
            manifest.get("episode_randomization") != spec
            or manifest.get("success") is not True
            or manifest.get("cameras_enabled") is not True
            or manifest.get("camera_count") != 1
            or manifest.get("hopper_center_xy") != expected_center
            or int(manifest.get("delivered_count", 0)) < 2
            or float(manifest.get("minimum_hopper_clearance_m", -1.0)) < 0.30
            or report.get("status") != "passed"
            or report.get("randomization_sha256") != spec["sha256"]
        ):
            raise ValueError(f"Geometry visual probe {probe_index} failed its contract.")
        runtime = manifest.get("runtime", {})
        if (
            runtime.get("project_git_dirty") is not False
            or "peak_total_gpu_mib" not in runtime
            or "minimum_available_memory_gib" not in runtime
        ):
            raise ValueError(f"Geometry visual probe {probe_index} lacks clean resources.")
        action_digest = hashlib.sha256(arrays["action"].tobytes()).hexdigest()
        frame_digest = manifest["artifacts"]["frames"]["sha256"]
        action_digests.add(action_digest)
        frame_digests.add(frame_digest)
        source_commits.add(str(runtime["project_git_commit"]))
        peak_gpu.append(int(runtime["peak_total_gpu_mib"]))
        available_memory.append(float(runtime["minimum_available_memory_gib"]))
        episodes.append(
            {
                "probe_index": probe_index,
                "plan_episode_index": episode_index,
                "condition": plan_record["condition"],
                "seed": spec["seed"],
                "hopper_center_xy": expected_center,
                "samples": int(manifest["samples"]),
                "delivered_count": int(manifest["delivered_count"]),
                "minimum_hopper_clearance_m": float(
                    manifest["minimum_hopper_clearance_m"]
                ),
                "action_sha256": action_digest,
                "frames_sha256": frame_digest,
                "staging_dir": str(staging_dir.resolve()),
            }
        )

    if len(action_digests) != len(PROBE_INDICES):
        raise ValueError("RGB geometry probes did not produce five action trajectories.")
    if len(frame_digests) != len(PROBE_INDICES):
        raise ValueError("RGB geometry probes did not produce five distinct frame trees.")
    if len(source_commits) != 1:
        raise ValueError("RGB geometry probes were collected from different source commits.")
    if max(peak_gpu) >= 18000 or min(available_memory) <= 4.0:
        raise ValueError("RGB geometry probe exceeded its resource envelope.")

    summary = {
        "schema": "wheel_loader_hopper_geometry_visual_probe_summary_v1",
        "status": "passed",
        "purpose": "confirm_rgb_and_action_diversity_across_hopper_targets",
        "plan": str(args.plan.resolve()),
        "plan_sha256": plan["sha256"],
        "source_git_commit": next(iter(source_commits)),
        "episodes": len(episodes),
        "successful_episodes": len(episodes),
        "conditions": [episode["condition"] for episode in episodes],
        "frames": sum(episode["samples"] for episode in episodes),
        "frames_per_episode": [episode["samples"] for episode in episodes],
        "unique_action_trajectories": len(action_digests),
        "unique_frame_trees": len(frame_digests),
        "delivered_count_min": min(
            episode["delivered_count"] for episode in episodes
        ),
        "minimum_hopper_clearance_m": min(
            episode["minimum_hopper_clearance_m"] for episode in episodes
        ),
        "peak_total_gpu_mib": max(peak_gpu),
        "minimum_available_memory_gib": min(available_memory),
        "episodes_detail": episodes,
        "conversion_started": False,
        "training_started": False,
        "visual_probe_passed": True,
    }
    write_json(args.output, summary)
    print("HOPPER_GEOMETRY_VISUAL_SUMMARY_PASS " + json.dumps(summary))


if __name__ == "__main__":
    main()
