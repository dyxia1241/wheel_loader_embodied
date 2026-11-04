#!/usr/bin/env python3
"""Generate the deterministic 30-episode target-position formal data plan."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from lerobot_bridge import (  # noqa: E402
    HOPPER_FORMAL_EPISODES,
    HOPPER_FORMAL_SPLIT_COUNTS,
    HOPPER_GEOMETRY_FORMAL_PLAN_SCHEMA,
    build_hopper_episode_randomization,
    hopper_geometry_formal_profile_contract,
    load_hopper_geometry_formal_plan,
)
from lerobot_bridge.contract import canonical_json_sha256  # noqa: E402


VALIDATION_INDICES = {8, 18, 28}
TEST_INDICES = {9, 19, 29}
MANUAL_POSITIONS = {
    0: ("diagonal_canary_near_right", 0.0284, 0.1149),
    1: ("diagonal_canary_near_left", -0.1784, 0.1149),
    2: ("diagonal_canary_far_left", -0.1784, -0.1149),
    3: ("nominal", 0.0, 0.0),
    4: ("accepted_y_near_boundary", 0.0, 0.25),
    9: ("accepted_x_negative_boundary", -0.30, 0.0),
    19: ("accepted_x_positive_boundary", 0.15, 0.0),
    29: ("accepted_y_far_boundary", 0.0, -0.25),
}


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_output(root: Path, replace: bool) -> Path:
    resolved = root.resolve()
    plans_root = (PROJECT_ROOT / "isaaclab" / "data" / "lerobot_plans").resolve()
    if not resolved.is_relative_to(plans_root) or resolved == plans_root:
        raise ValueError(f"Hopper plan output must be a child of {plans_root}.")
    if resolved.exists():
        if not replace:
            raise FileExistsError(f"Hopper plan output exists; pass --replace: {resolved}")
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True)
    return resolved


def split_for_index(index: int) -> str:
    if index in VALIDATION_INDICES:
        return "validation"
    if index in TEST_INDICES:
        return "test"
    return "train"


def positions(seed_start: int) -> list[tuple[str, float, float]]:
    """Combine accepted axial boundaries with deterministic ellipse-interior points."""

    slots = [index for index in range(HOPPER_FORMAL_EPISODES) if index not in MANUAL_POSITIONS]
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    phase = (seed_start % 360) * math.pi / 180.0
    generated: dict[int, tuple[str, float, float]] = {}
    for order, index in enumerate(slots):
        radius = 0.90 * math.sqrt((order + 0.5) / len(slots))
        angle = phase + order * golden_angle
        offset_x = -0.075 + 0.225 * radius * math.cos(angle)
        offset_y = 0.25 * radius * math.sin(angle)
        generated[index] = (
            "elliptical_golden_angle_interior",
            round(offset_x, 6),
            round(offset_y, 6),
        )
    return [
        MANUAL_POSITIONS[index] if index in MANUAL_POSITIONS else generated[index]
        for index in range(HOPPER_FORMAL_EPISODES)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-start", type=int, default=5200)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if args.seed_start < 0:
        raise ValueError("--seed-start must be non-negative.")
    output_dir = prepare_output(args.output_dir, args.replace)

    episodes: list[dict[str, Any]] = []
    sampled_positions = positions(args.seed_start)
    for index, (condition, offset_x, offset_y) in enumerate(sampled_positions):
        split = split_for_index(index)
        spec = build_hopper_episode_randomization(
            episode_index=index,
            seed=args.seed_start + index,
            parameters={
                "hopper_offset_x_m": offset_x,
                "hopper_offset_y_m": offset_y,
            },
            profile="hopper_geometry_formal_v1",
            split=split,
        )
        filename = f"episode_{index:03d}.json"
        write_json(output_dir / filename, spec)
        episodes.append(
            {
                "episode_index": index,
                "seed": spec["seed"],
                "split": split,
                "condition": condition,
                "spec_file": filename,
                "sha256": spec["sha256"],
            }
        )

    plan: dict[str, Any] = {
        "schema": HOPPER_GEOMETRY_FORMAL_PLAN_SCHEMA,
        "profile": hopper_geometry_formal_profile_contract(),
        "count": HOPPER_FORMAL_EPISODES,
        "seed_start": args.seed_start,
        "sampling": {
            "method": "accepted_axes_plus_elliptical_golden_angle",
            "active_parameters": ["hopper_offset_x_m", "hopper_offset_y_m"],
            "fixed_parameters": [],
            "nominal_hopper_center_xy_m": [7.80, -12.00],
            "collection_envelope_xy_m": [[-0.30, 0.15], [-0.25, 0.25]],
            "interior_ellipse_center_xy_m": [-0.075, 0.0],
            "interior_ellipse_half_axes_xy_m": [0.225, 0.25],
            "interior_maximum_normalized_radius": 0.90,
            "first_three_are_diagonal_canaries": True,
            "minimum_unique_action_trajectories": 24,
            "minimum_unique_values": {
                "hopper_offset_x_m": 24,
                "hopper_offset_y_m": 24,
            },
        },
        "split_policy": {
            "train": "all indices except reserved validation/test indices",
            "validation_indices": sorted(VALIDATION_INDICES),
            "test_indices": sorted(TEST_INDICES),
        },
        "split_counts": HOPPER_FORMAL_SPLIT_COUNTS,
        "acceptance_criteria": {
            "required_successful_episodes": HOPPER_FORMAL_EPISODES,
            "minimum_delivered_cubes_per_episode": 2,
            "minimum_hopper_clearance_m": 0.30,
            "maximum_replay_observation_error": 1.0e-3,
            "maximum_replay_interval_reward_error": 1.0e-3,
            "maximum_total_gpu_mib": 18000,
            "minimum_available_memory_gib": 4.0,
        },
        "episodes": episodes,
    }
    plan["sha256"] = canonical_json_sha256(plan)
    write_json(output_dir / "plan.json", plan)
    load_hopper_geometry_formal_plan(output_dir / "plan.json")
    print(
        "HOPPER_GEOMETRY_FORMAL_PLAN_PASS "
        + json.dumps(
            {
                "output_dir": str(output_dir),
                "count": HOPPER_FORMAL_EPISODES,
                "split_counts": HOPPER_FORMAL_SPLIT_COUNTS,
                "sha256": plan["sha256"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
