#!/usr/bin/env python3
"""Generate the five-position RGB probe for the accepted collection envelope."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from lerobot_bridge import (  # noqa: E402
    HOPPER_GEOMETRY_VISUAL_EPISODES,
    HOPPER_GEOMETRY_VISUAL_PLAN_SCHEMA,
    build_hopper_episode_randomization,
    hopper_geometry_collection_profile_contract,
    load_hopper_geometry_visual_plan,
)
from lerobot_bridge.contract import canonical_json_sha256  # noqa: E402


POSITIONS = (
    ("nominal", 0.0, 0.0),
    ("x_minus", -0.30, 0.0),
    ("x_plus", 0.15, 0.0),
    ("y_near", 0.0, 0.25),
    ("y_far", 0.0, -0.25),
)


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-start", type=int, default=342)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if args.seed_start < 0:
        raise ValueError("--seed-start must be non-negative.")
    output_dir = prepare_output(args.output_dir, args.replace)

    episodes: list[dict[str, Any]] = []
    for index, (condition, offset_x, offset_y) in enumerate(POSITIONS):
        spec = build_hopper_episode_randomization(
            episode_index=index,
            seed=args.seed_start + index,
            parameters={
                "hopper_offset_x_m": offset_x,
                "hopper_offset_y_m": offset_y,
            },
            profile="hopper_geometry_collection_v1",
            split="canary",
        )
        filename = f"episode_{index:03d}.json"
        write_json(output_dir / filename, spec)
        episodes.append(
            {
                "episode_index": index,
                "seed": spec["seed"],
                "split": "canary",
                "condition": condition,
                "spec_file": filename,
                "sha256": spec["sha256"],
            }
        )

    plan: dict[str, Any] = {
        "schema": HOPPER_GEOMETRY_VISUAL_PLAN_SCHEMA,
        "profile": hopper_geometry_collection_profile_contract(),
        "count": HOPPER_GEOMETRY_VISUAL_EPISODES,
        "seed_start": args.seed_start,
        "sampling": {
            "method": "five_fixed_collection_positions_one_rgb_episode_each",
            "nominal_hopper_center_xy_m": [7.80, -12.00],
            "positions": [
                {"condition": name, "hopper_offset_xy_m": [x, y]}
                for name, x, y in POSITIONS
            ],
            "mechanical_canary_envelope_xy_m": [[-0.30, 0.30], [-0.25, 0.25]],
            "rgb_collection_envelope_xy_m": [[-0.30, 0.15], [-0.25, 0.25]],
            "rejected_rgb_boundary_xy_m": [0.30, 0.0],
            "physical_source_and_robot_state_fixed": True,
            "cameras_enabled": True,
        },
        "split_counts": {"canary": HOPPER_GEOMETRY_VISUAL_EPISODES},
        "acceptance_criteria": {
            "required_successful_episodes": HOPPER_GEOMETRY_VISUAL_EPISODES,
            "minimum_delivered_cubes_per_episode": 2,
            "minimum_hopper_clearance_m": 0.30,
            "minimum_unique_action_trajectories": len(POSITIONS),
            "minimum_unique_frame_trees": len(POSITIONS),
            "maximum_total_gpu_mib": 18000,
            "minimum_available_memory_gib": 4.0,
        },
        "episodes": episodes,
    }
    plan["sha256"] = canonical_json_sha256(plan)
    write_json(output_dir / "plan.json", plan)
    load_hopper_geometry_visual_plan(output_dir / "plan.json")
    print(
        "HOPPER_GEOMETRY_VISUAL_PLAN_PASS "
        + json.dumps(
            {
                "output_dir": str(output_dir),
                "count": HOPPER_GEOMETRY_VISUAL_EPISODES,
                "sha256": plan["sha256"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
