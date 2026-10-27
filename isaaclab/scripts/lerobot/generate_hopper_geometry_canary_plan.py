#!/usr/bin/env python3
"""Generate the 15-episode five-position hopper geometry canary plan."""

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
    HOPPER_GEOMETRY_CANARY_EPISODES,
    HOPPER_GEOMETRY_CANARY_PLAN_SCHEMA,
    build_hopper_episode_randomization,
    hopper_geometry_canary_profile_contract,
    load_hopper_geometry_canary_plan,
)
from lerobot_bridge.contract import canonical_json_sha256  # noqa: E402


POSITIONS = (
    ("nominal", 0.0, 0.0),
    ("x_minus", -0.30, 0.0),
    ("x_plus", 0.30, 0.0),
    ("y_near", 0.0, 0.25),
    ("y_far", 0.0, -0.25),
)
SEEDS_PER_POSITION = 3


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
    parser.add_argument("--seed-start", type=int, default=242)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if args.seed_start < 0:
        raise ValueError("--seed-start must be non-negative.")
    output_dir = prepare_output(args.output_dir, args.replace)

    episodes: list[dict[str, Any]] = []
    index = 0
    for condition, offset_x, offset_y in POSITIONS:
        for replicate in range(SEEDS_PER_POSITION):
            spec = build_hopper_episode_randomization(
                episode_index=index,
                seed=args.seed_start + index,
                parameters={
                    "hopper_offset_x_m": offset_x,
                    "hopper_offset_y_m": offset_y,
                },
                profile="hopper_geometry_canary_v1",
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
                    "replicate": replicate,
                    "spec_file": filename,
                    "sha256": spec["sha256"],
                }
            )
            index += 1
    if index != HOPPER_GEOMETRY_CANARY_EPISODES:
        raise RuntimeError("Geometry canary did not generate exactly 15 episodes.")

    plan: dict[str, Any] = {
        "schema": HOPPER_GEOMETRY_CANARY_PLAN_SCHEMA,
        "profile": hopper_geometry_canary_profile_contract(),
        "count": HOPPER_GEOMETRY_CANARY_EPISODES,
        "seed_start": args.seed_start,
        "sampling": {
            "method": "five_fixed_positions_three_seeds_each",
            "nominal_hopper_center_xy_m": [7.80, -12.00],
            "positions": [
                {"condition": name, "hopper_offset_xy_m": [x, y]}
                for name, x, y in POSITIONS
            ],
            "seeds_per_position": SEEDS_PER_POSITION,
            "physical_source_and_robot_state_fixed": True,
            "cameras_enabled": False,
        },
        "split_counts": {"canary": HOPPER_GEOMETRY_CANARY_EPISODES},
        "acceptance_criteria": {
            "required_successful_episodes": HOPPER_GEOMETRY_CANARY_EPISODES,
            "minimum_delivered_cubes_per_episode": 2,
            "minimum_hopper_clearance_m": 0.30,
            "minimum_unique_action_trajectories": len(POSITIONS),
            "maximum_total_gpu_mib": 18000,
            "minimum_available_memory_gib": 4.0,
        },
        "episodes": episodes,
    }
    plan["sha256"] = canonical_json_sha256(plan)
    write_json(output_dir / "plan.json", plan)
    load_hopper_geometry_canary_plan(output_dir / "plan.json")
    print(
        "HOPPER_GEOMETRY_CANARY_PLAN_PASS "
        + json.dumps(
            {
                "output_dir": str(output_dir),
                "count": HOPPER_GEOMETRY_CANARY_EPISODES,
                "sha256": plan["sha256"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
