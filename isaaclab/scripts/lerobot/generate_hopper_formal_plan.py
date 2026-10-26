#!/usr/bin/env python3
"""Generate the deterministic 30-episode V4.1 hopper formal data plan."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from lerobot_bridge import (  # noqa: E402
    HOPPER_FORMAL_EPISODES,
    HOPPER_FORMAL_PLAN_SCHEMA,
    HOPPER_FORMAL_SPLIT_COUNTS,
    HOPPER_FORMAL_V1_RANGES,
    build_hopper_episode_randomization,
    hopper_formal_profile_contract,
    load_hopper_formal_plan,
)
from lerobot_bridge.contract import canonical_json_sha256  # noqa: E402


VALIDATION_INDICES = {8, 18, 28}
TEST_INDICES = {9, 19, 29}
PHYSICAL_PARAMETERS = tuple(
    name for name in HOPPER_FORMAL_V1_RANGES if not name.endswith("_scale")
)
LIGHT_PARAMETERS = tuple(
    name for name in HOPPER_FORMAL_V1_RANGES if name.endswith("_scale")
)
PHYSICAL_LEVELS = (-0.75, -0.25, 0.25, 0.75)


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


def axis_stratified_parameters(
    seed_start: int,
) -> list[tuple[str, float, dict[str, float]]]:
    """Vary one physical factor at a time while independently varying lighting."""
    count = HOPPER_FORMAL_EPISODES
    midpoint = {
        name: 0.5 * (minimum + maximum)
        for name, (minimum, maximum) in HOPPER_FORMAL_V1_RANGES.items()
    }
    candidates: list[tuple[str, float, dict[str, float]]] = []
    for name in PHYSICAL_PARAMETERS:
        minimum, maximum = HOPPER_FORMAL_V1_RANGES[name]
        half_width = 0.5 * (maximum - minimum)
        for level in PHYSICAL_LEVELS:
            parameters = dict(midpoint)
            parameters[name] = round(midpoint[name] + level * half_width, 12)
            candidates.append((name, level, parameters))
    while len(candidates) < count:
        candidates.append(("visual_only", 0.0, dict(midpoint)))
    random.Random(seed_start + 104729).shuffle(candidates)

    for parameter_index, name in enumerate(LIGHT_PARAMETERS):
        minimum, maximum = HOPPER_FORMAL_V1_RANGES[name]
        bins = list(range(count))
        random.Random(seed_start + 7919 * (parameter_index + 1)).shuffle(bins)
        width = maximum - minimum
        for index, bin_index in enumerate(bins):
            candidates[index][2][name] = round(
                minimum + ((bin_index + 0.5) / count) * width,
                12,
            )
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-start", type=int, default=4200)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if args.seed_start < 0:
        raise ValueError("--seed-start must be non-negative.")
    output_dir = prepare_output(args.output_dir, args.replace)

    episodes: list[dict[str, Any]] = []
    for index, (dominant_parameter, normalized_level, parameters) in enumerate(
        axis_stratified_parameters(args.seed_start)
    ):
        split = split_for_index(index)
        spec = build_hopper_episode_randomization(
            episode_index=index,
            seed=args.seed_start + index,
            parameters=parameters,
            profile="hopper_formal_v1",
            split=split,
        )
        filename = f"episode_{index:03d}.json"
        write_json(output_dir / filename, spec)
        episodes.append(
            {
                "episode_index": index,
                "seed": spec["seed"],
                "split": split,
                "stratum": "axis_stratified_physics",
                "dominant_parameter": dominant_parameter,
                "normalized_level": normalized_level,
                "spec_file": filename,
                "sha256": spec["sha256"],
            }
        )

    plan: dict[str, Any] = {
        "schema": HOPPER_FORMAL_PLAN_SCHEMA,
        "profile": hopper_formal_profile_contract(),
        "count": HOPPER_FORMAL_EPISODES,
        "seed_start": args.seed_start,
        "sampling": {
            "method": "axis_stratified_physics_plus_latin_hypercube_lighting",
            "physical_design": "one_factor_at_a_time",
            "physical_levels": list(PHYSICAL_LEVELS),
            "lighting_bins_per_parameter": HOPPER_FORMAL_EPISODES,
            "boundary_points_excluded": True,
            "failed_canary_region_excluded": "opposite_full_corner",
            "failed_independent_lhs_combination_excluded": True,
            "minimum_unique_values": {
                **{name: 5 for name in PHYSICAL_PARAMETERS},
                **{name: HOPPER_FORMAL_EPISODES for name in LIGHT_PARAMETERS},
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
    load_hopper_formal_plan(output_dir / "plan.json")
    print(
        "HOPPER_FORMAL_PLAN_PASS "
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
