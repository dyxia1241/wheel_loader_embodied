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
    HOPPER_FORMAL_V3_RANGES,
    build_hopper_episode_randomization,
    hopper_formal_profile_contract,
    load_hopper_formal_plan,
)
from lerobot_bridge.contract import canonical_json_sha256  # noqa: E402


VALIDATION_INDICES = {8, 18, 28}
TEST_INDICES = {9, 19, 29}
ACTIVE_PARAMETERS = tuple(
    name
    for name, (minimum, maximum) in HOPPER_FORMAL_V3_RANGES.items()
    if minimum < maximum
)
FIXED_PARAMETERS = tuple(
    name
    for name, (minimum, maximum) in HOPPER_FORMAL_V3_RANGES.items()
    if minimum == maximum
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


def split_for_index(index: int) -> str:
    if index in VALIDATION_INDICES:
        return "validation"
    if index in TEST_INDICES:
        return "test"
    return "train"


def safe_latin_hypercube_parameters(seed_start: int) -> list[dict[str, float]]:
    """Stratify only the two lighting axes accepted by formal-v3."""
    count = HOPPER_FORMAL_EPISODES
    parameters_by_episode = [{
        name: 0.5 * (minimum + maximum)
        for name, (minimum, maximum) in HOPPER_FORMAL_V3_RANGES.items()
    } for _ in range(count)]
    for parameter_index, name in enumerate(ACTIVE_PARAMETERS):
        minimum, maximum = HOPPER_FORMAL_V3_RANGES[name]
        bins = list(range(count))
        random.Random(seed_start + 7919 * (parameter_index + 1)).shuffle(bins)
        width = maximum - minimum
        for index, bin_index in enumerate(bins):
            parameters_by_episode[index][name] = round(
                minimum + ((bin_index + 0.5) / count) * width,
                12,
            )
    return parameters_by_episode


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
    for index, parameters in enumerate(safe_latin_hypercube_parameters(args.seed_start)):
        split = split_for_index(index)
        spec = build_hopper_episode_randomization(
            episode_index=index,
            seed=args.seed_start + index,
            parameters=parameters,
            profile="hopper_formal_v3",
            split=split,
        )
        filename = f"episode_{index:03d}.json"
        write_json(output_dir / filename, spec)
        episodes.append(
            {
                "episode_index": index,
                "seed": spec["seed"],
                "split": split,
                "stratum": "safe_latin_hypercube_bin_centers",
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
            "method": "safe_latin_hypercube_bin_centers",
            "active_parameters": list(ACTIVE_PARAMETERS),
            "fixed_parameters": list(FIXED_PARAMETERS),
            "bins_per_active_parameter": HOPPER_FORMAL_EPISODES,
            "boundary_points_excluded": True,
            "failed_canary_region_excluded": "opposite_full_corner",
            "failed_formal_v1_regions_excluded": [
                "independent_multi_physics_lhs",
                "initial_bucket_offset_rad_positive_0.001",
                "pile_offset_x_m_randomization",
            ],
            "physical_randomization_deferred": True,
            "minimum_unique_action_trajectories": 1,
            "minimum_unique_values": {
                **{name: HOPPER_FORMAL_EPISODES for name in ACTIVE_PARAMETERS},
                **{name: 1 for name in FIXED_PARAMETERS},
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
