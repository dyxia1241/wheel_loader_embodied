#!/usr/bin/env python3
"""Generate a deterministic, stratified pilot-v1 randomization plan."""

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
    PLAN_SCHEMA,
    PILOT_V1_RANGES,
    build_episode_randomization,
    pilot_profile_contract,
)
from lerobot_bridge.contract import canonical_json_sha256  # noqa: E402


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_output(root: Path, replace: bool) -> Path:
    resolved = root.resolve()
    plans_root = (PROJECT_ROOT / "isaaclab" / "data" / "lerobot_plans").resolve()
    if not resolved.is_relative_to(plans_root) or resolved == plans_root:
        raise ValueError(f"Plan output must be a child of {plans_root}.")
    if resolved.exists():
        if not replace:
            raise FileExistsError(f"Plan output exists; pass --replace: {resolved}")
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True)
    return resolved


def parameter_at_fraction(name: str, fraction: float) -> float:
    minimum, maximum = PILOT_V1_RANGES[name]
    return minimum + fraction * (maximum - minimum)


def canary_parameters(index: int) -> dict[str, float]:
    """Return five fixed probes: nominal, both corners, and two mixed corners."""
    names = tuple(PILOT_V1_RANGES)
    if index == 0:
        return {
            name: 1.0 if name.endswith("_scale") else 0.0
            for name in names
        }
    elif index == 1:
        fractions = [0.0] * len(names)
    elif index == 2:
        fractions = [1.0] * len(names)
    elif index == 3:
        fractions = [float(item % 2) for item in range(len(names))]
    elif index == 4:
        fractions = [float((item + 1) % 2) for item in range(len(names))]
    else:
        raise ValueError("Canary index must be in [0, 4].")
    return {
        name: parameter_at_fraction(name, fraction)
        for name, fraction in zip(names, fractions, strict=True)
    }


def stratified_parameters(count: int, plan_seed: int) -> list[dict[str, float]]:
    """Latin-hypercube samples with independently shuffled bins per parameter."""
    rng = random.Random(plan_seed)
    result = [dict() for _ in range(count)]
    for name, (minimum, maximum) in PILOT_V1_RANGES.items():
        bins = list(range(count))
        rng.shuffle(bins)
        for index, bin_index in enumerate(bins):
            fraction = (bin_index + rng.random()) / count
            result[index][name] = minimum + fraction * (maximum - minimum)
    return result


def replacement_parameters(
    indices: list[int], replacement_seed: int
) -> list[dict[str, float]]:
    """Draw deterministic replacement candidates across the full approved box."""
    result = []
    for index in indices:
        rng = random.Random(replacement_seed * 10_000 + index)
        result.append({
            name: minimum + rng.random() * (maximum - minimum)
            for name, (minimum, maximum) in PILOT_V1_RANGES.items()
        })
    return result


def split_for_index(index: int, count: int) -> str:
    validation_count = max(1, round(count * 0.10)) if count >= 10 else 0
    test_count = max(1, round(count * 0.10)) if count >= 10 else 0
    if index >= count - test_count:
        return "test"
    if index >= count - test_count - validation_count:
        return "validation"
    return "train"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--plan-seed", type=int, default=20261022)
    parser.add_argument("--reject-indices", nargs="*", type=int, default=[])
    parser.add_argument("--replacement-seed", type=int, default=20261023)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if not 5 <= args.count <= 1000:
        raise ValueError("--count must be between 5 and 1000.")
    if args.seed_start < 0 or args.plan_seed < 0 or args.replacement_seed < 0:
        raise ValueError("Seeds must be non-negative.")
    rejected_indices = sorted(set(args.reject_indices))
    if len(rejected_indices) != len(args.reject_indices):
        raise ValueError("--reject-indices must not contain duplicates.")
    if any(index < 5 or index >= args.count for index in rejected_indices):
        raise ValueError("Rejected indices must exclude canaries and stay inside the plan.")

    output_dir = prepare_output(args.output_dir, args.replace)
    samples = stratified_parameters(args.count, args.plan_seed)
    for index in range(min(5, args.count)):
        samples[index] = canary_parameters(index)
    rejected_records: list[dict[str, Any]] = []
    replacements = replacement_parameters(rejected_indices, args.replacement_seed)
    for index, replacement in zip(rejected_indices, replacements, strict=True):
        original = build_episode_randomization(
            episode_index=index,
            seed=args.seed_start + index,
            split=split_for_index(index, args.count),
            parameters=samples[index],
        )
        rejected_records.append(
            {
                "episode_index": index,
                "rejected_spec_sha256": original["sha256"],
            }
        )
        samples[index] = replacement

    episodes: list[dict[str, Any]] = []
    for index, parameters in enumerate(samples):
        spec = build_episode_randomization(
            episode_index=index,
            seed=args.seed_start + index,
            split=split_for_index(index, args.count),
            parameters=parameters,
        )
        filename = f"episode_{index:03d}.json"
        write_json(output_dir / filename, spec)
        episodes.append(
            {
                "episode_index": index,
                "seed": spec["seed"],
                "split": spec["split"],
                "spec_file": filename,
                "sha256": spec["sha256"],
                "canary": index < 5,
            }
        )

    plan: dict[str, Any] = {
        "schema": PLAN_SCHEMA,
        "profile": pilot_profile_contract(),
        "count": args.count,
        "plan_seed": args.plan_seed,
        "seed_start": args.seed_start,
        "canary_indices": list(range(min(5, args.count))),
        "successful_only_selection": {
            "preflight": "state_feedback_expert_camera_free_isolated_process",
            "rejected_candidates": rejected_records,
            "replacement_seed": args.replacement_seed,
        },
        "split_counts": {
            split: sum(item["split"] == split for item in episodes)
            for split in ("train", "validation", "test")
        },
        "episodes": episodes,
    }
    plan["sha256"] = canonical_json_sha256(plan)
    write_json(output_dir / "plan.json", plan)
    print(
        "LEROBOT_PLAN_PASS "
        + json.dumps(
            {
                "output_dir": str(output_dir),
                "count": args.count,
                "sha256": plan["sha256"],
                "split_counts": plan["split_counts"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
