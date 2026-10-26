#!/usr/bin/env python3
"""Generate the deterministic three-probe V4.1 hopper canary plan."""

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
    HOPPER_CANARY_EPISODES,
    HOPPER_CANARY_PLAN_SCHEMA,
    HOPPER_CANARY_V1_RANGES,
    build_hopper_episode_randomization,
    hopper_canary_profile_contract,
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
        raise ValueError(f"Hopper plan output must be a child of {plans_root}.")
    if resolved.exists():
        if not replace:
            raise FileExistsError(f"Hopper plan output exists; pass --replace: {resolved}")
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True)
    return resolved


def nominal_parameters() -> dict[str, float]:
    return {
        name: 1.0 if name.endswith("_scale") else 0.0
        for name in HOPPER_CANARY_V1_RANGES
    }


def boundary_parameters(lower_first: bool) -> dict[str, float]:
    result: dict[str, float] = {}
    for index, (name, (minimum, maximum)) in enumerate(
        HOPPER_CANARY_V1_RANGES.items()
    ):
        use_lower = (index % 2 == 0) == lower_first
        result[name] = minimum if use_lower else maximum
    return result


def conservative_opposite_parameters() -> dict[str, float]:
    """Probe opposite signs at half amplitude after the full corner was rejected."""
    return {
        "pile_offset_x_m": -0.02,
        "pile_offset_y_m": -0.0125,
        "layer_0_y_offset_m": 0.004,
        "layer_1_y_offset_m": -0.004,
        "layer_2_y_offset_m": 0.004,
        "initial_boom_offset_rad": -0.002,
        "initial_bucket_offset_rad": 0.004,
        "dome_light_scale": 0.95,
        "key_light_scale": 1.05,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-start", type=int, default=142)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if args.seed_start < 0:
        raise ValueError("--seed-start must be non-negative.")
    output_dir = prepare_output(args.output_dir, args.replace)
    probes = [
        ("nominal", nominal_parameters()),
        ("lower_mixed", boundary_parameters(True)),
        ("opposite_half_amplitude", conservative_opposite_parameters()),
    ]
    episodes: list[dict[str, Any]] = []
    for index, (probe, parameters) in enumerate(probes):
        spec = build_hopper_episode_randomization(
            episode_index=index,
            seed=args.seed_start + index,
            parameters=parameters,
        )
        filename = f"episode_{index:03d}.json"
        write_json(output_dir / filename, spec)
        episodes.append(
            {
                "episode_index": index,
                "seed": spec["seed"],
                "split": "canary",
                "probe": probe,
                "spec_file": filename,
                "sha256": spec["sha256"],
            }
        )
    plan: dict[str, Any] = {
        "schema": HOPPER_CANARY_PLAN_SCHEMA,
        "profile": hopper_canary_profile_contract(),
        "count": HOPPER_CANARY_EPISODES,
        "seed_start": args.seed_start,
        "rejected_probe": {
            "name": "opposite_full_corner",
            "reason": "expert_did_not_reach_success_within_1350_control_steps",
            "replacement": "opposite_half_amplitude",
        },
        "split_counts": {"canary": HOPPER_CANARY_EPISODES},
        "episodes": episodes,
    }
    plan["sha256"] = canonical_json_sha256(plan)
    write_json(output_dir / "plan.json", plan)
    print(
        "HOPPER_CANARY_PLAN_PASS "
        + json.dumps(
            {
                "output_dir": str(output_dir),
                "count": HOPPER_CANARY_EPISODES,
                "sha256": plan["sha256"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
