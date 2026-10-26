"""Validation for the fixed three-probe V4.1 hopper canary plan."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .contract import canonical_json_sha256
from .hopper_randomization import (
    hopper_canary_profile_contract,
    validate_hopper_episode_randomization,
)


HOPPER_CANARY_PLAN_SCHEMA = "wheel_loader_hopper_canary_plan_v1"
HOPPER_CANARY_EPISODES = 3


def load_hopper_canary_plan(
    path: str | Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    plan_path = Path(path).resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or plan.get("schema") != HOPPER_CANARY_PLAN_SCHEMA:
        raise ValueError("Unsupported hopper canary plan schema.")
    embedded = plan.get("sha256")
    payload = {key: value for key, value in plan.items() if key != "sha256"}
    if not isinstance(embedded, str) or canonical_json_sha256(payload) != embedded:
        raise ValueError("Hopper canary plan SHA-256 does not match its contents.")
    if plan.get("profile") != hopper_canary_profile_contract():
        raise ValueError("Hopper canary plan profile differs from canary-v1.")
    if plan.get("count") != HOPPER_CANARY_EPISODES:
        raise ValueError("Hopper canary-v1 requires exactly three episodes.")
    episodes = plan.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != HOPPER_CANARY_EPISODES:
        raise ValueError("Hopper canary plan has the wrong episode list length.")

    specs: list[dict[str, Any]] = []
    seeds: set[int] = set()
    for expected_index, record in enumerate(episodes):
        if not isinstance(record, dict) or record.get("episode_index") != expected_index:
            raise ValueError("Hopper canary indices are not contiguous.")
        filename = f"episode_{expected_index:03d}.json"
        if record.get("spec_file") != filename:
            raise ValueError("Hopper canary plan contains an unexpected spec filename.")
        spec = json.loads((plan_path.parent / filename).read_text(encoding="utf-8"))
        digest = validate_hopper_episode_randomization(spec)
        if (
            digest != record.get("sha256")
            or spec["episode_index"] != expected_index
            or spec["seed"] != record.get("seed")
        ):
            raise ValueError(f"Hopper canary plan record differs from {filename}.")
        if spec["seed"] in seeds:
            raise ValueError("Hopper canary seeds must be unique.")
        seeds.add(spec["seed"])
        specs.append(spec)
    if plan.get("split_counts") != {"canary": HOPPER_CANARY_EPISODES}:
        raise ValueError("Hopper canary split count is inconsistent.")
    return plan, specs


__all__ = [
    "HOPPER_CANARY_EPISODES",
    "HOPPER_CANARY_PLAN_SCHEMA",
    "load_hopper_canary_plan",
]
