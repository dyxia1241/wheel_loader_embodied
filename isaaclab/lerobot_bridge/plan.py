"""Validation for deterministic multi-episode randomization plans."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .contract import canonical_json_sha256
from .randomization import pilot_profile_contract, validate_episode_randomization


PLAN_SCHEMA = "wheel_loader_randomization_plan_v1"


def load_episode_plan(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load a plan and all referenced specs while rejecting drift or path traversal."""
    plan_path = Path(path).resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA:
        raise ValueError("Unsupported randomization plan schema.")
    embedded = plan.get("sha256")
    payload = {key: value for key, value in plan.items() if key != "sha256"}
    if not isinstance(embedded, str) or canonical_json_sha256(payload) != embedded:
        raise ValueError("Randomization plan SHA-256 does not match its contents.")
    if plan.get("profile") != pilot_profile_contract():
        raise ValueError("Randomization plan profile differs from pilot_v1.")

    count = plan.get("count")
    episodes = plan.get("episodes")
    if not isinstance(count, int) or not 5 <= count <= 1000:
        raise ValueError("Randomization plan count is outside [5, 1000].")
    if not isinstance(episodes, list) or len(episodes) != count:
        raise ValueError("Randomization plan episode list has the wrong length.")

    specs: list[dict[str, Any]] = []
    seeds: set[int] = set()
    for expected_index, record in enumerate(episodes):
        if not isinstance(record, dict) or record.get("episode_index") != expected_index:
            raise ValueError("Randomization plan indices are not contiguous.")
        filename = record.get("spec_file")
        if filename != f"episode_{expected_index:03d}.json":
            raise ValueError("Randomization plan contains an unexpected spec filename.")
        spec_path = plan_path.parent / filename
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if not isinstance(spec, dict):
            raise ValueError(f"Randomization spec {filename} is not a JSON object.")
        digest = validate_episode_randomization(spec)
        if (
            digest != record.get("sha256")
            or spec["episode_index"] != expected_index
            or spec["seed"] != record.get("seed")
            or spec["split"] != record.get("split")
        ):
            raise ValueError(f"Randomization plan record differs from {filename}.")
        if spec["seed"] in seeds:
            raise ValueError("Randomization plan seeds must be unique.")
        seeds.add(spec["seed"])
        specs.append(spec)

    split_counts = {
        split: sum(spec["split"] == split for spec in specs)
        for split in ("train", "validation", "test")
    }
    if plan.get("split_counts") != split_counts:
        raise ValueError("Randomization plan split counts do not match its specs.")
    return plan, specs


__all__ = ["PLAN_SCHEMA", "load_episode_plan"]
