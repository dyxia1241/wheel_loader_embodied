"""Validation for versioned V4.1 hopper collection plans."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .contract import canonical_json_sha256
from .hopper_randomization import (
    hopper_canary_profile_contract,
    hopper_formal_profile_contract,
    hopper_geometry_canary_profile_contract,
    hopper_geometry_collection_profile_contract,
    hopper_geometry_formal_profile_contract,
    validate_hopper_episode_randomization,
)


HOPPER_CANARY_PLAN_SCHEMA = "wheel_loader_hopper_canary_plan_v1"
HOPPER_CANARY_EPISODES = 3
HOPPER_FORMAL_PLAN_SCHEMA = "wheel_loader_hopper_formal_plan_v3"
HOPPER_FORMAL_EPISODES = 30
HOPPER_FORMAL_SPLIT_COUNTS = {"train": 24, "validation": 3, "test": 3}
HOPPER_GEOMETRY_CANARY_PLAN_SCHEMA = "wheel_loader_hopper_geometry_canary_plan_v1"
HOPPER_GEOMETRY_CANARY_EPISODES = 15
HOPPER_GEOMETRY_VISUAL_PLAN_SCHEMA = "wheel_loader_hopper_geometry_visual_plan_v1"
HOPPER_GEOMETRY_VISUAL_EPISODES = 5
HOPPER_GEOMETRY_FORMAL_PLAN_SCHEMA = "wheel_loader_hopper_geometry_formal_plan_v1"


def hopper_plan_staging_dirname(plan: dict[str, Any], episode_index: int) -> str:
    """Return the on-disk staging directory name for a versioned plan episode."""

    if not isinstance(episode_index, int) or not 0 <= episode_index < plan.get("count", 0):
        raise ValueError("Hopper staging episode index is outside the collection plan.")
    prefix = "probe" if plan.get("schema") == HOPPER_GEOMETRY_VISUAL_PLAN_SCHEMA else "episode"
    return f"{prefix}_{episode_index:03d}"


def _load_hopper_plan(
    path: str | Path,
    *,
    expected_schema: str,
    expected_count: int,
    expected_profile: dict[str, Any],
    expected_split_counts: dict[str, int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    plan_path = Path(path).resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or plan.get("schema") != expected_schema:
        raise ValueError(f"Unsupported hopper plan schema: {plan.get('schema')}.")
    embedded = plan.get("sha256")
    payload = {key: value for key, value in plan.items() if key != "sha256"}
    if not isinstance(embedded, str) or canonical_json_sha256(payload) != embedded:
        raise ValueError("Hopper plan SHA-256 does not match its contents.")
    if plan.get("profile") != expected_profile:
        raise ValueError("Hopper plan profile differs from its versioned contract.")
    if plan.get("count") != expected_count:
        raise ValueError(f"Hopper plan requires exactly {expected_count} episodes.")
    episodes = plan.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != expected_count:
        raise ValueError("Hopper plan has the wrong episode list length.")

    specs: list[dict[str, Any]] = []
    seeds: set[int] = set()
    digests: set[str] = set()
    observed_split_counts = {name: 0 for name in expected_split_counts}
    for expected_index, record in enumerate(episodes):
        if not isinstance(record, dict) or record.get("episode_index") != expected_index:
            raise ValueError("Hopper plan indices are not contiguous.")
        filename = f"episode_{expected_index:03d}.json"
        if record.get("spec_file") != filename:
            raise ValueError("Hopper plan contains an unexpected spec filename.")
        spec = json.loads((plan_path.parent / filename).read_text(encoding="utf-8"))
        digest = validate_hopper_episode_randomization(spec)
        if (
            digest != record.get("sha256")
            or spec["episode_index"] != expected_index
            or spec["seed"] != record.get("seed")
            or spec["split"] != record.get("split")
            or spec["profile"] != expected_profile["name"]
        ):
            raise ValueError(f"Hopper plan record differs from {filename}.")
        if spec["seed"] in seeds:
            raise ValueError("Hopper plan seeds must be unique.")
        if digest in digests:
            raise ValueError("Hopper plan randomization specifications must be unique.")
        if spec["split"] not in observed_split_counts:
            raise ValueError(f"Unexpected hopper split: {spec['split']}.")
        seeds.add(spec["seed"])
        digests.add(digest)
        observed_split_counts[spec["split"]] += 1
        specs.append(spec)
    if plan.get("split_counts") != expected_split_counts:
        raise ValueError("Hopper plan split count contract is inconsistent.")
    if observed_split_counts != expected_split_counts:
        raise ValueError("Hopper plan observed split counts are inconsistent.")
    return plan, specs


def load_hopper_canary_plan(
    path: str | Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return _load_hopper_plan(
        path,
        expected_schema=HOPPER_CANARY_PLAN_SCHEMA,
        expected_count=HOPPER_CANARY_EPISODES,
        expected_profile=hopper_canary_profile_contract(),
        expected_split_counts={"canary": HOPPER_CANARY_EPISODES},
    )


def load_hopper_formal_plan(
    path: str | Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return _load_hopper_plan(
        path,
        expected_schema=HOPPER_FORMAL_PLAN_SCHEMA,
        expected_count=HOPPER_FORMAL_EPISODES,
        expected_profile=hopper_formal_profile_contract(),
        expected_split_counts=HOPPER_FORMAL_SPLIT_COUNTS,
    )


def load_hopper_geometry_canary_plan(
    path: str | Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return _load_hopper_plan(
        path,
        expected_schema=HOPPER_GEOMETRY_CANARY_PLAN_SCHEMA,
        expected_count=HOPPER_GEOMETRY_CANARY_EPISODES,
        expected_profile=hopper_geometry_canary_profile_contract(),
        expected_split_counts={"canary": HOPPER_GEOMETRY_CANARY_EPISODES},
    )


def load_hopper_geometry_visual_plan(
    path: str | Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return _load_hopper_plan(
        path,
        expected_schema=HOPPER_GEOMETRY_VISUAL_PLAN_SCHEMA,
        expected_count=HOPPER_GEOMETRY_VISUAL_EPISODES,
        expected_profile=hopper_geometry_collection_profile_contract(),
        expected_split_counts={"canary": HOPPER_GEOMETRY_VISUAL_EPISODES},
    )


def load_hopper_geometry_formal_plan(
    path: str | Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return _load_hopper_plan(
        path,
        expected_schema=HOPPER_GEOMETRY_FORMAL_PLAN_SCHEMA,
        expected_count=HOPPER_FORMAL_EPISODES,
        expected_profile=hopper_geometry_formal_profile_contract(),
        expected_split_counts=HOPPER_FORMAL_SPLIT_COUNTS,
    )


def is_hopper_formal_plan(plan: dict[str, Any]) -> bool:
    return plan.get("schema") in {
        HOPPER_FORMAL_PLAN_SCHEMA,
        HOPPER_GEOMETRY_FORMAL_PLAN_SCHEMA,
    }


def load_hopper_collection_plan(
    path: str | Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    plan_path = Path(path).resolve()
    value = json.loads(plan_path.read_text(encoding="utf-8"))
    schema = value.get("schema") if isinstance(value, dict) else None
    if schema == HOPPER_CANARY_PLAN_SCHEMA:
        return load_hopper_canary_plan(plan_path)
    if schema == HOPPER_FORMAL_PLAN_SCHEMA:
        return load_hopper_formal_plan(plan_path)
    if schema == HOPPER_GEOMETRY_CANARY_PLAN_SCHEMA:
        return load_hopper_geometry_canary_plan(plan_path)
    if schema == HOPPER_GEOMETRY_VISUAL_PLAN_SCHEMA:
        return load_hopper_geometry_visual_plan(plan_path)
    if schema == HOPPER_GEOMETRY_FORMAL_PLAN_SCHEMA:
        return load_hopper_geometry_formal_plan(plan_path)
    raise ValueError(f"Unsupported hopper collection plan schema: {schema}.")


__all__ = [
    "HOPPER_CANARY_EPISODES",
    "HOPPER_CANARY_PLAN_SCHEMA",
    "HOPPER_FORMAL_EPISODES",
    "HOPPER_FORMAL_PLAN_SCHEMA",
    "HOPPER_FORMAL_SPLIT_COUNTS",
    "HOPPER_GEOMETRY_CANARY_EPISODES",
    "HOPPER_GEOMETRY_CANARY_PLAN_SCHEMA",
    "HOPPER_GEOMETRY_VISUAL_EPISODES",
    "HOPPER_GEOMETRY_VISUAL_PLAN_SCHEMA",
    "HOPPER_GEOMETRY_FORMAL_PLAN_SCHEMA",
    "hopper_plan_staging_dirname",
    "is_hopper_formal_plan",
    "load_hopper_collection_plan",
    "load_hopper_canary_plan",
    "load_hopper_formal_plan",
    "load_hopper_geometry_canary_plan",
    "load_hopper_geometry_visual_plan",
    "load_hopper_geometry_formal_plan",
]
