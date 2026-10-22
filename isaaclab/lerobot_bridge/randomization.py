"""Versioned, explicit randomization for LeRobot pilot collection."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .contract import canonical_json_sha256


RANDOMIZATION_SPEC_SCHEMA = "wheel_loader_episode_randomization_v1"
RANDOMIZATION_PROFILE_SCHEMA = "wheel_loader_randomization_profile_v1"

PILOT_V1_RANGES: dict[str, tuple[float, float]] = {
    # The validated scripted expert can move the pile toward the loader. A
    # positive offset lets this particular loose pile settle into a blocking
    # wall before contact, so it is excluded from the successful-only pilot.
    "pile_offset_x_m": (-0.10, 0.0),
    "pile_offset_y_m": (-0.05, 0.05),
    "layer_0_y_offset_m": (-0.01, 0.01),
    "layer_1_y_offset_m": (-0.01, 0.01),
    "layer_2_y_offset_m": (-0.01, 0.01),
    "initial_boom_offset_rad": (-0.01, 0.01),
    "initial_bucket_offset_rad": (-0.015, 0.015),
    "expert_motion_scale": (0.90, 1.10),
    "dome_light_scale": (0.85, 1.15),
    "key_light_scale": (0.85, 1.15),
}

PILOT_V1_PROFILE: dict[str, Any] = {
    "schema": RANDOMIZATION_PROFILE_SCHEMA,
    "name": "pilot_v1",
    "sampling": "explicit_stratified_plan",
    "parameters": {
        name: {"minimum": bounds[0], "maximum": bounds[1]}
        for name, bounds in PILOT_V1_RANGES.items()
    },
    "fixed": {
        "camera_intrinsics_and_extrinsics": True,
        "cube_size_mass_and_friction": True,
        "loader_heading": True,
        "num_envs": 1,
        "camera_count": 1,
    },
}
PILOT_V1_PROFILE["sha256"] = canonical_json_sha256(PILOT_V1_PROFILE)


def pilot_profile_contract() -> dict[str, Any]:
    """Return a detached copy suitable for embedding in task metadata."""
    return deepcopy(PILOT_V1_PROFILE)


def build_episode_randomization(
    *,
    episode_index: int,
    seed: int,
    split: str,
    parameters: dict[str, float],
) -> dict[str, Any]:
    """Build and validate one immutable pilot-v1 episode specification."""
    value: dict[str, Any] = {
        "schema": RANDOMIZATION_SPEC_SCHEMA,
        "profile": PILOT_V1_PROFILE["name"],
        "profile_sha256": PILOT_V1_PROFILE["sha256"],
        "episode_index": episode_index,
        "seed": seed,
        "split": split,
        "parameters": {name: float(parameters[name]) for name in PILOT_V1_RANGES},
    }
    value["sha256"] = canonical_json_sha256(value)
    validate_episode_randomization(value)
    return value


def validate_episode_randomization(value: dict[str, Any]) -> str:
    """Validate a pilot-v1 sample and return its digest."""
    if value.get("schema") != RANDOMIZATION_SPEC_SCHEMA:
        raise ValueError(f"Unsupported randomization schema: {value.get('schema')}.")
    if value.get("profile") != PILOT_V1_PROFILE["name"]:
        raise ValueError(f"Unsupported randomization profile: {value.get('profile')}.")
    if value.get("profile_sha256") != PILOT_V1_PROFILE["sha256"]:
        raise ValueError("Randomization profile digest does not match pilot_v1.")
    if not isinstance(value.get("episode_index"), int) or value["episode_index"] < 0:
        raise ValueError("episode_index must be a non-negative integer.")
    if not isinstance(value.get("seed"), int) or value["seed"] < 0:
        raise ValueError("seed must be a non-negative integer.")
    if value.get("split") not in {"train", "validation", "test", "canary"}:
        raise ValueError("split must be train, validation, test, or canary.")
    parameters = value.get("parameters")
    if not isinstance(parameters, dict) or set(parameters) != set(PILOT_V1_RANGES):
        raise ValueError("Randomization parameters differ from the pilot_v1 profile.")
    for name, (minimum, maximum) in PILOT_V1_RANGES.items():
        sample = parameters[name]
        if isinstance(sample, bool) or not isinstance(sample, (int, float)):
            raise ValueError(f"Randomization parameter {name} is not numeric.")
        if not minimum <= float(sample) <= maximum:
            raise ValueError(
                f"Randomization parameter {name}={sample} is outside [{minimum}, {maximum}]."
            )
    embedded = value.get("sha256")
    payload = {key: item for key, item in value.items() if key != "sha256"}
    if not isinstance(embedded, str) or canonical_json_sha256(payload) != embedded:
        raise ValueError("Randomization specification SHA-256 does not match its contents.")
    return embedded


def apply_episode_randomization(cfg: Any, value: dict[str, Any]) -> None:
    """Apply one validated specification before constructing the Isaac environment."""
    validate_episode_randomization(value)
    parameters = value["parameters"]
    cfg.pile_xy_jitter = (0.0, 0.0)
    cfg.pile_xy_offset = (
        float(parameters["pile_offset_x_m"]),
        float(parameters["pile_offset_y_m"]),
    )
    cfg.pile_layer_xy_offsets = (
        (0.0, float(parameters["layer_0_y_offset_m"])),
        (0.0, float(parameters["layer_1_y_offset_m"])),
        (0.0, float(parameters["layer_2_y_offset_m"])),
    )
    cfg.initial_boom_offset_rad = float(parameters["initial_boom_offset_rad"])
    cfg.initial_bucket_offset_rad = float(parameters["initial_bucket_offset_rad"])
    cfg.expert_motion_scale = float(parameters["expert_motion_scale"])
    cfg.scene.dome_light.spawn.intensity *= float(parameters["dome_light_scale"])
    cfg.scene.key_light.spawn.intensity *= float(parameters["key_light_scale"])


__all__ = [
    "PILOT_V1_PROFILE",
    "PILOT_V1_RANGES",
    "RANDOMIZATION_PROFILE_SCHEMA",
    "RANDOMIZATION_SPEC_SCHEMA",
    "apply_episode_randomization",
    "build_episode_randomization",
    "pilot_profile_contract",
    "validate_episode_randomization",
]
