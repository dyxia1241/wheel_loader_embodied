"""Versioned, conservative randomization for the V4.1 hopper canary gate."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .contract import canonical_json_sha256


HOPPER_RANDOMIZATION_SPEC_SCHEMA = "wheel_loader_hopper_randomization_v1"
HOPPER_RANDOMIZATION_PROFILE_SCHEMA = "wheel_loader_hopper_randomization_profile_v1"

HOPPER_CANARY_V1_RANGES: dict[str, tuple[float, float]] = {
    "pile_offset_x_m": (-0.04, 0.0),
    "pile_offset_y_m": (-0.025, 0.025),
    "layer_0_y_offset_m": (-0.008, 0.008),
    "layer_1_y_offset_m": (-0.008, 0.008),
    "layer_2_y_offset_m": (-0.008, 0.008),
    "initial_boom_offset_rad": (-0.004, 0.004),
    "initial_bucket_offset_rad": (-0.008, 0.008),
    "dome_light_scale": (0.90, 1.10),
    "key_light_scale": (0.90, 1.10),
}

HOPPER_CANARY_V1_PROFILE: dict[str, Any] = {
    "schema": HOPPER_RANDOMIZATION_PROFILE_SCHEMA,
    "name": "hopper_canary_v1",
    "sampling": "three_fixed_probes",
    "parameters": {
        name: {"minimum": bounds[0], "maximum": bounds[1]}
        for name, bounds in HOPPER_CANARY_V1_RANGES.items()
    },
    "fixed": {
        "hopper_pose_and_geometry": True,
        "camera_intrinsics_and_extrinsics": True,
        "cube_size_mass_and_friction": True,
        "loader_root_pose": True,
        "expert_policy_and_action_ranges": True,
        "num_envs": 1,
        "camera_count": 1,
    },
}
HOPPER_CANARY_V1_PROFILE["sha256"] = canonical_json_sha256(
    HOPPER_CANARY_V1_PROFILE
)


def hopper_canary_profile_contract() -> dict[str, Any]:
    return deepcopy(HOPPER_CANARY_V1_PROFILE)


def build_hopper_episode_randomization(
    *,
    episode_index: int,
    seed: int,
    parameters: dict[str, float],
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "schema": HOPPER_RANDOMIZATION_SPEC_SCHEMA,
        "profile": HOPPER_CANARY_V1_PROFILE["name"],
        "profile_sha256": HOPPER_CANARY_V1_PROFILE["sha256"],
        "episode_index": episode_index,
        "seed": seed,
        "split": "canary",
        "parameters": {
            name: float(parameters[name]) for name in HOPPER_CANARY_V1_RANGES
        },
    }
    value["sha256"] = canonical_json_sha256(value)
    validate_hopper_episode_randomization(value)
    return value


def validate_hopper_episode_randomization(value: dict[str, Any]) -> str:
    if value.get("schema") != HOPPER_RANDOMIZATION_SPEC_SCHEMA:
        raise ValueError(
            f"Unsupported hopper randomization schema: {value.get('schema')}."
        )
    if value.get("profile") != HOPPER_CANARY_V1_PROFILE["name"]:
        raise ValueError(
            f"Unsupported hopper randomization profile: {value.get('profile')}."
        )
    if value.get("profile_sha256") != HOPPER_CANARY_V1_PROFILE["sha256"]:
        raise ValueError("Hopper randomization profile digest does not match canary-v1.")
    if not isinstance(value.get("episode_index"), int) or value["episode_index"] < 0:
        raise ValueError("Hopper episode_index must be a non-negative integer.")
    if not isinstance(value.get("seed"), int) or value["seed"] < 0:
        raise ValueError("Hopper seed must be a non-negative integer.")
    if value.get("split") != "canary":
        raise ValueError("The small hopper quality gate uses only the canary split.")
    parameters = value.get("parameters")
    if not isinstance(parameters, dict) or set(parameters) != set(
        HOPPER_CANARY_V1_RANGES
    ):
        raise ValueError("Hopper randomization parameters differ from canary-v1.")
    for name, (minimum, maximum) in HOPPER_CANARY_V1_RANGES.items():
        sample = parameters[name]
        if isinstance(sample, bool) or not isinstance(sample, (int, float)):
            raise ValueError(f"Hopper randomization parameter {name} is not numeric.")
        if not minimum <= float(sample) <= maximum:
            raise ValueError(
                f"Hopper randomization parameter {name}={sample} is outside "
                f"[{minimum}, {maximum}]."
            )
    embedded = value.get("sha256")
    payload = {key: item for key, item in value.items() if key != "sha256"}
    if not isinstance(embedded, str) or canonical_json_sha256(payload) != embedded:
        raise ValueError("Hopper randomization SHA-256 does not match its contents.")
    return embedded


def apply_hopper_episode_randomization(cfg: Any, value: dict[str, Any]) -> None:
    """Apply one validated probe before constructing the Isaac environment."""
    validate_hopper_episode_randomization(value)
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
    cfg.scene.dome_light.spawn.intensity *= float(parameters["dome_light_scale"])
    cfg.scene.key_light.spawn.intensity *= float(parameters["key_light_scale"])


__all__ = [
    "HOPPER_CANARY_V1_PROFILE",
    "HOPPER_CANARY_V1_RANGES",
    "HOPPER_RANDOMIZATION_PROFILE_SCHEMA",
    "HOPPER_RANDOMIZATION_SPEC_SCHEMA",
    "apply_hopper_episode_randomization",
    "build_hopper_episode_randomization",
    "hopper_canary_profile_contract",
    "validate_hopper_episode_randomization",
]
