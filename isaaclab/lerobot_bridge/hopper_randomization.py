"""Versioned, conservative randomization for V4.1 hopper data collection."""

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

# The formal data gate deliberately uses the half-amplitude envelope that passed
# the canary in both perturbation directions. The rejected full opposite corner
# therefore cannot silently enter the 30-episode dataset.
HOPPER_FORMAL_V1_RANGES: dict[str, tuple[float, float]] = {
    "pile_offset_x_m": (-0.03, -0.01),
    "pile_offset_y_m": (-0.0125, 0.0125),
    "layer_0_y_offset_m": (-0.004, 0.004),
    "layer_1_y_offset_m": (-0.004, 0.004),
    "layer_2_y_offset_m": (-0.004, 0.004),
    "initial_boom_offset_rad": (-0.002, 0.002),
    "initial_bucket_offset_rad": (-0.004, 0.004),
    "dome_light_scale": (0.95, 1.05),
    "key_light_scale": (0.95, 1.05),
}

HOPPER_FIXED_CONTRACT: dict[str, Any] = {
    "hopper_pose_and_geometry": True,
    "camera_intrinsics_and_extrinsics": True,
    "cube_size_mass_and_friction": True,
    "loader_root_pose": True,
    "expert_policy_and_action_ranges": True,
    "num_envs": 1,
    "camera_count": 1,
}

HOPPER_CANARY_V1_PROFILE: dict[str, Any] = {
    "schema": HOPPER_RANDOMIZATION_PROFILE_SCHEMA,
    "name": "hopper_canary_v1",
    "sampling": "three_fixed_probes",
    "parameters": {
        name: {"minimum": bounds[0], "maximum": bounds[1]}
        for name, bounds in HOPPER_CANARY_V1_RANGES.items()
    },
    "fixed": deepcopy(HOPPER_FIXED_CONTRACT),
}
HOPPER_CANARY_V1_PROFILE["sha256"] = canonical_json_sha256(
    HOPPER_CANARY_V1_PROFILE
)

HOPPER_FORMAL_V1_PROFILE: dict[str, Any] = {
    "schema": HOPPER_RANDOMIZATION_PROFILE_SCHEMA,
    "name": "hopper_formal_v1",
    "sampling": "axis_stratified_physics_plus_latin_hypercube_lighting_30",
    "parameters": {
        name: {"minimum": bounds[0], "maximum": bounds[1]}
        for name, bounds in HOPPER_FORMAL_V1_RANGES.items()
    },
    "fixed": deepcopy(HOPPER_FIXED_CONTRACT),
    "derived_from": {
        "profile": "hopper_canary_v1",
        "accepted_envelope": "half_amplitude",
        "rejected_region_excluded": "opposite_full_corner",
    },
}
HOPPER_FORMAL_V1_PROFILE["sha256"] = canonical_json_sha256(
    HOPPER_FORMAL_V1_PROFILE
)

HOPPER_FORMAL_V2_RANGES: dict[str, tuple[float, float]] = {
    "pile_offset_x_m": (-0.04, 0.0),
    "pile_offset_y_m": (0.0, 0.0),
    "layer_0_y_offset_m": (0.0, 0.0),
    "layer_1_y_offset_m": (0.0, 0.0),
    "layer_2_y_offset_m": (0.0, 0.0),
    "initial_boom_offset_rad": (0.0, 0.0),
    "initial_bucket_offset_rad": (0.0, 0.0),
    "dome_light_scale": (0.90, 1.10),
    "key_light_scale": (0.90, 1.10),
}

HOPPER_FORMAL_V2_PROFILE: dict[str, Any] = {
    "schema": HOPPER_RANDOMIZATION_PROFILE_SCHEMA,
    "name": "hopper_formal_v2",
    "sampling": "compensated_pile_x_plus_latin_hypercube_lighting_30",
    "parameters": {
        name: {"minimum": bounds[0], "maximum": bounds[1]}
        for name, bounds in HOPPER_FORMAL_V2_RANGES.items()
    },
    "fixed": deepcopy(HOPPER_FIXED_CONTRACT),
    "derived_from": {
        "profile": "hopper_formal_v1",
        "accepted_axes": [
            "pile_offset_x_m",
            "dome_light_scale",
            "key_light_scale",
        ],
        "fixed_after_preflight": [
            "pile_offset_y_m",
            "layer_0_y_offset_m",
            "layer_1_y_offset_m",
            "layer_2_y_offset_m",
            "initial_boom_offset_rad",
            "initial_bucket_offset_rad",
        ],
        "rejected_probe": "initial_bucket_offset_rad_positive_0.001",
    },
}
HOPPER_FORMAL_V2_PROFILE["sha256"] = canonical_json_sha256(
    HOPPER_FORMAL_V2_PROFILE
)

HOPPER_FORMAL_V3_RANGES: dict[str, tuple[float, float]] = {
    "pile_offset_x_m": (0.0, 0.0),
    "pile_offset_y_m": (0.0, 0.0),
    "layer_0_y_offset_m": (0.0, 0.0),
    "layer_1_y_offset_m": (0.0, 0.0),
    "layer_2_y_offset_m": (0.0, 0.0),
    "initial_boom_offset_rad": (0.0, 0.0),
    "initial_bucket_offset_rad": (0.0, 0.0),
    "dome_light_scale": (0.90, 1.10),
    "key_light_scale": (0.90, 1.10),
}

HOPPER_GEOMETRY_CANARY_V1_RANGES: dict[str, tuple[float, float]] = {
    "hopper_offset_x_m": (-0.30, 0.30),
    "hopper_offset_y_m": (-0.25, 0.25),
}

# The 15 Hz held-action collector passed the negative X and both Y mechanical
# boundaries, but its +0.30 m RGB probe delivered only one stable cube.  The
# +0.15 m midpoint passed with two cubes, so data collection uses this narrower
# positive-X envelope while the wider mechanical canary remains unchanged.
HOPPER_GEOMETRY_COLLECTION_V1_RANGES: dict[str, tuple[float, float]] = {
    "hopper_offset_x_m": (-0.30, 0.15),
    "hopper_offset_y_m": (-0.25, 0.25),
}

HOPPER_FORMAL_V3_PROFILE: dict[str, Any] = {
    "schema": HOPPER_RANDOMIZATION_PROFILE_SCHEMA,
    "name": "hopper_formal_v3",
    "sampling": "latin_hypercube_lighting_only_30",
    "parameters": {
        name: {"minimum": bounds[0], "maximum": bounds[1]}
        for name, bounds in HOPPER_FORMAL_V3_RANGES.items()
    },
    "fixed": deepcopy(HOPPER_FIXED_CONTRACT),
    "derived_from": {
        "profile": "hopper_formal_v2",
        "accepted_axes": ["dome_light_scale", "key_light_scale"],
        "physical_randomization_deferred": True,
        "reason": "fixed feeder and current expert are not robust to pile-pose shifts",
    },
}
HOPPER_FORMAL_V3_PROFILE["sha256"] = canonical_json_sha256(
    HOPPER_FORMAL_V3_PROFILE
)

HOPPER_GEOMETRY_CANARY_V1_PROFILE: dict[str, Any] = {
    "schema": HOPPER_RANDOMIZATION_PROFILE_SCHEMA,
    "name": "hopper_geometry_canary_v1",
    "sampling": "five_fixed_hopper_positions_three_seeds_each",
    "parameters": {
        name: {"minimum": bounds[0], "maximum": bounds[1]}
        for name, bounds in HOPPER_GEOMETRY_CANARY_V1_RANGES.items()
    },
    "fixed": {
        **{
            key: deepcopy(item)
            for key, item in HOPPER_FIXED_CONTRACT.items()
            if key != "hopper_pose_and_geometry"
        },
        "pile_pose_and_cube_layout": True,
        "initial_joint_positions": True,
        "lighting": True,
        "hopper_shape_and_material": True,
    },
    "task_space_semantics": {
        "translation": "rigid_xy_translation",
        "translated_together": [
            "collision_geometry",
            "visual_geometry",
            "success_volume",
            "safety_volume",
            "approach_markers",
            "expert_target",
        ],
    },
}
HOPPER_GEOMETRY_CANARY_V1_PROFILE["sha256"] = canonical_json_sha256(
    HOPPER_GEOMETRY_CANARY_V1_PROFILE
)

HOPPER_GEOMETRY_COLLECTION_V1_PROFILE: dict[str, Any] = {
    "schema": HOPPER_RANDOMIZATION_PROFILE_SCHEMA,
    "name": "hopper_geometry_collection_v1",
    "sampling": "bounded_target_position_collection",
    "parameters": {
        name: {"minimum": bounds[0], "maximum": bounds[1]}
        for name, bounds in HOPPER_GEOMETRY_COLLECTION_V1_RANGES.items()
    },
    "fixed": deepcopy(HOPPER_GEOMETRY_CANARY_V1_PROFILE["fixed"]),
    "task_space_semantics": deepcopy(
        HOPPER_GEOMETRY_CANARY_V1_PROFILE["task_space_semantics"]
    ),
    "derived_from": {
        "profile": "hopper_geometry_canary_v1",
        "mechanical_envelope_xy_m": [[-0.30, 0.30], [-0.25, 0.25]],
        "held_action_rgb_positive_x_pass_m": 0.15,
        "held_action_rgb_positive_x_rejected_m": 0.30,
    },
}
HOPPER_GEOMETRY_COLLECTION_V1_PROFILE["sha256"] = canonical_json_sha256(
    HOPPER_GEOMETRY_COLLECTION_V1_PROFILE
)

HOPPER_GEOMETRY_FORMAL_V1_PROFILE: dict[str, Any] = {
    "schema": HOPPER_RANDOMIZATION_PROFILE_SCHEMA,
    "name": "hopper_geometry_formal_v1",
    "sampling": "bounded_target_position_formal_30",
    "parameters": deepcopy(HOPPER_GEOMETRY_COLLECTION_V1_PROFILE["parameters"]),
    "fixed": deepcopy(HOPPER_GEOMETRY_COLLECTION_V1_PROFILE["fixed"]),
    "task_space_semantics": deepcopy(
        HOPPER_GEOMETRY_COLLECTION_V1_PROFILE["task_space_semantics"]
    ),
    "derived_from": {
        "profile": "hopper_geometry_collection_v1",
        "accepted_axis_probes": [
            [-0.30, 0.0],
            [0.15, 0.0],
            [0.0, -0.25],
            [0.0, 0.25],
        ],
        "interior_sampling": "elliptical_golden_angle",
        "physical_source_robot_camera_and_lighting_fixed": True,
    },
}
HOPPER_GEOMETRY_FORMAL_V1_PROFILE["sha256"] = canonical_json_sha256(
    HOPPER_GEOMETRY_FORMAL_V1_PROFILE
)

HOPPER_RANDOMIZATION_PROFILES = {
    HOPPER_CANARY_V1_PROFILE["name"]: (
        HOPPER_CANARY_V1_PROFILE,
        HOPPER_CANARY_V1_RANGES,
        {"canary"},
    ),
    HOPPER_FORMAL_V1_PROFILE["name"]: (
        HOPPER_FORMAL_V1_PROFILE,
        HOPPER_FORMAL_V1_RANGES,
        {"train", "validation", "test"},
    ),
    HOPPER_FORMAL_V2_PROFILE["name"]: (
        HOPPER_FORMAL_V2_PROFILE,
        HOPPER_FORMAL_V2_RANGES,
        {"train", "validation", "test"},
    ),
    HOPPER_FORMAL_V3_PROFILE["name"]: (
        HOPPER_FORMAL_V3_PROFILE,
        HOPPER_FORMAL_V3_RANGES,
        {"train", "validation", "test"},
    ),
    HOPPER_GEOMETRY_CANARY_V1_PROFILE["name"]: (
        HOPPER_GEOMETRY_CANARY_V1_PROFILE,
        HOPPER_GEOMETRY_CANARY_V1_RANGES,
        {"canary"},
    ),
    HOPPER_GEOMETRY_COLLECTION_V1_PROFILE["name"]: (
        HOPPER_GEOMETRY_COLLECTION_V1_PROFILE,
        HOPPER_GEOMETRY_COLLECTION_V1_RANGES,
        {"canary"},
    ),
    HOPPER_GEOMETRY_FORMAL_V1_PROFILE["name"]: (
        HOPPER_GEOMETRY_FORMAL_V1_PROFILE,
        HOPPER_GEOMETRY_COLLECTION_V1_RANGES,
        {"train", "validation", "test"},
    ),
}


def hopper_canary_profile_contract() -> dict[str, Any]:
    return deepcopy(HOPPER_CANARY_V1_PROFILE)


def hopper_formal_profile_contract() -> dict[str, Any]:
    return deepcopy(HOPPER_FORMAL_V3_PROFILE)


def hopper_geometry_canary_profile_contract() -> dict[str, Any]:
    return deepcopy(HOPPER_GEOMETRY_CANARY_V1_PROFILE)


def hopper_geometry_collection_profile_contract() -> dict[str, Any]:
    return deepcopy(HOPPER_GEOMETRY_COLLECTION_V1_PROFILE)


def hopper_geometry_formal_profile_contract() -> dict[str, Any]:
    return deepcopy(HOPPER_GEOMETRY_FORMAL_V1_PROFILE)


def hopper_profile_contract(profile: str) -> dict[str, Any]:
    if profile not in HOPPER_RANDOMIZATION_PROFILES:
        raise ValueError(f"Unsupported hopper randomization profile: {profile}.")
    return deepcopy(HOPPER_RANDOMIZATION_PROFILES[profile][0])


def build_hopper_episode_randomization(
    *,
    episode_index: int,
    seed: int,
    parameters: dict[str, float],
    profile: str = "hopper_canary_v1",
    split: str = "canary",
) -> dict[str, Any]:
    if profile not in HOPPER_RANDOMIZATION_PROFILES:
        raise ValueError(f"Unsupported hopper randomization profile: {profile}.")
    profile_contract, ranges, _ = HOPPER_RANDOMIZATION_PROFILES[profile]
    value: dict[str, Any] = {
        "schema": HOPPER_RANDOMIZATION_SPEC_SCHEMA,
        "profile": profile_contract["name"],
        "profile_sha256": profile_contract["sha256"],
        "episode_index": episode_index,
        "seed": seed,
        "split": split,
        "parameters": {
            name: float(parameters[name]) for name in ranges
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
    profile_name = value.get("profile")
    if profile_name not in HOPPER_RANDOMIZATION_PROFILES:
        raise ValueError(f"Unsupported hopper randomization profile: {profile_name}.")
    profile_contract, ranges, allowed_splits = HOPPER_RANDOMIZATION_PROFILES[
        profile_name
    ]
    if value.get("profile_sha256") != profile_contract["sha256"]:
        raise ValueError("Hopper randomization profile digest does not match its name.")
    if not isinstance(value.get("episode_index"), int) or value["episode_index"] < 0:
        raise ValueError("Hopper episode_index must be a non-negative integer.")
    if not isinstance(value.get("seed"), int) or value["seed"] < 0:
        raise ValueError("Hopper seed must be a non-negative integer.")
    if value.get("split") not in allowed_splits:
        raise ValueError(
            f"Hopper split {value.get('split')} is invalid for profile {profile_name}."
        )
    parameters = value.get("parameters")
    if not isinstance(parameters, dict) or set(parameters) != set(
        ranges
    ):
        raise ValueError("Hopper randomization parameters differ from its profile.")
    for name, (minimum, maximum) in ranges.items():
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
    if value["profile"] in {
        "hopper_geometry_canary_v1",
        "hopper_geometry_collection_v1",
        "hopper_geometry_formal_v1",
    }:
        offset_x = float(parameters["hopper_offset_x_m"])
        offset_y = float(parameters["hopper_offset_y_m"])
        cfg.pile_xy_jitter = (0.0, 0.0)
        cfg.pile_xy_offset = (0.0, 0.0)
        cfg.pile_layer_xy_offsets = ((0.0, 0.0),) * 3
        cfg.initial_boom_offset_rad = 0.0
        cfg.initial_bucket_offset_rad = 0.0
        cfg.hopper_geometry_offset_xy = (offset_x, offset_y)
        cfg.hopper_center_xy = (
            float(cfg.hopper_center_xy[0]) + offset_x,
            float(cfg.hopper_center_xy[1]) + offset_y,
        )
        translated_assets = (
            "hopper_floor",
            "hopper_left_wall",
            "hopper_right_wall",
            "hopper_near_wall",
            "hopper_far_wall",
            "hopper_stop_line",
            "hopper_left_marker",
            "hopper_right_marker",
        )
        for name in translated_assets:
            asset = getattr(cfg.scene, name)
            position = asset.init_state.pos
            asset.init_state.pos = (
                float(position[0]) + offset_x,
                float(position[1]) + offset_y,
                float(position[2]),
            )
        return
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
    "HOPPER_FORMAL_V1_PROFILE",
    "HOPPER_FORMAL_V1_RANGES",
    "HOPPER_FORMAL_V2_PROFILE",
    "HOPPER_FORMAL_V2_RANGES",
    "HOPPER_FORMAL_V3_PROFILE",
    "HOPPER_FORMAL_V3_RANGES",
    "HOPPER_GEOMETRY_CANARY_V1_PROFILE",
    "HOPPER_GEOMETRY_CANARY_V1_RANGES",
    "HOPPER_GEOMETRY_COLLECTION_V1_PROFILE",
    "HOPPER_GEOMETRY_COLLECTION_V1_RANGES",
    "HOPPER_RANDOMIZATION_PROFILE_SCHEMA",
    "HOPPER_RANDOMIZATION_PROFILES",
    "HOPPER_RANDOMIZATION_SPEC_SCHEMA",
    "apply_hopper_episode_randomization",
    "build_hopper_episode_randomization",
    "hopper_canary_profile_contract",
    "hopper_formal_profile_contract",
    "hopper_geometry_canary_profile_contract",
    "hopper_geometry_collection_profile_contract",
    "hopper_profile_contract",
    "validate_hopper_episode_randomization",
]
