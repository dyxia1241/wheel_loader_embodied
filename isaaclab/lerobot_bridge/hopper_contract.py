"""Immutable LeRobot data contract for the V4.1 scoop-turn-dump task."""

from __future__ import annotations

from typing import Any

from .contract import LEROBOT_PIN, canonical_json_sha256


HOPPER_DATASET_CONTRACT_SCHEMA = "wheel_loader_hopper_lerobot_contract_v2"
HOPPER_STAGING_SCHEMA = "wheel_loader_hopper_lerobot_staging_v2"
HOPPER_RECOVERY_DATASET_CONTRACT_SCHEMA = (
    "wheel_loader_hopper_recovery_lerobot_contract_v1"
)
HOPPER_RECOVERY_STAGING_SCHEMA = "wheel_loader_hopper_recovery_staging_v1"
HOPPER_CONVERSION_REPORT_SCHEMA = "wheel_loader_hopper_lerobot_conversion_v2"
HOPPER_VALIDATION_REPORT_SCHEMA = "wheel_loader_hopper_lerobot_validation_v2"
HOPPER_CANARY_CONVERSION_REPORT_SCHEMA = (
    "wheel_loader_hopper_lerobot_canary_conversion_v1"
)
HOPPER_CANARY_VALIDATION_REPORT_SCHEMA = (
    "wheel_loader_hopper_lerobot_canary_validation_v1"
)
HOPPER_FORMAL_CONVERSION_REPORT_SCHEMA = (
    "wheel_loader_hopper_lerobot_formal_conversion_v1"
)
HOPPER_FORMAL_VALIDATION_REPORT_SCHEMA = (
    "wheel_loader_hopper_lerobot_formal_validation_v1"
)
HOPPER_DATASET_FPS = 15
HOPPER_CONTROL_HZ = 30
HOPPER_CONTROL_STEPS_PER_SAMPLE = HOPPER_CONTROL_HZ // HOPPER_DATASET_FPS
HOPPER_MAX_EPISODE_SAMPLES = 700
HOPPER_TASK_PROMPT = "Scoop and deliver at least two cubes into the blue hopper"
HOPPER_CAMERA_SCHEMA = "wheel_loader_hopper_policy_camera_v4_1"
HOPPER_CAMERA_HEIGHT = 240
HOPPER_CAMERA_WIDTH = 320
HOPPER_ACTOR_PROPRIO_DIM = 23
HOPPER_PRIVILEGED_STATE_DIM = 156

HOPPER_IMAGE_KEY = "observation.images.policy_camera"
HOPPER_STATE_KEY = "observation.state"
HOPPER_ACTION_KEY = "action"
HOPPER_PRIVILEGED_STATE_KEY = "sim.privileged_state"
HOPPER_CONTROL_SOURCE_KEY = "sim.control_source"
HOPPER_POLICY_ACTION_KEY = "sim.policy_action"
HOPPER_TEACHER_INTERVENTION_KEY = "sim.teacher_intervention"
HOPPER_SHIELD_ACTIVE_KEY = "sim.shield_active"
HOPPER_SHIELD_WHEEL_SCALE_KEY = "sim.shield_wheel_scale"

HOPPER_CONTROL_SOURCES = {
    0: "warmup_contract",
    1: "act_policy",
    2: "act_policy_shielded",
    3: "expert_recovery",
    4: "expert_recovery_shielded",
}

HOPPER_ACTION_NAMES = (
    "wheel_velocity_command",
    "articulation_steering_command",
    "boom_position_command",
    "bucket_position_command",
)
HOPPER_ACTION_TARGET_RANGES = {
    "wheel_velocity_command": [-1.05, 1.05],
    "articulation_steering_command": [-0.48, 0.48],
    "boom_position_command": [-0.17, 0.45],
    "bucket_position_command": [-0.45, 0.75],
}

HOPPER_DEPLOYABLE_STATE_NAMES = (
    "base_linear_velocity_world_x",
    "base_linear_velocity_world_y",
    "base_linear_velocity_world_z",
    "base_angular_velocity_world_x",
    "base_angular_velocity_world_y",
    "base_angular_velocity_world_z",
    "base_forward_world_x",
    "base_forward_world_y",
    "base_forward_world_z",
    "wheel_velocity_0",
    "wheel_velocity_1",
    "wheel_velocity_2",
    "wheel_velocity_3",
    "steering_position_normalized",
    "boom_position_normalized",
    "bucket_position_normalized",
    "steering_velocity_normalized",
    "boom_velocity_normalized",
    "bucket_velocity_normalized",
    "previous_wheel_action",
    "previous_steering_action",
    "previous_boom_action",
    "previous_bucket_action",
)
HOPPER_DEPLOYABLE_STATE_START = 3
HOPPER_DEPLOYABLE_STATE_STOP = (
    HOPPER_DEPLOYABLE_STATE_START + len(HOPPER_DEPLOYABLE_STATE_NAMES)
)


def extract_hopper_deployable_state(privileged_state: Any) -> Any:
    """Project the V4 156-D diagnostic state to deployable 23-D proprioception."""
    if privileged_state.shape[-1] != HOPPER_PRIVILEGED_STATE_DIM:
        raise ValueError(
            f"Expected {HOPPER_PRIVILEGED_STATE_DIM} privileged values, got "
            f"{privileged_state.shape[-1]}."
        )
    return privileged_state[
        ..., HOPPER_DEPLOYABLE_STATE_START:HOPPER_DEPLOYABLE_STATE_STOP
    ]


def _hopper_feature_contract() -> dict[str, dict[str, Any]]:
    return {
        HOPPER_IMAGE_KEY: {
            "dtype": "video",
            "shape": [HOPPER_CAMERA_HEIGHT, HOPPER_CAMERA_WIDTH, 3],
            "names": ["height", "width", "channels"],
            "model_input": True,
        },
        HOPPER_STATE_KEY: {
            "dtype": "float32",
            "shape": [HOPPER_ACTOR_PROPRIO_DIM],
            "names": list(HOPPER_DEPLOYABLE_STATE_NAMES),
            "model_input": True,
        },
        HOPPER_ACTION_KEY: {
            "dtype": "float32",
            "shape": [len(HOPPER_ACTION_NAMES)],
            "names": list(HOPPER_ACTION_NAMES),
            "model_input": False,
        },
        HOPPER_PRIVILEGED_STATE_KEY: {
            "dtype": "float32",
            "shape": [HOPPER_PRIVILEGED_STATE_DIM],
            "names": None,
            "model_input": False,
        },
        "sim.timestamp_s": {
            "dtype": "float32",
            "shape": [1],
            "names": ["simulation_time_s"],
            "model_input": False,
        },
        "sim.camera_frame": {
            "dtype": "int64",
            "shape": [1],
            "names": ["camera_frame"],
            "model_input": False,
        },
        "sim.action_repeat": {
            "dtype": "int64",
            "shape": [1],
            "names": ["control_steps"],
            "model_input": False,
        },
        "sim.expert_phase": {
            "dtype": "int64",
            "shape": [1],
            "names": ["expert_phase"],
            "model_input": False,
        },
        "sim.camera_intrinsics": {
            "dtype": "float32",
            "shape": [9],
            "names": [f"k_{row}{column}" for row in range(3) for column in range(3)],
            "model_input": False,
        },
        "sim.camera_pose": {
            "dtype": "float32",
            "shape": [7],
            "names": ["x", "y", "z", "qx", "qy", "qz", "qw"],
            "model_input": False,
        },
        "sim.contained_count": {
            "dtype": "int64",
            "shape": [1],
            "names": ["contained_cubes"],
            "model_input": False,
        },
        "sim.delivered_count": {
            "dtype": "int64",
            "shape": [1],
            "names": ["delivered_cubes"],
            "model_input": False,
        },
        "sim.hopper_clearance": {
            "dtype": "float32",
            "shape": [1],
            "names": ["minimum_chassis_clearance_m"],
            "model_input": False,
        },
        "next.reward": {
            "dtype": "float32",
            "shape": [1],
            "names": ["control_interval_reward"],
            "model_input": False,
        },
        "next.done": {
            "dtype": "bool",
            "shape": [1],
            "names": ["done"],
            "model_input": False,
        },
        "next.success": {
            "dtype": "bool",
            "shape": [1],
            "names": ["success"],
            "model_input": False,
        },
    }


def _hopper_recovery_feature_contract() -> dict[str, dict[str, Any]]:
    features = _hopper_feature_contract()
    features.update(
        {
            HOPPER_CONTROL_SOURCE_KEY: {
                "dtype": "int64",
                "shape": [1],
                "names": ["control_source_code"],
                "model_input": False,
            },
            HOPPER_POLICY_ACTION_KEY: {
                "dtype": "float32",
                "shape": [len(HOPPER_ACTION_NAMES)],
                "names": list(HOPPER_ACTION_NAMES),
                "model_input": False,
            },
            HOPPER_TEACHER_INTERVENTION_KEY: {
                "dtype": "bool",
                "shape": [1],
                "names": ["teacher_intervention"],
                "model_input": False,
            },
            HOPPER_SHIELD_ACTIVE_KEY: {
                "dtype": "bool",
                "shape": [1],
                "names": ["shield_active"],
                "model_input": False,
            },
            HOPPER_SHIELD_WHEEL_SCALE_KEY: {
                "dtype": "float32",
                "shape": [1],
                "names": ["wheel_command_scale"],
                "model_input": False,
            },
        }
    )
    return features


def build_hopper_dataset_contract(
    *,
    task_id: str,
    task_contract_sha256: str,
    camera_contract: dict[str, Any],
    robot_usd_sha256: str,
    payload_usd_sha256: str,
) -> dict[str, Any]:
    contract: dict[str, Any] = {
        "schema": HOPPER_DATASET_CONTRACT_SCHEMA,
        "lerobot_version": LEROBOT_PIN,
        "lerobot_format": "v3.0",
        "task_id": task_id,
        "task_contract_sha256": task_contract_sha256,
        "task_prompt": HOPPER_TASK_PROMPT,
        "fps": HOPPER_DATASET_FPS,
        "control_hz": HOPPER_CONTROL_HZ,
        "control_steps_per_sample": HOPPER_CONTROL_STEPS_PER_SAMPLE,
        "max_episode_samples": HOPPER_MAX_EPISODE_SAMPLES,
        "action_hold": "hold_until_next_camera_sample",
        "action_normalization": "linear_to_minus_one_plus_one",
        "action_target_ranges": HOPPER_ACTION_TARGET_RANGES,
        "features": _hopper_feature_contract(),
        "training_inputs": [HOPPER_IMAGE_KEY, HOPPER_STATE_KEY],
        "training_target": HOPPER_ACTION_KEY,
        "privileged_features": [HOPPER_PRIVILEGED_STATE_KEY],
        "camera_contract": camera_contract,
        "camera_contract_sha256": camera_contract["sha256"],
        "robot_usd_sha256": robot_usd_sha256,
        "payload_usd_sha256": payload_usd_sha256,
    }
    contract["sha256"] = canonical_json_sha256(contract)
    return contract


def build_hopper_recovery_dataset_contract(
    *,
    task_id: str,
    task_contract_sha256: str,
    camera_contract: dict[str, Any],
    robot_usd_sha256: str,
    payload_usd_sha256: str,
) -> dict[str, Any]:
    """Build a DAgger-style contract whose trainable rows are teacher takeovers."""
    contract = build_hopper_dataset_contract(
        task_id=task_id,
        task_contract_sha256=task_contract_sha256,
        camera_contract=camera_contract,
        robot_usd_sha256=robot_usd_sha256,
        payload_usd_sha256=payload_usd_sha256,
    )
    contract["schema"] = HOPPER_RECOVERY_DATASET_CONTRACT_SCHEMA
    contract["features"] = _hopper_recovery_feature_contract()
    contract["training_sample_filter"] = {
        "feature": HOPPER_TEACHER_INTERVENTION_KEY,
        "operator": "equals",
        "value": True,
    }
    contract["control_source_codes"] = {
        str(code): name for code, name in HOPPER_CONTROL_SOURCES.items()
    }
    contract["policy_action_feature"] = HOPPER_POLICY_ACTION_KEY
    contract["sha256"] = canonical_json_sha256(
        {key: value for key, value in contract.items() if key != "sha256"}
    )
    return contract


def validate_hopper_dataset_contract(contract: dict[str, Any]) -> str:
    schema = contract.get("schema")
    if schema not in {
        HOPPER_DATASET_CONTRACT_SCHEMA,
        HOPPER_RECOVERY_DATASET_CONTRACT_SCHEMA,
    }:
        raise ValueError(f"Unsupported hopper dataset contract: {contract.get('schema')}.")
    embedded = contract.get("sha256")
    payload = {key: value for key, value in contract.items() if key != "sha256"}
    if not isinstance(embedded, str) or canonical_json_sha256(payload) != embedded:
        raise ValueError("Hopper dataset contract SHA-256 does not match its contents.")
    if (
        contract.get("lerobot_version") != LEROBOT_PIN
        or contract.get("fps") != HOPPER_DATASET_FPS
        or contract.get("control_hz") != HOPPER_CONTROL_HZ
        or contract.get("control_steps_per_sample") != HOPPER_CONTROL_STEPS_PER_SAMPLE
    ):
        raise ValueError("Hopper LeRobot version or timing contract drifted.")
    if len(str(contract.get("task_contract_sha256", ""))) != 64:
        raise ValueError("Hopper dataset contract is missing its task binding.")
    for field in ("robot_usd_sha256", "payload_usd_sha256"):
        if len(str(contract.get(field, ""))) != 64:
            raise ValueError(f"Hopper dataset contract is missing {field}.")
    camera_contract = contract.get("camera_contract", {})
    camera_digest = camera_contract.get("sha256")
    camera_payload = {
        key: value for key, value in camera_contract.items() if key != "sha256"
    }
    if (
        camera_contract.get("schema") != HOPPER_CAMERA_SCHEMA
        or not isinstance(camera_digest, str)
        or canonical_json_sha256(camera_payload) != camera_digest
        or contract.get("camera_contract_sha256") != camera_digest
        or camera_contract.get("observation", {}).get("state_shape")
        != [HOPPER_ACTOR_PROPRIO_DIM]
        or camera_contract.get("observation", {}).get("rgb_shape_nhwc")
        != [HOPPER_CAMERA_HEIGHT, HOPPER_CAMERA_WIDTH, 3]
    ):
        raise ValueError("Hopper dataset is bound to a different camera contract.")
    if contract.get("action_target_ranges") != HOPPER_ACTION_TARGET_RANGES:
        raise ValueError("Hopper physical action ranges drifted.")
    if contract.get("training_inputs") != [HOPPER_IMAGE_KEY, HOPPER_STATE_KEY]:
        raise ValueError("Hopper training inputs must be RGB plus deployable proprioception.")
    if contract.get("privileged_features") != [HOPPER_PRIVILEGED_STATE_KEY]:
        raise ValueError("Hopper privileged-state exclusion is missing.")
    expected_features = (
        _hopper_recovery_feature_contract()
        if schema == HOPPER_RECOVERY_DATASET_CONTRACT_SCHEMA
        else _hopper_feature_contract()
    )
    if contract.get("features") != expected_features:
        raise ValueError("Hopper dataset feature definitions drifted.")
    if schema == HOPPER_RECOVERY_DATASET_CONTRACT_SCHEMA:
        if contract.get("training_sample_filter") != {
            "feature": HOPPER_TEACHER_INTERVENTION_KEY,
            "operator": "equals",
            "value": True,
        }:
            raise ValueError("Hopper recovery supervision filter drifted.")
        if contract.get("control_source_codes") != {
            str(code): name for code, name in HOPPER_CONTROL_SOURCES.items()
        } or contract.get("policy_action_feature") != HOPPER_POLICY_ACTION_KEY:
            raise ValueError("Hopper recovery controller-source contract drifted.")
    return embedded


def hopper_lerobot_features(contract: dict[str, Any]) -> dict[str, dict[str, Any]]:
    validate_hopper_dataset_contract(contract)
    return {
        key: {
            "dtype": value["dtype"],
            "shape": tuple(value["shape"]),
            "names": value["names"],
        }
        for key, value in contract["features"].items()
    }


__all__ = [
    "HOPPER_ACTION_NAMES",
    "HOPPER_ACTION_TARGET_RANGES",
    "HOPPER_CANARY_CONVERSION_REPORT_SCHEMA",
    "HOPPER_CANARY_VALIDATION_REPORT_SCHEMA",
    "HOPPER_CONVERSION_REPORT_SCHEMA",
    "HOPPER_FORMAL_CONVERSION_REPORT_SCHEMA",
    "HOPPER_FORMAL_VALIDATION_REPORT_SCHEMA",
    "HOPPER_CONTROL_HZ",
    "HOPPER_CONTROL_STEPS_PER_SAMPLE",
    "HOPPER_DATASET_CONTRACT_SCHEMA",
    "HOPPER_DATASET_FPS",
    "HOPPER_DEPLOYABLE_STATE_NAMES",
    "HOPPER_IMAGE_KEY",
    "HOPPER_MAX_EPISODE_SAMPLES",
    "HOPPER_PRIVILEGED_STATE_KEY",
    "HOPPER_STAGING_SCHEMA",
    "HOPPER_RECOVERY_DATASET_CONTRACT_SCHEMA",
    "HOPPER_RECOVERY_STAGING_SCHEMA",
    "HOPPER_CONTROL_SOURCE_KEY",
    "HOPPER_CONTROL_SOURCES",
    "HOPPER_POLICY_ACTION_KEY",
    "HOPPER_TEACHER_INTERVENTION_KEY",
    "HOPPER_SHIELD_ACTIVE_KEY",
    "HOPPER_SHIELD_WHEEL_SCALE_KEY",
    "HOPPER_STATE_KEY",
    "HOPPER_TASK_PROMPT",
    "HOPPER_VALIDATION_REPORT_SCHEMA",
    "build_hopper_dataset_contract",
    "build_hopper_recovery_dataset_contract",
    "extract_hopper_deployable_state",
    "hopper_lerobot_features",
    "validate_hopper_dataset_contract",
]
