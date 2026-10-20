"""Versioned data contract shared by Isaac collection and LeRobot conversion."""

from __future__ import annotations

import hashlib
import json
from typing import Any


DATASET_CONTRACT_SCHEMA = "wheel_loader_lerobot_contract_v1"
STAGING_SCHEMA = "wheel_loader_lerobot_staging_v1"
CONVERSION_REPORT_SCHEMA = "wheel_loader_lerobot_conversion_v1"
VALIDATION_REPORT_SCHEMA = "wheel_loader_lerobot_validation_v1"
LEROBOT_PIN = "0.4.3"
DATASET_FPS = 15
CONTROL_HZ = 30
CONTROL_STEPS_PER_SAMPLE = CONTROL_HZ // DATASET_FPS
TASK_PROMPT = "Scoop at least one cube from the pile and lift it"

IMAGE_KEY = "observation.images.policy_camera"
STATE_KEY = "observation.state"
ACTION_KEY = "action"
PRIVILEGED_STATE_KEY = "sim.privileged_state"

ACTION_NAMES = (
    "wheel_velocity_command",
    "boom_position_command",
    "bucket_position_command",
)

# These are exactly full state indices [3:25]. They are restricted to signals
# available from odometry/IMU, encoders, and the previous command. Cube and
# bucket world truth, absolute position, and episode progress are excluded.
DEPLOYABLE_STATE_NAMES = (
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
    "previous_boom_action",
    "previous_bucket_action",
)
DEPLOYABLE_STATE_START = 3
DEPLOYABLE_STATE_STOP = DEPLOYABLE_STATE_START + len(DEPLOYABLE_STATE_NAMES)
PRIVILEGED_STATE_DIM = 155


def canonical_json_sha256(value: dict[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def extract_deployable_state(privileged_state: Any) -> Any:
    """Project a 155-D state array/tensor to the deployable 22-D actor state."""
    if privileged_state.shape[-1] != PRIVILEGED_STATE_DIM:
        raise ValueError(
            f"Expected {PRIVILEGED_STATE_DIM} privileged values, got "
            f"{privileged_state.shape[-1]}."
        )
    return privileged_state[..., DEPLOYABLE_STATE_START:DEPLOYABLE_STATE_STOP]


def _feature_contract() -> dict[str, dict[str, Any]]:
    return {
        IMAGE_KEY: {
            "dtype": "video",
            "shape": [240, 320, 3],
            "names": ["height", "width", "channels"],
            "model_input": True,
        },
        STATE_KEY: {
            "dtype": "float32",
            "shape": [len(DEPLOYABLE_STATE_NAMES)],
            "names": list(DEPLOYABLE_STATE_NAMES),
            "model_input": True,
        },
        ACTION_KEY: {
            "dtype": "float32",
            "shape": [len(ACTION_NAMES)],
            "names": list(ACTION_NAMES),
            "model_input": False,
        },
        PRIVILEGED_STATE_KEY: {
            "dtype": "float32",
            "shape": [PRIVILEGED_STATE_DIM],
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
        "sim.lifted_contained_count": {
            "dtype": "int64",
            "shape": [1],
            "names": ["lifted_contained_cubes"],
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


def build_dataset_contract(
    *,
    task_id: str,
    task_contract_sha256: str,
    camera_contract: dict[str, Any],
    robot_usd_sha256: str,
    payload_usd_sha256: str,
) -> dict[str, Any]:
    """Build the immutable boundary between collection, training, and deployment."""
    contract: dict[str, Any] = {
        "schema": DATASET_CONTRACT_SCHEMA,
        "lerobot_version": LEROBOT_PIN,
        "lerobot_format": "v3.0",
        "task_id": task_id,
        "task_contract_sha256": task_contract_sha256,
        "task_prompt": TASK_PROMPT,
        "fps": DATASET_FPS,
        "control_hz": CONTROL_HZ,
        "control_steps_per_sample": CONTROL_STEPS_PER_SAMPLE,
        "action_hold": "hold_until_next_camera_sample",
        "features": _feature_contract(),
        "training_inputs": [IMAGE_KEY, STATE_KEY],
        "training_target": ACTION_KEY,
        "privileged_features": [PRIVILEGED_STATE_KEY],
        "camera_contract": camera_contract,
        "camera_contract_sha256": camera_contract["sha256"],
        "robot_usd_sha256": robot_usd_sha256,
        "payload_usd_sha256": payload_usd_sha256,
    }
    contract["sha256"] = canonical_json_sha256(contract)
    return contract


def validate_dataset_contract(contract: dict[str, Any]) -> str:
    """Reject semantic drift and return the embedded digest."""
    if contract.get("schema") != DATASET_CONTRACT_SCHEMA:
        raise ValueError(f"Unsupported dataset contract: {contract.get('schema')}.")
    embedded = contract.get("sha256")
    if not isinstance(embedded, str) or len(embedded) != 64:
        raise ValueError("Dataset contract is missing a valid SHA-256 digest.")
    payload = {key: value for key, value in contract.items() if key != "sha256"}
    if canonical_json_sha256(payload) != embedded:
        raise ValueError("Dataset contract SHA-256 does not match its contents.")
    if contract.get("lerobot_version") != LEROBOT_PIN or contract.get("fps") != DATASET_FPS:
        raise ValueError("LeRobot version or sampling rate drifted from the approved contract.")
    if len(str(contract.get("task_contract_sha256", ""))) != 64:
        raise ValueError("Dataset contract is missing its task-contract binding.")
    for field in ("robot_usd_sha256", "payload_usd_sha256"):
        if len(str(contract.get(field, ""))) != 64:
            raise ValueError(f"Dataset contract is missing {field}.")
    camera_contract = contract.get("camera_contract", {})
    camera_digest = camera_contract.get("sha256")
    camera_payload = {
        key: value for key, value in camera_contract.items() if key != "sha256"
    }
    if (
        not isinstance(camera_digest, str)
        or canonical_json_sha256(camera_payload) != camera_digest
        or contract.get("camera_contract_sha256") != camera_digest
    ):
        raise ValueError("Nested camera contract SHA-256 does not match its contents.")
    if contract.get("training_inputs") != [IMAGE_KEY, STATE_KEY]:
        raise ValueError("Training inputs must contain only RGB and deployable proprioception.")
    if contract.get("privileged_features") != [PRIVILEGED_STATE_KEY]:
        raise ValueError("Privileged-state exclusion is missing from the contract.")
    features = contract.get("features", {})
    if features != _feature_contract():
        raise ValueError("Dataset feature definitions drifted from the approved contract.")
    return embedded


def lerobot_features(contract: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Translate the source-controlled contract to LeRobot's public feature schema."""
    validate_dataset_contract(contract)
    result: dict[str, dict[str, Any]] = {}
    for key, value in contract["features"].items():
        result[key] = {
            "dtype": value["dtype"],
            "shape": tuple(value["shape"]),
            "names": value["names"],
        }
    return result


__all__ = [
    "ACTION_KEY",
    "ACTION_NAMES",
    "CONTROL_HZ",
    "CONTROL_STEPS_PER_SAMPLE",
    "CONVERSION_REPORT_SCHEMA",
    "DATASET_CONTRACT_SCHEMA",
    "DATASET_FPS",
    "DEPLOYABLE_STATE_NAMES",
    "IMAGE_KEY",
    "LEROBOT_PIN",
    "PRIVILEGED_STATE_DIM",
    "PRIVILEGED_STATE_KEY",
    "STAGING_SCHEMA",
    "STATE_KEY",
    "TASK_PROMPT",
    "VALIDATION_REPORT_SCHEMA",
    "build_dataset_contract",
    "canonical_json_sha256",
    "extract_deployable_state",
    "lerobot_features",
    "validate_dataset_contract",
]
