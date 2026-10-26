"""Versioned, resource-bounded camera contract for the V4.1 hopper task."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any


HOPPER_CAMERA_SCHEMA = "wheel_loader_hopper_policy_camera_v4_1"
HOPPER_CAMERA_NAME = "policy_camera"
HOPPER_CAMERA_FRAME_ID = "wheel_loader/base_link/hopper_policy_camera"
HOPPER_CAMERA_WIDTH = 320
HOPPER_CAMERA_HEIGHT = 240
HOPPER_CAMERA_CHANNELS = 3
HOPPER_ACTOR_PROPRIO_DIM = 23
HOPPER_PRIVILEGED_STATE_DIM = 156
HOPPER_CAMERA_HZ = 15.0
HOPPER_CAMERA_UPDATE_PERIOD_S = (1.0 / HOPPER_CAMERA_HZ) - 1.0e-6
HOPPER_CAMERA_FOCAL_LENGTH_MM = 15.0
HOPPER_CAMERA_HORIZONTAL_APERTURE_MM = 22.5
HOPPER_CAMERA_CLIPPING_RANGE_M = (0.10, 100.0)
HOPPER_CAMERA_MOUNT_POSITION_M = (1.00, 0.0, 3.35)
# XYZW, pitched down by 24 degrees while looking along the loader's +X axis.
HOPPER_CAMERA_MOUNT_QUAT_XYZW = (
    0.0,
    0.2079116908,
    0.0,
    0.9781476007,
)


def _canonical_sha256(value: dict[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_hopper_camera_contract(control_hz: float = 30.0) -> dict[str, Any]:
    contract: dict[str, Any] = {
        "schema": HOPPER_CAMERA_SCHEMA,
        "name": HOPPER_CAMERA_NAME,
        "frame_id": HOPPER_CAMERA_FRAME_ID,
        "parent_body": "base_link",
        "observation": {
            "state_key": "policy/state",
            "state_shape": [HOPPER_ACTOR_PROPRIO_DIM],
            "state_semantics": "robot_proprioception_plus_previous_action",
            "rgb_key": "policy/rgb",
            "rgb_shape_nhwc": [
                HOPPER_CAMERA_HEIGHT,
                HOPPER_CAMERA_WIDTH,
                HOPPER_CAMERA_CHANNELS,
            ],
            "rgb_dtype": "uint8",
            "rgb_encoding": "rgb8",
        },
        "mount": {
            "position_m": list(HOPPER_CAMERA_MOUNT_POSITION_M),
            "quaternion_xyzw": list(HOPPER_CAMERA_MOUNT_QUAT_XYZW),
            "convention": "world",
        },
        "intrinsics": {
            "model": "pinhole",
            "focal_length_mm": HOPPER_CAMERA_FOCAL_LENGTH_MM,
            "horizontal_aperture_mm": HOPPER_CAMERA_HORIZONTAL_APERTURE_MM,
            "clipping_range_m": list(HOPPER_CAMERA_CLIPPING_RANGE_M),
        },
        "timing": {
            "control_hz": float(control_hz),
            "camera_hz": HOPPER_CAMERA_HZ,
            "sample_mode": "latest_frame_hold",
        },
        "resource_profile": {
            "headless_default": True,
            "num_envs": 1,
            "camera_count": 1,
            "depth_enabled": False,
            "segmentation_enabled": False,
        },
    }
    contract["sha256"] = _canonical_sha256(contract)
    return contract


def validate_hopper_camera_contract(contract: dict[str, Any]) -> str:
    if contract.get("schema") != HOPPER_CAMERA_SCHEMA:
        raise ValueError(f"Unsupported hopper camera schema: {contract.get('schema')}.")
    embedded = contract.get("sha256")
    payload = {key: value for key, value in contract.items() if key != "sha256"}
    if not isinstance(embedded, str) or _canonical_sha256(payload) != embedded:
        raise ValueError("Hopper camera contract SHA-256 does not match its contents.")
    observation = contract.get("observation", {})
    if observation.get("rgb_shape_nhwc") != [
        HOPPER_CAMERA_HEIGHT,
        HOPPER_CAMERA_WIDTH,
        HOPPER_CAMERA_CHANNELS,
    ]:
        raise ValueError("Hopper camera RGB shape is not resource bounded.")
    if observation.get("state_shape") != [HOPPER_ACTOR_PROPRIO_DIM]:
        raise ValueError("Hopper actor proprioception width drifted.")
    timing = contract.get("timing", {})
    if not math.isclose(float(timing.get("camera_hz", 0.0)), HOPPER_CAMERA_HZ):
        raise ValueError("Hopper camera rate is incompatible with the contract.")
    if not math.isclose(float(timing.get("control_hz", 0.0)), 30.0):
        raise ValueError("Hopper control rate must remain 30 Hz.")
    return embedded


__all__ = [
    "HOPPER_ACTOR_PROPRIO_DIM",
    "HOPPER_CAMERA_CHANNELS",
    "HOPPER_CAMERA_CLIPPING_RANGE_M",
    "HOPPER_CAMERA_FOCAL_LENGTH_MM",
    "HOPPER_CAMERA_HEIGHT",
    "HOPPER_CAMERA_HORIZONTAL_APERTURE_MM",
    "HOPPER_CAMERA_HZ",
    "HOPPER_CAMERA_MOUNT_POSITION_M",
    "HOPPER_CAMERA_MOUNT_QUAT_XYZW",
    "HOPPER_CAMERA_SCHEMA",
    "HOPPER_CAMERA_UPDATE_PERIOD_S",
    "HOPPER_CAMERA_WIDTH",
    "HOPPER_PRIVILEGED_STATE_DIM",
    "build_hopper_camera_contract",
    "validate_hopper_camera_contract",
]
