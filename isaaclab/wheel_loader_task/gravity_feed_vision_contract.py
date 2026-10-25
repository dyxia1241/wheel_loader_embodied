"""Versioned camera contract for the gravity-fed V2 task."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any


GRAVITY_FEED_CAMERA_SCHEMA = "wheel_loader_gravity_feed_policy_camera_v2"
GRAVITY_FEED_CAMERA_NAME = "policy_camera"
GRAVITY_FEED_CAMERA_FRAME_ID = "wheel_loader/base_link/gravity_feed_policy_camera"
GRAVITY_FEED_CAMERA_WIDTH = 320
GRAVITY_FEED_CAMERA_HEIGHT = 240
GRAVITY_FEED_CAMERA_CHANNELS = 3
GRAVITY_FEED_ACTOR_PROPRIO_DIM = 19
GRAVITY_FEED_CAMERA_HZ = 15.0
GRAVITY_FEED_CAMERA_UPDATE_PERIOD_S = (1.0 / GRAVITY_FEED_CAMERA_HZ) - 1.0e-6
GRAVITY_FEED_CAMERA_FOCAL_LENGTH_MM = 16.5
GRAVITY_FEED_CAMERA_HORIZONTAL_APERTURE_MM = 22.5
GRAVITY_FEED_CAMERA_CLIPPING_RANGE_M = (0.10, 100.0)
GRAVITY_FEED_CAMERA_MOUNT_POSITION_M = (1.00, 0.0, 3.35)
# XYZW, pitched down by 24 degrees while looking along the loader's +X axis.
GRAVITY_FEED_CAMERA_MOUNT_QUAT_XYZW = (
    0.0,
    0.2079116908,
    0.0,
    0.9781476007,
)


def _canonical_sha256(value: dict[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_gravity_feed_camera_contract(control_hz: float = 30.0) -> dict[str, Any]:
    contract: dict[str, Any] = {
        "schema": GRAVITY_FEED_CAMERA_SCHEMA,
        "name": GRAVITY_FEED_CAMERA_NAME,
        "frame_id": GRAVITY_FEED_CAMERA_FRAME_ID,
        "parent_body": "base_link",
        "observation": {
            "state_key": "policy/state",
            "state_shape": [GRAVITY_FEED_ACTOR_PROPRIO_DIM],
            "state_semantics": "proprioception_without_previous_action",
            "rgb_key": "policy/rgb",
            "rgb_shape_nhwc": [
                GRAVITY_FEED_CAMERA_HEIGHT,
                GRAVITY_FEED_CAMERA_WIDTH,
                GRAVITY_FEED_CAMERA_CHANNELS,
            ],
            "rgb_dtype": "uint8",
            "rgb_encoding": "rgb8",
        },
        "mount": {
            "position_m": list(GRAVITY_FEED_CAMERA_MOUNT_POSITION_M),
            "quaternion_xyzw": list(GRAVITY_FEED_CAMERA_MOUNT_QUAT_XYZW),
            "convention": "world",
        },
        "intrinsics": {
            "model": "pinhole",
            "focal_length_mm": GRAVITY_FEED_CAMERA_FOCAL_LENGTH_MM,
            "horizontal_aperture_mm": GRAVITY_FEED_CAMERA_HORIZONTAL_APERTURE_MM,
            "clipping_range_m": list(GRAVITY_FEED_CAMERA_CLIPPING_RANGE_M),
        },
        "timing": {
            "control_hz": float(control_hz),
            "camera_hz": GRAVITY_FEED_CAMERA_HZ,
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


def validate_gravity_feed_camera_contract(contract: dict[str, Any]) -> str:
    if contract.get("schema") != GRAVITY_FEED_CAMERA_SCHEMA:
        raise ValueError(f"Unsupported V2 camera schema: {contract.get('schema')}.")
    embedded = contract.get("sha256")
    payload = {key: value for key, value in contract.items() if key != "sha256"}
    if not isinstance(embedded, str) or _canonical_sha256(payload) != embedded:
        raise ValueError("V2 camera contract SHA-256 does not match its contents.")
    shape = contract.get("observation", {}).get("rgb_shape_nhwc")
    if shape != [
        GRAVITY_FEED_CAMERA_HEIGHT,
        GRAVITY_FEED_CAMERA_WIDTH,
        GRAVITY_FEED_CAMERA_CHANNELS,
    ]:
        raise ValueError("V2 camera RGB shape is not resource bounded.")
    if contract.get("observation", {}).get("state_shape") != [
        GRAVITY_FEED_ACTOR_PROPRIO_DIM
    ]:
        raise ValueError("V2 actor proprioception shape is not versioned correctly.")
    timing = contract.get("timing", {})
    if not math.isclose(float(timing.get("camera_hz", 0.0)), GRAVITY_FEED_CAMERA_HZ):
        raise ValueError("V2 camera rate is incompatible with the contract.")
    if float(timing.get("control_hz", 0.0)) < GRAVITY_FEED_CAMERA_HZ:
        raise ValueError("Control rate must be at least the V2 camera rate.")
    return embedded


__all__ = [
    "GRAVITY_FEED_CAMERA_CHANNELS",
    "GRAVITY_FEED_ACTOR_PROPRIO_DIM",
    "GRAVITY_FEED_CAMERA_CLIPPING_RANGE_M",
    "GRAVITY_FEED_CAMERA_FOCAL_LENGTH_MM",
    "GRAVITY_FEED_CAMERA_HEIGHT",
    "GRAVITY_FEED_CAMERA_HORIZONTAL_APERTURE_MM",
    "GRAVITY_FEED_CAMERA_HZ",
    "GRAVITY_FEED_CAMERA_MOUNT_POSITION_M",
    "GRAVITY_FEED_CAMERA_MOUNT_QUAT_XYZW",
    "GRAVITY_FEED_CAMERA_SCHEMA",
    "GRAVITY_FEED_CAMERA_UPDATE_PERIOD_S",
    "GRAVITY_FEED_CAMERA_WIDTH",
    "build_gravity_feed_camera_contract",
    "validate_gravity_feed_camera_contract",
]
