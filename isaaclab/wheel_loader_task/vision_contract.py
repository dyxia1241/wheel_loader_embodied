"""Stable, resource-bounded policy-camera contract for the mobile task."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any


POLICY_CAMERA_SCHEMA = "wheel_loader_policy_camera_v1"
POLICY_CAMERA_NAME = "policy_camera"
POLICY_CAMERA_FRAME_ID = "wheel_loader/base_link/policy_camera"
POLICY_CAMERA_PARENT_BODY = "base_link"
POLICY_CAMERA_WIDTH = 320
POLICY_CAMERA_HEIGHT = 240
POLICY_CAMERA_CHANNELS = 3
POLICY_CAMERA_HZ = 15.0
# Isaac Lab updates RTX sensors when the elapsed time crosses ``update_period``.
# A one-microsecond scheduling margin avoids occasionally waiting for a third
# 30 Hz control render because of a strict floating-point boundary check.
POLICY_CAMERA_UPDATE_PERIOD_S = (1.0 / POLICY_CAMERA_HZ) - 1.0e-6
POLICY_CAMERA_FOCAL_LENGTH_MM = 18.0
POLICY_CAMERA_HORIZONTAL_APERTURE_MM = 22.5
POLICY_CAMERA_CLIPPING_RANGE_M = (0.10, 100.0)
POLICY_CAMERA_MOUNT_POSITION_M = (0.30, 0.0, 3.05)
# CameraCfg uses XYZW. Positive rotation around +Y pitches world-forward +X down.
POLICY_CAMERA_MOUNT_QUAT_XYZW = (0.0, 0.1950903220, 0.0, 0.9807852804)


def _canonical_sha256(value: dict[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_policy_camera_contract(control_hz: float = 30.0) -> dict[str, Any]:
    """Return the camera interface shared by collection and deployment."""
    contract: dict[str, Any] = {
        "schema": POLICY_CAMERA_SCHEMA,
        "name": POLICY_CAMERA_NAME,
        "frame_id": POLICY_CAMERA_FRAME_ID,
        "parent_body": POLICY_CAMERA_PARENT_BODY,
        "observation": {
            "state_key": "policy/state",
            "rgb_key": "policy/rgb",
            "rgb_shape_nhwc": [
                POLICY_CAMERA_HEIGHT,
                POLICY_CAMERA_WIDTH,
                POLICY_CAMERA_CHANNELS,
            ],
            "rgb_dtype": "uint8",
            "rgb_encoding": "rgb8",
        },
        "mount": {
            "position_m": list(POLICY_CAMERA_MOUNT_POSITION_M),
            "quaternion_xyzw": list(POLICY_CAMERA_MOUNT_QUAT_XYZW),
            "convention": "world",
        },
        "intrinsics": {
            "model": "pinhole",
            "focal_length_mm": POLICY_CAMERA_FOCAL_LENGTH_MM,
            "horizontal_aperture_mm": POLICY_CAMERA_HORIZONTAL_APERTURE_MM,
            "clipping_range_m": list(POLICY_CAMERA_CLIPPING_RANGE_M),
            "runtime_matrix_field": "sensor_metadata/policy_camera/intrinsic_matrix",
        },
        "timing": {
            "control_hz": float(control_hz),
            "camera_hz": POLICY_CAMERA_HZ,
            "sensor_update_period_s": POLICY_CAMERA_UPDATE_PERIOD_S,
            "sample_mode": "latest_frame_hold",
            "frame_field": "sensor_metadata/policy_camera/frame",
            "timestamp_field": "sensor_metadata/policy_camera/timestamp_s",
            "timestamp_clock": "monotonic_simulation_time",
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


def validate_policy_camera_contract(contract: dict[str, Any]) -> str:
    """Validate compatibility and return the embedded contract digest."""
    if contract.get("schema") != POLICY_CAMERA_SCHEMA:
        raise ValueError(f"Unsupported camera schema: {contract.get('schema')}.")
    embedded = contract.get("sha256")
    if not isinstance(embedded, str) or len(embedded) != 64:
        raise ValueError("Camera contract is missing a valid SHA-256 digest.")
    payload = {key: value for key, value in contract.items() if key != "sha256"}
    if _canonical_sha256(payload) != embedded:
        raise ValueError("Camera contract SHA-256 does not match its contents.")

    observation = contract.get("observation", {})
    shape = observation.get("rgb_shape_nhwc")
    if shape != [POLICY_CAMERA_HEIGHT, POLICY_CAMERA_WIDTH, POLICY_CAMERA_CHANNELS]:
        raise ValueError("Camera RGB shape does not match the bounded policy profile.")
    timing = contract.get("timing", {})
    control_hz = float(timing.get("control_hz", 0.0))
    camera_hz = float(timing.get("camera_hz", 0.0))
    if not math.isclose(camera_hz, POLICY_CAMERA_HZ) or control_hz < camera_hz:
        raise ValueError("Camera timing is incompatible with the control loop.")
    resources = contract.get("resource_profile", {})
    if resources != {
        "headless_default": True,
        "num_envs": 1,
        "camera_count": 1,
        "depth_enabled": False,
        "segmentation_enabled": False,
    }:
        raise ValueError("Camera resource profile is not the approved smoke profile.")
    return embedded


__all__ = [
    "POLICY_CAMERA_CHANNELS",
    "POLICY_CAMERA_CLIPPING_RANGE_M",
    "POLICY_CAMERA_FOCAL_LENGTH_MM",
    "POLICY_CAMERA_FRAME_ID",
    "POLICY_CAMERA_HEIGHT",
    "POLICY_CAMERA_HORIZONTAL_APERTURE_MM",
    "POLICY_CAMERA_HZ",
    "POLICY_CAMERA_MOUNT_POSITION_M",
    "POLICY_CAMERA_MOUNT_QUAT_XYZW",
    "POLICY_CAMERA_NAME",
    "POLICY_CAMERA_PARENT_BODY",
    "POLICY_CAMERA_SCHEMA",
    "POLICY_CAMERA_UPDATE_PERIOD_S",
    "POLICY_CAMERA_WIDTH",
    "build_policy_camera_contract",
    "validate_policy_camera_contract",
]
