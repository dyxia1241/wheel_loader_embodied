"""Deployable vision + proprioception contract for V7 Wide-Yard Pure-Vision ACT.

Pure Python / NumPy (zero Isaac Sim imports) so both `env_isaaclab` (data collection &
closed-loop evaluation) and `env_act` (LeRobot ACT training & CPU inference server)
enforce the exact same observation dimensions, camera intrinsics, and anti-leakage rules.

Strictly ZERO privileged information:
- NO 2D heightmap / pile density grid
- NO rock positions or simulator `contained_mass_kg`
- NO global bay coordinates
- NO previous action (`prev_action`) causal-confusion shortcuts
Only standard onboard wheel-loader sensors: 1 cab-roof wide-angle RGB camera (240x320x3)
+ 18-D onboard proprioception & entry-local wheel/IMU odometry.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np


V7_VISION_CONTRACT_SCHEMA = "wheel_loader_wide_yard_v7_vision_v1"
V7_VISION_CAMERA_NAME = "policy_camera"
V7_VISION_CAMERA_PARENT_BODY = "base_link"

# Wide-angle industrial cab-roof monocular camera:
# focal_length=11.5 mm, horizontal_aperture=22.5 mm => hFOV = 88.7 deg, vFOV = 72.6 deg (4:3).
# At spawn (x=-3.1 m, bay entrance x=3.2 m, dx=5.3 m), visible width is 10.4 m > 8.4 m bay width,
# capturing BOTH concrete side walls, BOTH twin peaks, and the swinging front bucket simultaneously.
V7_CAMERA_WIDTH = 320
V7_CAMERA_HEIGHT = 240
V7_CAMERA_CHANNELS = 3
V7_CAMERA_FOCAL_LENGTH_MM = 11.5
V7_CAMERA_HORIZONTAL_APERTURE_MM = 22.5
V7_CAMERA_CLIPPING_RANGE_M = (0.10, 100.0)
V7_CAMERA_MOUNT_POSITION_M = (1.00, 0.0, 3.45)
# XYZW quaternion: positive +Y rotation pitches world-forward +X downward by 20 degrees.
V7_CAMERA_PITCH_DOWN_DEG = 20.0
_HALF_PITCH_RAD = math.radians(0.5 * V7_CAMERA_PITCH_DOWN_DEG)
V7_CAMERA_MOUNT_QUAT_XYZW = (
    0.0,
    round(math.sin(_HALF_PITCH_RAD), 10),
    0.0,
    round(math.cos(_HALF_PITCH_RAD), 10),
)
V7_CONTROL_HZ = 10.0
V7_CAMERA_UPDATE_PERIOD_S = (1.0 / V7_CONTROL_HZ) - 1.0e-6

# Strictly deployable 18-D onboard proprioception + entry-local odometry layout.
V7_VISION_STATE_DIM = 18
V7_VISION_ACTION_DIM = 4
V7_VISION_STATE_NAMES: tuple[str, ...] = (
    "lin_vel_bx_div3",
    "lin_vel_by_div2",
    "ang_vel_bz_div1p5",
    "steer_pos_div0p61",
    "boom_pos_div0p96",
    "bucket_pos_div1p05",
    "steer_vel_div1p5",
    "boom_vel_div1p0",
    "bucket_vel_div1p5",
    "wheel_vel_mean_div6",
    "wheel_vel_diff_div3",
    "odom_dx_local_div8",
    "odom_dy_local_div4",
    "odom_sin_dyaw",
    "odom_cos_dyaw",
    "odom_max_dx_local_div8",
    "odom_max_abs_dy_local_div4",
    "elapsed_s_div15",
)

# Pre-locked V7 held-out evaluation seed range (includes W2 eval pile-bank seed 10000):
# strictly forbidden in any training/val/test demonstration split!
V7_HELD_OUT_SEED_MIN = 9000
V7_HELD_OUT_SEED_MAX = 19999

V7_PILE_MODES: tuple[str, ...] = (
    "center_mound",
    "left_eccentric",
    "right_eccentric",
    "tall_steep",
    "flat_spread",
    "twin_peak_residual",
)


def canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_v7_vision_contract() -> dict[str, Any]:
    """Return the versioned, hash-locked V7 onboard vision & state contract."""
    contract: dict[str, Any] = {
        "schema": V7_VISION_CONTRACT_SCHEMA,
        "camera_name": V7_VISION_CAMERA_NAME,
        "parent_body": V7_VISION_CAMERA_PARENT_BODY,
        "rgb_shape_nhwc": [V7_CAMERA_HEIGHT, V7_CAMERA_WIDTH, V7_CAMERA_CHANNELS],
        "rgb_dtype": "uint8",
        "mount_position_m": list(V7_CAMERA_MOUNT_POSITION_M),
        "mount_quat_xyzw": list(V7_CAMERA_MOUNT_QUAT_XYZW),
        "focal_length_mm": V7_CAMERA_FOCAL_LENGTH_MM,
        "horizontal_aperture_mm": V7_CAMERA_HORIZONTAL_APERTURE_MM,
        "clipping_range_m": list(V7_CAMERA_CLIPPING_RANGE_M),
        "control_hz": V7_CONTROL_HZ,
        "state_dim": V7_VISION_STATE_DIM,
        "action_dim": V7_VISION_ACTION_DIM,
        "state_names": list(V7_VISION_STATE_NAMES),
        "privileged_features": False,
        "held_out_seed_range": [V7_HELD_OUT_SEED_MIN, V7_HELD_OUT_SEED_MAX],
        "pile_modes": list(V7_PILE_MODES),
    }
    contract["sha256"] = canonical_sha256(contract)
    return contract


class V7EntryLocalOdomTracker:
    """Strictly deployable local odometry relative to episode start pose.

    Computes forward/lateral displacement and heading change in the vehicle's own
    start-of-cycle frame using only wheel/IMU pose deltas — zero global bay coordinates.
    """

    def __init__(self) -> None:
        self._origin_xy: tuple[float, float] | None = None
        self._heading_xy: tuple[float, float] = (1.0, 0.0)
        self.max_dx_m: float = 0.0
        self.max_abs_dy_m: float = 0.0

    def reset(self, root_xy: tuple[float, float], root_yaw_rad: float) -> None:
        self._origin_xy = (float(root_xy[0]), float(root_xy[1]))
        self._heading_xy = (math.cos(float(root_yaw_rad)), math.sin(float(root_yaw_rad)))
        self.max_dx_m = 0.0
        self.max_abs_dy_m = 0.0

    def build_state_18(
        self,
        *,
        root_xy: tuple[float, float],
        root_yaw_rad: float,
        lin_vel_b_xy: tuple[float, float],
        ang_vel_bz: float,
        steer_pos: float,
        boom_pos: float,
        bucket_pos: float,
        steer_vel: float,
        boom_vel: float,
        bucket_vel: float,
        wheel_vel_mean: float,
        wheel_vel_diff: float,
        elapsed_s: float,
    ) -> np.ndarray:
        if self._origin_xy is None:
            self.reset(root_xy, root_yaw_rad)
        x0, y0 = self._origin_xy
        hx, hy = self._heading_xy
        rx = float(root_xy[0]) - x0
        ry = float(root_xy[1]) - y0
        dx_local = rx * hx + ry * hy
        dy_local = -rx * hy + ry * hx

        cx = math.cos(float(root_yaw_rad))
        cy = math.sin(float(root_yaw_rad))
        sin_dyaw = float(np.clip(hx * cy - hy * cx, -1.0, 1.0))
        cos_dyaw = float(np.clip(hx * cx + hy * cy, -1.0, 1.0))

        if dx_local > self.max_dx_m:
            self.max_dx_m = float(dx_local)
        if abs(dy_local) > self.max_abs_dy_m:
            self.max_abs_dy_m = float(abs(dy_local))

        state = np.array(
            [
                np.clip(float(lin_vel_b_xy[0]) / 3.0, -2.5, 2.5),
                np.clip(float(lin_vel_b_xy[1]) / 2.0, -2.5, 2.5),
                np.clip(float(ang_vel_bz) / 1.5, -2.5, 2.5),
                np.clip(float(steer_pos) / 0.61, -1.5, 1.5),
                np.clip(float(boom_pos) / 0.96, -1.5, 1.5),
                np.clip(float(bucket_pos) / 1.05, -1.5, 1.5),
                np.clip(float(steer_vel) / 1.5, -2.0, 2.0),
                np.clip(float(boom_vel) / 1.0, -2.0, 2.0),
                np.clip(float(bucket_vel) / 1.5, -2.0, 2.0),
                np.clip(float(wheel_vel_mean) / 6.0, -2.0, 2.0),
                np.clip(float(wheel_vel_diff) / 3.0, -2.0, 2.0),
                np.clip(float(dx_local) / 8.0, -2.0, 2.0),
                np.clip(float(dy_local) / 4.0, -2.0, 2.0),
                sin_dyaw,
                cos_dyaw,
                np.clip(float(self.max_dx_m) / 8.0, 0.0, 2.0),
                np.clip(float(self.max_abs_dy_m) / 4.0, 0.0, 2.0),
                np.clip(float(elapsed_s) / 15.0, 0.0, 2.0),
            ],
            dtype=np.float32,
        )
        if state.shape != (V7_VISION_STATE_DIM,) or not bool(np.isfinite(state).all()):
            raise ValueError(f"Invalid V7 vision state vector: {state}")
        return state


__all__ = [
    "V7_CAMERA_CHANNELS",
    "V7_CAMERA_CLIPPING_RANGE_M",
    "V7_CAMERA_FOCAL_LENGTH_MM",
    "V7_CAMERA_HEIGHT",
    "V7_CAMERA_HORIZONTAL_APERTURE_MM",
    "V7_CAMERA_MOUNT_POSITION_M",
    "V7_CAMERA_MOUNT_QUAT_XYZW",
    "V7_CAMERA_PITCH_DOWN_DEG",
    "V7_CAMERA_UPDATE_PERIOD_S",
    "V7_CAMERA_WIDTH",
    "V7_CONTROL_HZ",
    "V7_HELD_OUT_SEED_MAX",
    "V7_HELD_OUT_SEED_MIN",
    "V7_PILE_MODES",
    "V7_VISION_ACTION_DIM",
    "V7_VISION_CAMERA_NAME",
    "V7_VISION_CAMERA_PARENT_BODY",
    "V7_VISION_CONTRACT_SCHEMA",
    "V7_VISION_STATE_DIM",
    "V7_VISION_STATE_NAMES",
    "V7EntryLocalOdomTracker",
    "build_v7_vision_contract",
    "canonical_sha256",
]
