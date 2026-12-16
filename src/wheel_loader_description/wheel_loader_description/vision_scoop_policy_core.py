"""Pure-Python state packing, safety filtering, and IPC client for Stage 3C ROS 2 deployment.

Zero ROS 2 or PyTorch imports are required by this module so that every contract invariant
can be verified deterministically offline while keeping the rclpy node thin and decoupled
from the PyTorch/LeRobot virtual environment (`env_act`).
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
import pickle
import socket
import struct
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image


STATE_DIM = 23
ACTION_DIM = 4
IMAGE_HEIGHT = 240
IMAGE_WIDTH = 320
MAX_PACKET_BYTES = 2 * 1024 * 1024
_HEADER = struct.Struct("!Q")

# Output command order matching `config/wheel_loader_controllers.yaml`
WHEEL_JOINT_NAMES: tuple[str, str, str, str] = (
    "front_left_wheel_joint",
    "front_right_wheel_joint",
    "rear_left_wheel_joint",
    "rear_right_wheel_joint",
)
# Observation state[9:13] order matching Isaac Lab USD articulation `find_joints(".*_wheel_joint")`
STATE_WHEEL_JOINT_NAMES: tuple[str, str, str, str] = (
    "rear_left_wheel_joint",
    "rear_right_wheel_joint",
    "front_left_wheel_joint",
    "front_right_wheel_joint",
)
POSITION_JOINT_NAMES: tuple[str, str, str] = (
    "articulation_joint",
    "boom_lift_joint",
    "bucket_tilt_joint",
)
REQUIRED_JOINT_NAMES: tuple[str, ...] = WHEEL_JOINT_NAMES + POSITION_JOINT_NAMES

# Isaac Lab `_get_state_observation` normalizes articulation position with ±0.611 rad,
# while `_pre_physics_step` decodes action[1] over `steering_target_range = (-0.48, 0.48)`.
ARTICULATION_STATE_NORM_LIMIT_RAD = 0.611

_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR")


@dataclass(frozen=True)
class PolicySafetyConfig:
    """Action ranges, actuator safety clamps, slew limits, and watchdog timeouts."""

    control_hz: float = 30.0
    # Frozen Isaac Lab V6 action normalization contract
    wheel_target_range: tuple[float, float] = (-1.05, 1.05)
    steering_target_range: tuple[float, float] = (-0.48, 0.48)
    boom_target_range: tuple[float, float] = (-0.17, 0.65)
    bucket_target_range: tuple[float, float] = (-1.04, 1.30)
    bucket_extension_start_rad: float = 0.70
    bucket_extended_upper_rad: float = 1.30
    wheel_differential_gain: float = 0.35
    # Hard safety bounds strictly within Gazebo ros2_control URDF limits
    safe_wheel_vel_range: tuple[float, float] = (-1.05, 1.05)
    safe_steering_pos_range: tuple[float, float] = (-0.48, 0.48)
    safe_steering_vel_range: tuple[float, float] = (-1.50, 1.50)
    hard_steering_limit_rad: float = 0.610865
    steering_kp: float = 3.0
    steering_deadband_rad: float = 0.005
    safe_boom_pos_range: tuple[float, float] = (-0.15, 0.65)
    safe_bucket_pos_range: tuple[float, float] = (-0.98, 0.72)
    # Hydraulic slew-rate limits for smooth physical execution (0 disables slew cap)
    max_boom_rate_rad_s: float = 0.60
    max_bucket_rate_rad_s: float = 0.90
    # Sensor & episode watchdogs
    max_camera_age_s: float = 0.50
    max_joint_state_age_s: float = 0.50
    max_odom_age_s: float = 0.50
    max_episode_duration_s: float = 28.0
    twist_in_body_frame: bool = True


@dataclass(frozen=True)
class PolicyCommand:
    """Safe, physically bounded commands for all four ros2_control controllers."""

    wheel_velocities: tuple[float, float, float, float]
    articulation_velocity: float
    boom_position: float
    bucket_position: float
    steering_target_rad: float
    safe_stop: bool
    clamped: bool
    reason: str = "active"


def _clamp(value: float, lower: float, upper: float) -> float:
    return float(min(max(float(value), float(lower)), float(upper)))


def _denormalize(action_val: float, target_range: tuple[float, float]) -> float:
    lower, upper = float(target_range[0]), float(target_range[1])
    return lower + 0.5 * (float(action_val) + 1.0) * (upper - lower)


def _normalize(value: float, target_range: tuple[float, float]) -> float:
    lower, upper = float(target_range[0]), float(target_range[1])
    return 2.0 * (float(value) - lower) / (upper - lower) - 1.0


def quaternion_xyzw_to_rotation_matrix(
    quat_xyzw: Sequence[float],
) -> np.ndarray:
    """Convert ROS/Gazebo XYZW quaternion to a 3x3 body->world rotation matrix."""
    qx, qy, qz, qw = (float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2]), float(quat_xyzw[3]))
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if not math.isfinite(norm) or norm < 1e-6:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = qx / norm, qy / norm, qz / norm, qw / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


class EntryLocalOdometryTracker:
    """Deployable entry-local odometry matching `isaaclab/two_scoop_act.py` 1:1.

    Latches `(x0, y0)` and unit heading `(hx, hy)` when an active scoop episode begins and
    produces `[dx_local/4.0, dy_local/1.0, sin(dyaw_local), max_dx_local/4.0]`.
    """

    def __init__(self) -> None:
        self._origin_xy: tuple[float, float] | None = None
        self._heading_xy: tuple[float, float] = (1.0, 0.0)
        self.max_dx_m: float = 0.0
        self.last_dx_m: float = 0.0
        self.last_dy_m: float = 0.0
        self.last_sin_dyaw: float = 0.0

    @property
    def is_latched(self) -> bool:
        return self._origin_xy is not None

    def clear(self) -> None:
        self._origin_xy = None
        self._heading_xy = (1.0, 0.0)
        self.max_dx_m = 0.0
        self.last_dx_m = 0.0
        self.last_dy_m = 0.0
        self.last_sin_dyaw = 0.0

    def reset(self, root_xy: tuple[float, float], forward_xy: tuple[float, float]) -> None:
        fx, fy = float(forward_xy[0]), float(forward_xy[1])
        norm = math.hypot(fx, fy)
        if not math.isfinite(norm) or norm < 1e-6:
            hx, hy = 1.0, 0.0
        else:
            hx, hy = fx / norm, fy / norm
        self._origin_xy = (float(root_xy[0]), float(root_xy[1]))
        self._heading_xy = (hx, hy)
        self.max_dx_m = 0.0
        self.last_dx_m = 0.0
        self.last_dy_m = 0.0
        self.last_sin_dyaw = 0.0

    def build_v2_state(
        self,
        proprio19: np.ndarray,
        root_xy: tuple[float, float],
    ) -> np.ndarray:
        raw = np.asarray(proprio19, dtype=np.float32)
        if raw.shape not in ((19,), (STATE_DIM,)):
            raise ValueError(f"Expected 19-D or 23-D proprio vector, got {raw.shape}.")
        if self._origin_xy is None:
            self.reset(root_xy, (float(raw[6]), float(raw[7])))
        x0, y0 = self._origin_xy
        hx, hy = self._heading_xy
        rx = float(root_xy[0]) - x0
        ry = float(root_xy[1]) - y0
        dx_local = rx * hx + ry * hy
        dy_local = -rx * hy + ry * hx

        fx, fy = float(raw[6]), float(raw[7])
        fnorm = math.hypot(fx, fy)
        if not math.isfinite(fnorm) or fnorm < 1e-6:
            sin_dyaw = 0.0
        else:
            cx, cy = fx / fnorm, fy / fnorm
            sin_dyaw = float(np.clip(hx * cy - hy * cx, -1.0, 1.0))

        if dx_local > self.max_dx_m:
            self.max_dx_m = float(dx_local)
        self.last_dx_m = float(dx_local)
        self.last_dy_m = float(dy_local)
        self.last_sin_dyaw = float(sin_dyaw)

        out = np.empty((STATE_DIM,), dtype=np.float32)
        out[:19] = raw[:19]
        out[19] = float(dx_local) / 4.0
        out[20] = float(dy_local) / 1.0
        out[21] = sin_dyaw
        out[22] = float(self.max_dx_m) / 4.0
        return out


def build_v2_observation_state(
    *,
    odom_pos_xyz: Sequence[float],
    odom_quat_xyzw: Sequence[float],
    odom_lin_vel_xyz: Sequence[float],
    odom_ang_vel_xyz: Sequence[float],
    joint_positions: Mapping[str, float],
    joint_velocities: Mapping[str, float],
    odom_tracker: EntryLocalOdometryTracker,
    config: PolicySafetyConfig,
) -> np.ndarray:
    """Build the exact 23-D `proprio19_entry_odom4` state expected by V6 ACT checkpoints."""
    missing = [name for name in REQUIRED_JOINT_NAMES if name not in joint_positions]
    if missing:
        raise KeyError(f"Missing required joint positions: {missing}")

    rot = quaternion_xyzw_to_rotation_matrix(odom_quat_xyzw)
    lin_vel = np.asarray(odom_lin_vel_xyz, dtype=np.float64)
    ang_vel = np.asarray(odom_ang_vel_xyz, dtype=np.float64)
    if config.twist_in_body_frame:
        lin_vel_w = rot @ lin_vel
        ang_vel_w = rot @ ang_vel
    else:
        lin_vel_w = lin_vel
        ang_vel_w = ang_vel

    forward_w = rot[:, 0]
    wheel_vels = np.array(
        [float(joint_velocities.get(name, 0.0)) for name in STATE_WHEEL_JOINT_NAMES],
        dtype=np.float64,
    )

    art_pos = float(joint_positions["articulation_joint"])
    boom_pos = float(joint_positions["boom_lift_joint"])
    bucket_pos = float(joint_positions["bucket_tilt_joint"])

    art_vel = float(joint_velocities.get("articulation_joint", 0.0))
    boom_vel = float(joint_velocities.get("boom_lift_joint", 0.0))
    bucket_vel = float(joint_velocities.get("bucket_tilt_joint", 0.0))

    proprio19 = np.empty((19,), dtype=np.float32)
    proprio19[0:3] = (lin_vel_w / 5.0).astype(np.float32)
    proprio19[3:6] = (ang_vel_w / 3.0).astype(np.float32)
    proprio19[6:9] = forward_w.astype(np.float32)
    proprio19[9:13] = (wheel_vels / 12.0).astype(np.float32)
    proprio19[13] = _normalize(art_pos, (-ARTICULATION_STATE_NORM_LIMIT_RAD, ARTICULATION_STATE_NORM_LIMIT_RAD))
    proprio19[14] = _normalize(boom_pos, config.boom_target_range)
    proprio19[15] = _normalize(bucket_pos, config.bucket_target_range)
    proprio19[16] = float(art_vel / 1.0)
    proprio19[17] = float(boom_vel / 0.3)
    proprio19[18] = float(bucket_vel / 0.4)

    state = odom_tracker.build_v2_state(
        proprio19,
        (float(odom_pos_xyz[0]), float(odom_pos_xyz[1])),
    )
    if not bool(np.isfinite(state).all()):
        raise ValueError("Constructed 23-D V2 observation contains non-finite values.")
    return state


def decode_ros_image_to_rgb240x320(
    *,
    data: bytes | bytearray | memoryview,
    width: int,
    height: int,
    encoding: str,
    step: int | None = None,
) -> np.ndarray:
    """Decode ROS 2 `sensor_msgs/Image` raw bytes into `(240, 320, 3)` uint8 RGB."""
    enc = encoding.strip().lower()
    if enc in ("rgb8", "bgr8"):
        channels = 3
    elif enc in ("rgba8", "bgra8"):
        channels = 4
    else:
        raise ValueError(f"Unsupported ROS image encoding: {encoding!r}")

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid ROS image dimensions: {width}x{height}")

    row_bytes = width * channels
    stride = row_bytes if step is None or step <= 0 else int(step)
    if stride < row_bytes:
        raise ValueError(f"ROS image step ({stride}) smaller than row width ({row_bytes}).")

    buf = np.frombuffer(data, dtype=np.uint8)
    expected_bytes = height * stride
    if buf.size < expected_bytes:
        raise ValueError(
            f"ROS image buffer truncated: got {buf.size} bytes, need {expected_bytes}."
        )
    rows = buf[:expected_bytes].reshape((height, stride))[:, :row_bytes]
    img = rows.reshape((height, width, channels))
    if enc == "rgb8":
        rgb = img
    elif enc == "bgr8":
        rgb = img[:, :, ::-1]
    elif enc == "rgba8":
        rgb = img[:, :, :3]
    else:
        rgb = img[:, :, 2::-1]

    if height == IMAGE_HEIGHT and width == IMAGE_WIDTH:
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    pil = Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8), mode="RGB")
    resized = pil.resize((IMAGE_WIDTH, IMAGE_HEIGHT), resample=_BILINEAR)
    return np.ascontiguousarray(np.asarray(resized, dtype=np.uint8))


class ActionSafetyFilter:
    """Maps normalized 4-D ACT outputs to bounded, slew-limited ros2_control commands."""

    def __init__(self, config: PolicySafetyConfig) -> None:
        self.config = config
        self._last_boom_cmd: float | None = None
        self._last_bucket_cmd: float | None = None

    def reset(
        self,
        *,
        current_boom_rad: float | None = None,
        current_bucket_rad: float | None = None,
    ) -> None:
        self._last_boom_cmd = (
            None
            if current_boom_rad is None
            else _clamp(current_boom_rad, *self.config.safe_boom_pos_range)
        )
        self._last_bucket_cmd = (
            None
            if current_bucket_rad is None
            else _clamp(current_bucket_rad, *self.config.safe_bucket_pos_range)
        )

    def safe_stop(
        self,
        *,
        current_boom_rad: float,
        current_bucket_rad: float,
        reason: str = "safe_stop",
    ) -> PolicyCommand:
        boom_hold = (
            self._last_boom_cmd
            if self._last_boom_cmd is not None
            else _clamp(current_boom_rad, *self.config.safe_boom_pos_range)
        )
        bucket_hold = (
            self._last_bucket_cmd
            if self._last_bucket_cmd is not None
            else _clamp(current_bucket_rad, *self.config.safe_bucket_pos_range)
        )
        self._last_boom_cmd = boom_hold
        self._last_bucket_cmd = bucket_hold
        return PolicyCommand(
            wheel_velocities=(0.0, 0.0, 0.0, 0.0),
            articulation_velocity=0.0,
            boom_position=boom_hold,
            bucket_position=bucket_hold,
            steering_target_rad=0.0,
            safe_stop=True,
            clamped=True,
            reason=reason,
        )

    def map_action(
        self,
        raw_action: Sequence[float] | np.ndarray,
        *,
        current_articulation_rad: float,
        current_boom_rad: float,
        current_bucket_rad: float,
        dt_s: float,
    ) -> PolicyCommand:
        arr = np.asarray(raw_action, dtype=np.float64)
        if arr.shape != (ACTION_DIM,) or not bool(np.isfinite(arr).all()):
            return self.safe_stop(
                current_boom_rad=current_boom_rad,
                current_bucket_rad=current_bucket_rad,
                reason="non_finite_or_bad_action",
            )

        clamped = bool(np.any((arr < -1.0) | (arr > 1.0)))
        a = np.clip(arr, -1.0, 1.0)

        cfg = self.config
        wheel_base = _denormalize(a[0], cfg.wheel_target_range)
        steer_target = _denormalize(a[1], cfg.steering_target_range)
        boom_target = _denormalize(a[2], cfg.boom_target_range)
        bucket_target = _denormalize(a[3], cfg.bucket_target_range)

        # Match Isaac Lab V5/V6 bucket dump extension sliver above 0.70 rad.
        b_min, b_max = cfg.bucket_target_range
        ext_start_act = 2.0 * (cfg.bucket_extension_start_rad - b_min) / (b_max - b_min) - 1.0
        if a[3] > ext_start_act and ext_start_act < 1.0:
            ext_frac = _clamp((a[3] - ext_start_act) / (1.0 - ext_start_act), 0.0, 1.0)
            bucket_target = cfg.bucket_extension_start_rad + ext_frac * (
                cfg.bucket_extended_upper_rad - cfg.bucket_extension_start_rad
            )

        # Differential 4-wheel target matching wheel_loader_granular_multicycle_env.py
        steer_limit = max(abs(cfg.steering_target_range[0]), abs(cfg.steering_target_range[1]))
        turn = _clamp(steer_target / max(steer_limit, 1e-6), -1.0, 1.0)
        gain = float(cfg.wheel_differential_gain)
        left_raw = wheel_base * (1.0 - gain * turn)
        right_raw = wheel_base * (1.0 + gain * turn)
        left_vel = _clamp(left_raw, *cfg.safe_wheel_vel_range)
        right_vel = _clamp(right_raw, *cfg.safe_wheel_vel_range)
        if left_vel != left_raw or right_vel != right_raw:
            clamped = True

        # Articulation position target -> bounded P-controlled angular velocity command
        steer_safe = _clamp(steer_target, *cfg.safe_steering_pos_range)
        if steer_safe != steer_target:
            clamped = True
        steer_err = steer_safe - float(current_articulation_rad)
        if abs(steer_err) < cfg.steering_deadband_rad:
            steer_vel = 0.0
        else:
            steer_vel_raw = cfg.steering_kp * steer_err
            steer_vel = _clamp(steer_vel_raw, *cfg.safe_steering_vel_range)
            if steer_vel != steer_vel_raw:
                clamped = True
        if current_articulation_rad >= cfg.hard_steering_limit_rad and steer_vel > 0.0:
            steer_vel = 0.0
            clamped = True
        elif current_articulation_rad <= -cfg.hard_steering_limit_rad and steer_vel < 0.0:
            steer_vel = 0.0
            clamped = True

        # Hard boom / bucket joint safety clamps
        boom_safe = _clamp(boom_target, *cfg.safe_boom_pos_range)
        bucket_safe = _clamp(bucket_target, *cfg.safe_bucket_pos_range)
        if boom_safe != boom_target or bucket_safe != bucket_target:
            clamped = True

        # Slew-rate smoothing for hydraulic position controllers
        eff_dt = max(float(dt_s), 1e-3)
        prev_boom = (
            self._last_boom_cmd
            if self._last_boom_cmd is not None
            else _clamp(current_boom_rad, *cfg.safe_boom_pos_range)
        )
        prev_bucket = (
            self._last_bucket_cmd
            if self._last_bucket_cmd is not None
            else _clamp(current_bucket_rad, *cfg.safe_bucket_pos_range)
        )
        if cfg.max_boom_rate_rad_s > 0.0:
            max_db = cfg.max_boom_rate_rad_s * eff_dt
            boom_cmd = _clamp(boom_safe, prev_boom - max_db, prev_boom + max_db)
            if boom_cmd != boom_safe:
                clamped = True
        else:
            boom_cmd = boom_safe
        if cfg.max_bucket_rate_rad_s > 0.0:
            max_dk = cfg.max_bucket_rate_rad_s * eff_dt
            bucket_cmd = _clamp(bucket_safe, prev_bucket - max_dk, prev_bucket + max_dk)
            if bucket_cmd != bucket_safe:
                clamped = True
        else:
            bucket_cmd = bucket_safe

        self._last_boom_cmd = boom_cmd
        self._last_bucket_cmd = bucket_cmd

        return PolicyCommand(
            wheel_velocities=(left_vel, right_vel, left_vel, right_vel),
            articulation_velocity=steer_vel,
            boom_position=boom_cmd,
            bucket_position=bucket_cmd,
            steering_target_rad=steer_safe,
            safe_stop=False,
            clamped=clamped,
            reason="active",
        )


def check_sensor_watchdog(
    *,
    now_s: float,
    camera_stamp_s: float | None,
    joint_state_stamp_s: float | None,
    odom_stamp_s: float | None,
    episode_start_s: float | None,
    config: PolicySafetyConfig,
) -> tuple[bool, str]:
    """Return `(ok, reason)` for sensor freshness and local-scoop time budget."""
    if camera_stamp_s is None:
        return False, "waiting_for_camera"
    if joint_state_stamp_s is None:
        return False, "waiting_for_joint_states"
    if odom_stamp_s is None:
        return False, "waiting_for_odometry"
    if (now_s - camera_stamp_s) > config.max_camera_age_s:
        return False, "stale_camera"
    if (now_s - joint_state_stamp_s) > config.max_joint_state_age_s:
        return False, "stale_joint_states"
    if (now_s - odom_stamp_s) > config.max_odom_age_s:
        return False, "stale_odometry"
    if (
        episode_start_s is not None
        and config.max_episode_duration_s > 0.0
        and (now_s - episode_start_s) >= config.max_episode_duration_s
    ):
        return False, "episode_budget_reached"
    return True, "ok"


class _NumpyCompatUnpickler(pickle.Unpickler):
    """Map NumPy 2.x `numpy._core` module paths to `numpy.core` on NumPy 1.x hosts."""

    def find_class(self, module: str, name: str) -> Any:
        if module.startswith("numpy._core"):
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)


def _recv_exact(conn: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = conn.recv(remaining)
        if not chunk:
            raise EOFError("ACT IPC socket closed unexpectedly.")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _ipc_request(conn: socket.socket, message: dict[str, Any]) -> dict[str, Any]:
    payload = pickle.dumps(message, protocol=5)
    if len(payload) > MAX_PACKET_BYTES:
        raise ValueError(f"IPC request exceeds limit: {len(payload)} bytes.")
    conn.sendall(_HEADER.pack(len(payload)) + payload)
    size = _HEADER.unpack(_recv_exact(conn, _HEADER.size))[0]
    if size < 1 or size > MAX_PACKET_BYTES:
        raise ValueError(f"Invalid IPC reply size: {size} bytes.")
    reply = _NumpyCompatUnpickler(io.BytesIO(_recv_exact(conn, size))).load()
    if not isinstance(reply, dict):
        raise TypeError("ACT IPC reply must be a dictionary.")
    if reply.get("status") != "ok":
        raise RuntimeError(f"ACT server rejected request: {reply}")
    return reply


class ActSocketClient:
    """Thin Unix-socket client for `isaaclab/scripts/serve_two_scoop_act.py`."""

    def __init__(self, socket_path: str, timeout_s: float = 5.0) -> None:
        self.socket_path = str(socket_path)
        self.timeout_s = float(timeout_s)
        self._sock: socket.socket | None = None
        self.server_info: dict[str, Any] = {}

    @property
    def connected(self) -> bool:
        return self._sock is not None

    def connect(self) -> dict[str, Any]:
        self.close()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout_s)
        sock.connect(self.socket_path)
        self._sock = sock
        self.server_info = _ipc_request(sock, {"command": "hello"})
        if int(self.server_info.get("state_dim", -1)) != STATE_DIM:
            raise ValueError(f"Server state_dim mismatch: {self.server_info}")
        if int(self.server_info.get("action_dim", -1)) != ACTION_DIM:
            raise ValueError(f"Server action_dim mismatch: {self.server_info}")
        return dict(self.server_info)

    def reset(self) -> None:
        if self._sock is None:
            raise RuntimeError("ActSocketClient is not connected.")
        _ipc_request(self._sock, {"command": "reset"})

    def act(self, state_23: np.ndarray, rgb_240x320x3: np.ndarray) -> np.ndarray:
        if self._sock is None:
            raise RuntimeError("ActSocketClient is not connected.")
        reply = _ipc_request(
            self._sock,
            {
                "command": "act",
                "state": np.asarray(state_23, dtype=np.float32),
                "rgb": np.asarray(rgb_240x320x3, dtype=np.uint8),
            },
        )
        action = np.asarray(reply["action"], dtype=np.float32)
        if action.shape != (ACTION_DIM,):
            raise ValueError(f"Expected action shape ({ACTION_DIM},), got {action.shape}.")
        return action

    def shutdown(self) -> None:
        if self._sock is not None:
            try:
                _ipc_request(self._sock, {"command": "shutdown"})
            finally:
                self.close()

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None
