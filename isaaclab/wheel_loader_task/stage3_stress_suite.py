"""Pre-registered Stage 3A zero-modification generalization stress suite.

Evaluates the existing Stage 2D pure onboard-vision scooping policy unchanged across
four physical/deployment stress dimensions under the exact frozen V6 two-scoop
acceptance contract (seeds 42..46, zero threshold overrides):

1. `lighting_camera`: dim/low-angle dusk lighting shift & rooftop camera pose misalignment.
2. `physics_pile`: slippery/light granules, rough/heavy granules, and shifted/jittered pile.
3. `latency`: end-to-end camera + action execution transport delay (67 ms and 133 ms @ 30 Hz).
4. `odom_slip`: entry-relative local odometry wheel-slip scale error, drift, and noise.

This module has zero Isaac Sim imports at import time so it can be unit-tested offline.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any

import numpy as np


STAGE3A_SCHEMA = "wheel_loader_stage3a_stress_suite_v1"

# Frozen V6 baseline defaults (mirroring two_scoop_vision_env.py & two_scoop_transfer_env_cfg.py).
BASELINE_CAMERA_POS_M: tuple[float, float, float] = (1.0, 0.0, 4.25)
BASELINE_CAMERA_QUAT_XYZW: tuple[float, float, float, float] = (
    0.0,
    math.sin(math.radians(16.0)),
    0.0,
    math.cos(math.radians(16.0)),
)
BASELINE_DOME_INTENSITY: float = 680.0
BASELINE_DOME_COLOR: tuple[float, float, float] = (0.74, 0.84, 0.98)
BASELINE_KEY_INTENSITY: float = 2650.0
BASELINE_KEY_COLOR: tuple[float, float, float] = (1.0, 0.93, 0.82)
BASELINE_KEY_AZIMUTH_DEG: float = 132.0
BASELINE_KEY_ELEVATION_DEG: float = 44.0
BASELINE_GRANULE_STATIC_FRICTION: float = 0.40
BASELINE_GRANULE_DYNAMIC_FRICTION: float = 0.30
BASELINE_GRANULE_MASS_KG: float = 3.50
BASELINE_PILE_XY_OFFSET_M: tuple[float, float] = (0.0, 0.0)
BASELINE_PILE_XY_JITTER_M: tuple[float, float] = (0.008, 0.004)

# Safe bunker clearance bounds verified from V6 scene geometry:
# initial stones span x in [6.40, 10.22], y in [-0.945, 1.005];
# front_lip x=5.75, back_wall inner x=10.94, cheek inner |y|=1.522, stone radius ~0.13 m.
# Negative X moves downhill onto flatter apron (zero ramp penetration).
SAFE_PILE_OFFSET_X_RANGE_M: tuple[float, float] = (-0.35, 0.0)
SAFE_PILE_OFFSET_Y_RANGE_M: tuple[float, float] = (-0.25, 0.25)


@dataclass(frozen=True)
class Stage3AStressProfile:
    """Immutable specification of one Stage 3A perturbation condition."""

    name: str
    dimension: str
    zh_label: str
    description: str
    requires_usd_scene_rebuild: bool

    # Dimension 1: lighting & camera pose
    dome_intensity: float | None = None
    dome_color: tuple[float, float, float] | None = None
    key_intensity: float | None = None
    key_color: tuple[float, float, float] | None = None
    key_azimuth_deg: float | None = None
    key_elevation_deg: float | None = None
    camera_pos_delta_m: tuple[float, float, float] | None = None
    camera_rpy_delta_deg: tuple[float, float, float] | None = None

    # Dimension 2: granule friction / mass & pile offset / jitter
    granule_static_friction: float | None = None
    granule_dynamic_friction: float | None = None
    granule_mass_kg: float | None = None
    pile_xy_offset_m: tuple[float, float] | None = None
    pile_xy_jitter_m: tuple[float, float] | None = None

    # Dimension 3: sensor & actuator transport latency (in 30 Hz control ticks)
    obs_delay_steps: int = 0
    action_delay_steps: int = 0

    # Dimension 4: entry-relative local odometry slip, bias, drift, and Gaussian noise
    odom_dx_scale: float = 1.0
    odom_dy_scale: float = 1.0
    odom_xy_noise_std_m: float = 0.0
    odom_yaw_noise_std_rad: float = 0.0
    odom_xy_drift_std_m_per_step: float = 0.0
    odom_dx_drift_bias_m_per_step: float = 0.0
    odom_dy_drift_bias_m_per_step: float = 0.0
    odom_yaw_drift_std_rad_per_step: float = 0.0

    def has_odom_perturbation(self) -> bool:
        return (
            abs(self.odom_dx_scale - 1.0) > 1e-9
            or abs(self.odom_dy_scale - 1.0) > 1e-9
            or self.odom_xy_noise_std_m > 0.0
            or self.odom_yaw_noise_std_rad > 0.0
            or self.odom_xy_drift_std_m_per_step > 0.0
            or abs(self.odom_dx_drift_bias_m_per_step) > 1e-9
            or abs(self.odom_dy_drift_bias_m_per_step) > 1e-9
            or self.odom_yaw_drift_std_rad_per_step > 0.0
        )

    def has_latency_perturbation(self) -> bool:
        return self.obs_delay_steps > 0 or self.action_delay_steps > 0


# Pre-registered Stage 3A benchmark profiles (locked before any evaluation run).
STAGE3A_PROFILES: tuple[Stage3AStressProfile, ...] = (
    # --- Dimension 3 & 4: runtime wrappers (can run sequentially in one Isaac Sim launch) ---
    Stage3AStressProfile(
        name="latency_2tick_67ms",
        dimension="latency",
        zh_label="延迟-轻度(67ms)",
        description="1 tick (33 ms) RGB/state delay + 1 tick (33 ms) action execution delay @ 30 Hz.",
        requires_usd_scene_rebuild=False,
        obs_delay_steps=1,
        action_delay_steps=1,
    ),
    Stage3AStressProfile(
        name="latency_4tick_133ms",
        dimension="latency",
        zh_label="延迟-重度(133ms)",
        description="2 ticks (67 ms) RGB/state delay + 2 ticks (67 ms) action execution delay @ 30 Hz.",
        requires_usd_scene_rebuild=False,
        obs_delay_steps=2,
        action_delay_steps=2,
    ),
    Stage3AStressProfile(
        name="odom_slip_underestimate",
        dimension="odom_slip",
        zh_label="里程计打滑-低估(0.85x+漂移)",
        description="0.85x forward / 0.90x lateral scale + 3 cm XY noise + 0.025 rad yaw noise + random-walk drift.",
        requires_usd_scene_rebuild=False,
        odom_dx_scale=0.85,
        odom_dy_scale=0.90,
        odom_xy_noise_std_m=0.03,
        odom_yaw_noise_std_rad=0.025,
        odom_xy_drift_std_m_per_step=0.004,
        odom_yaw_drift_std_rad_per_step=0.002,
    ),
    Stage3AStressProfile(
        name="odom_slip_overestimate",
        dimension="odom_slip",
        zh_label="里程计打滑-空转高估(1.18x+偏漂)",
        description="1.18x forward wheel-spin over-report + 1.10x lateral + noise + lateral drift bias.",
        requires_usd_scene_rebuild=False,
        odom_dx_scale=1.18,
        odom_dy_scale=1.10,
        odom_xy_noise_std_m=0.03,
        odom_yaw_noise_std_rad=0.025,
        odom_xy_drift_std_m_per_step=0.004,
        odom_dy_drift_bias_m_per_step=0.003,
        odom_yaw_drift_std_rad_per_step=0.002,
    ),
    # --- Dimension 1: lighting & camera pose (USD scene rebuild per profile) ---
    Stage3AStressProfile(
        name="vision_lighting_dim_lowsun",
        dimension="lighting_camera",
        zh_label="光照变化(暗光+低角度逆侧光)",
        description="Dim overcast sky (dome 260) + low-angle opposite-side dusk sun (key 950, az 218 deg, el 18 deg).",
        requires_usd_scene_rebuild=True,
        dome_intensity=260.0,
        dome_color=(0.58, 0.68, 0.85),
        key_intensity=950.0,
        key_color=(1.0, 0.78, 0.56),
        key_azimuth_deg=218.0,
        key_elevation_deg=18.0,
    ),
    Stage3AStressProfile(
        name="vision_camera_pose_shift",
        dimension="lighting_camera",
        zh_label="相机安装偏移(位姿+角度)",
        description="Camera mount shifted (+8, +8, -8) cm and rotated (+2.0 roll, +3.5 pitch, -2.5 yaw) deg.",
        requires_usd_scene_rebuild=True,
        camera_pos_delta_m=(0.08, 0.08, -0.08),
        camera_rpy_delta_deg=(2.0, 3.5, -2.5),
    ),
    # --- Dimension 2: granule friction/mass & pile geometry (USD scene rebuild per profile) ---
    Stage3AStressProfile(
        name="physics_slippery_light",
        dimension="physics_pile",
        zh_label="物料变轻变滑(2.2kg/低摩擦)",
        description="Lighter slippery stones: mass 2.2 kg (-37%), static friction 0.22, dynamic friction 0.16.",
        requires_usd_scene_rebuild=True,
        granule_static_friction=0.22,
        granule_dynamic_friction=0.16,
        granule_mass_kg=2.2,
    ),
    Stage3AStressProfile(
        name="physics_rough_heavy",
        dimension="physics_pile",
        zh_label="物料变重变涩(5.2kg/高摩擦)",
        description="Heavier rough stones: mass 5.2 kg (+49%), static friction 0.72, dynamic friction 0.58.",
        requires_usd_scene_rebuild=True,
        granule_static_friction=0.72,
        granule_dynamic_friction=0.58,
        granule_mass_kg=5.2,
    ),
    Stage3AStressProfile(
        name="pile_offset_shift",
        dimension="physics_pile",
        zh_label="料堆整体偏移(前移22cm+左偏20cm)",
        description="Pile shifted (-0.22, +0.20) m inside safe bunker clearance + 4 cm XY reset jitter.",
        requires_usd_scene_rebuild=True,
        pile_xy_offset_m=(-0.22, 0.20),
        pile_xy_jitter_m=(0.04, 0.04),
    ),
)

STAGE3A_PROFILES_BY_NAME: dict[str, Stage3AStressProfile] = {
    p.name: p for p in STAGE3A_PROFILES
}


def get_stage3a_profile(name: str) -> Stage3AStressProfile:
    if name not in STAGE3A_PROFILES_BY_NAME:
        known = ", ".join(STAGE3A_PROFILES_BY_NAME)
        raise KeyError(f"Unknown Stage 3A stress profile {name!r}. Known: {known}")
    return STAGE3A_PROFILES_BY_NAME[name]


def stage3a_suite_dict() -> dict[str, Any]:
    return {
        "schema": STAGE3A_SCHEMA,
        "profiles": [asdict(p) for p in STAGE3A_PROFILES],
    }


def stage3a_suite_sha256() -> str:
    payload = json.dumps(
        stage3a_suite_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _quat_mul_xyzw(
    q1: tuple[float, float, float, float],
    q2: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (x / n, y / n, z / n, w / n)


def euler_rpy_deg_to_quat_xyzw(
    roll_deg: float, pitch_deg: float, yaw_deg: float
) -> tuple[float, float, float, float]:
    """Intrinsic Z-Y-X (yaw, pitch, roll) rotation as unit XYZW quaternion."""
    hr = 0.5 * math.radians(roll_deg)
    hp = 0.5 * math.radians(pitch_deg)
    hy = 0.5 * math.radians(yaw_deg)
    q_roll = (math.sin(hr), 0.0, 0.0, math.cos(hr))
    q_pitch = (0.0, math.sin(hp), 0.0, math.cos(hp))
    q_yaw = (0.0, 0.0, math.sin(hy), math.cos(hy))
    return _quat_mul_xyzw(_quat_mul_xyzw(q_yaw, q_pitch), q_roll)


def compose_camera_quat_xyzw(
    base_xyzw: tuple[float, float, float, float],
    delta_rpy_deg: tuple[float, float, float],
) -> tuple[float, float, float, float]:
    """Compose a camera-local delta RPY rotation onto a base XYZW quaternion."""
    q_delta = euler_rpy_deg_to_quat_xyzw(*delta_rpy_deg)
    return _quat_mul_xyzw(base_xyzw, q_delta)


def sun_quat_xyzw(
    azimuth_deg: float, elevation_deg: float
) -> tuple[float, float, float, float]:
    """Compute XYZW quaternion rotating DistantLight local -Z toward the ground."""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    dx = -math.cos(el) * math.cos(az)
    dy = -math.cos(el) * math.sin(az)
    dz = -math.sin(el)
    z_axis = (-dx, -dy, -dz)
    up = (0.0, 0.0, 1.0)
    xx = up[1] * z_axis[2] - up[2] * z_axis[1]
    xy = up[2] * z_axis[0] - up[0] * z_axis[2]
    xz = up[0] * z_axis[1] - up[1] * z_axis[0]
    x_norm = math.sqrt(xx * xx + xy * xy + xz * xz)
    x_axis = (xx / x_norm, xy / x_norm, xz / x_norm)
    y_axis = (
        z_axis[1] * x_axis[2] - z_axis[2] * x_axis[1],
        z_axis[2] * x_axis[0] - z_axis[0] * x_axis[2],
        z_axis[0] * x_axis[1] - z_axis[1] * x_axis[0],
    )
    m = (
        (x_axis[0], y_axis[0], z_axis[0]),
        (x_axis[1], y_axis[1], z_axis[1]),
        (x_axis[2], y_axis[2], z_axis[2]),
    )
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return (
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
            0.25 * s,
        )
    idx = max(range(3), key=lambda i: m[i][i])
    if idx == 0:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        return (
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[2][1] - m[1][2]) / s,
        )
    if idx == 1:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        return (
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
            (m[0][2] - m[2][0]) / s,
        )
    s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
    return (
        (m[0][2] + m[2][0]) / s,
        (m[1][2] + m[2][1]) / s,
        0.25 * s,
        (m[1][0] - m[0][1]) / s,
    )


class DelayPipeline:
    """Deterministic FIFO observation + action transport delay for local scoop attempts.

    - `obs_delay_steps = k_o`: on step `t`, the policy receives observation from `max(0, t - k_o)`.
    - `action_delay_steps = k_a`: on step `t`, the actuator receives `hold_action` for `t < k_a`,
      and the policy action computed at step `t - k_a` for `t >= k_a`.
    """

    def __init__(self, obs_delay_steps: int = 0, action_delay_steps: int = 0) -> None:
        if obs_delay_steps < 0 or action_delay_steps < 0:
            raise ValueError("Delay steps must be non-negative.")
        self.obs_delay_steps = int(obs_delay_steps)
        self.action_delay_steps = int(action_delay_steps)
        self._obs_queue: deque[tuple[np.ndarray, np.ndarray]] = deque()
        self._act_queue: deque[np.ndarray] = deque()
        self._hold_action: np.ndarray | None = None
        self.total_steps: int = 0

    def reset(
        self,
        initial_state: np.ndarray,
        initial_rgb: np.ndarray,
        hold_action: np.ndarray,
    ) -> None:
        state_copy = np.asarray(initial_state, dtype=np.float32).copy()
        rgb_copy = np.asarray(initial_rgb, dtype=np.uint8).copy()
        hold_copy = np.asarray(hold_action, dtype=np.float32).copy()
        self._hold_action = hold_copy
        self._obs_queue = deque(
            (state_copy.copy(), rgb_copy.copy()) for _ in range(self.obs_delay_steps)
        )
        self._act_queue = deque(
            hold_copy.copy() for _ in range(self.action_delay_steps)
        )
        self.total_steps = 0

    def push_and_pop_obs(
        self, state_np: np.ndarray, rgb_np: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        self.total_steps += 1
        s_copy = np.asarray(state_np, dtype=np.float32).copy()
        r_copy = np.asarray(rgb_np, dtype=np.uint8).copy()
        if self.obs_delay_steps == 0:
            return s_copy, r_copy
        if len(self._obs_queue) == 0:
            for _ in range(self.obs_delay_steps):
                self._obs_queue.append((s_copy.copy(), r_copy.copy()))
        self._obs_queue.append((s_copy, r_copy))
        return self._obs_queue.popleft()

    def push_and_pop_action(self, policy_action: np.ndarray) -> np.ndarray:
        a_copy = np.asarray(policy_action, dtype=np.float32).copy()
        if self.action_delay_steps == 0:
            return a_copy
        if len(self._act_queue) == 0:
            fill = self._hold_action if self._hold_action is not None else a_copy
            for _ in range(self.action_delay_steps):
                self._act_queue.append(fill.copy())
        self._act_queue.append(a_copy)
        return self._act_queue.popleft()


class NoisyEntryLocalOdometryTracker:
    """Drop-in replacement for EntryLocalOdometryTracker with realistic wheel slip & drift.

    Never modifies `raw_state[:19]`; perturbs only the 4 entry-relative odometry channels
    `out[19:23] = [dx_noisy / 4.0, dy_noisy / 1.0, sin(dyaw_noisy), max_dx_noisy / 4.0]`.
    """

    def __init__(self, profile: Stage3AStressProfile) -> None:
        self.profile = profile
        self._origin_xy: tuple[float, float] | None = None
        self._heading_xy: tuple[float, float] = (1.0, 0.0)
        self._rng = np.random.default_rng(0)
        self._drift_dx_m: float = 0.0
        self._drift_dy_m: float = 0.0
        self._drift_yaw_rad: float = 0.0
        self.max_dx_m: float = 0.0
        self.last_dx_m: float = 0.0
        self.true_max_dx_m: float = 0.0
        self.true_last_dx_m: float = 0.0
        self.max_abs_dx_err_m: float = 0.0
        self.max_abs_dy_err_m: float = 0.0
        self.max_abs_yaw_err_rad: float = 0.0

    def reset(
        self,
        root_xy: tuple[float, float],
        forward_xy: tuple[float, float],
        *,
        rng_seed: int,
    ) -> None:
        fx, fy = float(forward_xy[0]), float(forward_xy[1])
        norm = float(np.hypot(fx, fy))
        if norm < 1e-6:
            hx, hy = 1.0, 0.0
        else:
            hx, hy = fx / norm, fy / norm
        self._origin_xy = (float(root_xy[0]), float(root_xy[1]))
        self._heading_xy = (hx, hy)
        self._rng = np.random.default_rng(int(rng_seed))
        self._drift_dx_m = 0.0
        self._drift_dy_m = 0.0
        self._drift_yaw_rad = 0.0
        self.max_dx_m = 0.0
        self.last_dx_m = 0.0
        self.true_max_dx_m = 0.0
        self.true_last_dx_m = 0.0
        self.max_abs_dx_err_m = 0.0
        self.max_abs_dy_err_m = 0.0
        self.max_abs_yaw_err_rad = 0.0

    def build_v2_state(
        self,
        raw_state_23: np.ndarray,
        root_xy: tuple[float, float],
    ) -> np.ndarray:
        raw = np.asarray(raw_state_23, dtype=np.float32)
        if raw.shape != (23,):
            raise ValueError(f"Expected raw state shape (23,), got {raw.shape}.")
        if self._origin_xy is None:
            self.reset(root_xy, (float(raw[6]), float(raw[7])), rng_seed=0)
        x0, y0 = self._origin_xy
        hx, hy = self._heading_xy
        rx = float(root_xy[0]) - x0
        ry = float(root_xy[1]) - y0
        true_dx = rx * hx + ry * hy
        true_dy = -rx * hy + ry * hx

        fx, fy = float(raw[6]), float(raw[7])
        fnorm = float(np.hypot(fx, fy))
        if fnorm < 1e-6:
            true_dyaw = 0.0
        else:
            cx, cy = fx / fnorm, fy / fnorm
            true_dyaw = float(math.atan2(hx * cy - hy * cx, hx * cx + hy * cy))

        p = self.profile
        if p.has_odom_perturbation():
            if p.odom_xy_drift_std_m_per_step > 0.0:
                self._drift_dx_m += float(
                    self._rng.normal(0.0, p.odom_xy_drift_std_m_per_step)
                )
                self._drift_dy_m += float(
                    self._rng.normal(0.0, p.odom_xy_drift_std_m_per_step)
                )
            self._drift_dx_m += float(p.odom_dx_drift_bias_m_per_step)
            self._drift_dy_m += float(p.odom_dy_drift_bias_m_per_step)
            if p.odom_yaw_drift_std_rad_per_step > 0.0:
                self._drift_yaw_rad += float(
                    self._rng.normal(0.0, p.odom_yaw_drift_std_rad_per_step)
                )

            noise_dx = (
                float(self._rng.normal(0.0, p.odom_xy_noise_std_m))
                if p.odom_xy_noise_std_m > 0.0
                else 0.0
            )
            noise_dy = (
                float(self._rng.normal(0.0, p.odom_xy_noise_std_m))
                if p.odom_xy_noise_std_m > 0.0
                else 0.0
            )
            noise_yaw = (
                float(self._rng.normal(0.0, p.odom_yaw_noise_std_rad))
                if p.odom_yaw_noise_std_rad > 0.0
                else 0.0
            )

            dx_obs = true_dx * float(p.odom_dx_scale) + self._drift_dx_m + noise_dx
            dy_obs = true_dy * float(p.odom_dy_scale) + self._drift_dy_m + noise_dy
            dyaw_obs = true_dyaw + self._drift_yaw_rad + noise_yaw
        else:
            dx_obs = true_dx
            dy_obs = true_dy
            dyaw_obs = true_dyaw

        sin_dyaw_obs = float(np.clip(math.sin(dyaw_obs), -1.0, 1.0))

        if true_dx > self.true_max_dx_m:
            self.true_max_dx_m = float(true_dx)
        self.true_last_dx_m = float(true_dx)

        if dx_obs > self.max_dx_m:
            self.max_dx_m = float(dx_obs)
        self.last_dx_m = float(dx_obs)

        self.max_abs_dx_err_m = max(self.max_abs_dx_err_m, abs(dx_obs - true_dx))
        self.max_abs_dy_err_m = max(self.max_abs_dy_err_m, abs(dy_obs - true_dy))
        self.max_abs_yaw_err_rad = max(
            self.max_abs_yaw_err_rad, abs(dyaw_obs - true_dyaw)
        )

        out = np.empty((23,), dtype=np.float32)
        out[:19] = raw[:19]
        out[19] = float(dx_obs) / 4.0
        out[20] = float(dy_obs) / 1.0
        out[21] = sin_dyaw_obs
        out[22] = float(self.max_dx_m) / 4.0
        return out


def apply_stage3a_profile_to_env_cfg(cfg: Any, profile: Stage3AStressProfile) -> dict[str, Any]:
    """Apply USD/reset-level Stage 3A perturbations to a TwoScoopVisionEnvCfg instance.

    Returns a dictionary describing the exact applied config values for audit logging.
    Never modifies any frozen two-scoop acceptance contract fields.
    """
    applied: dict[str, Any] = {"profile": profile.name}

    # 1. Lighting
    if profile.dome_intensity is not None or profile.dome_color is not None:
        dome = deepcopy(cfg.scene.dome_light)
        if profile.dome_intensity is not None:
            dome.spawn.intensity = float(profile.dome_intensity)
        if profile.dome_color is not None:
            dome.spawn.color = tuple(float(c) for c in profile.dome_color)
        cfg.scene.dome_light = dome
        applied["dome_light"] = {
            "intensity": float(dome.spawn.intensity),
            "color": list(dome.spawn.color),
        }

    if (
        profile.key_intensity is not None
        or profile.key_color is not None
        or profile.key_azimuth_deg is not None
        or profile.key_elevation_deg is not None
    ):
        key = deepcopy(cfg.scene.key_light)
        if profile.key_intensity is not None:
            key.spawn.intensity = float(profile.key_intensity)
        if profile.key_color is not None:
            key.spawn.color = tuple(float(c) for c in profile.key_color)
        if profile.key_azimuth_deg is not None or profile.key_elevation_deg is not None:
            az = (
                float(profile.key_azimuth_deg)
                if profile.key_azimuth_deg is not None
                else BASELINE_KEY_AZIMUTH_DEG
            )
            el = (
                float(profile.key_elevation_deg)
                if profile.key_elevation_deg is not None
                else BASELINE_KEY_ELEVATION_DEG
            )
            key.init_state.rot = sun_quat_xyzw(az, el)
        cfg.scene.key_light = key
        applied["key_light"] = {
            "intensity": float(key.spawn.intensity),
            "color": list(key.spawn.color),
            "rot_xyzw": [round(float(v), 6) for v in key.init_state.rot],
        }

    # 2. Camera pose
    if profile.camera_pos_delta_m is not None or profile.camera_rpy_delta_deg is not None:
        cam = deepcopy(cfg.scene.policy_camera)
        base_pos = tuple(float(v) for v in cam.offset.pos)
        base_rot = tuple(float(v) for v in cam.offset.rot)
        if profile.camera_pos_delta_m is not None:
            dx, dy, dz = profile.camera_pos_delta_m
            cam.offset.pos = (base_pos[0] + dx, base_pos[1] + dy, base_pos[2] + dz)
        if profile.camera_rpy_delta_deg is not None:
            cam.offset.rot = compose_camera_quat_xyzw(
                base_rot, profile.camera_rpy_delta_deg
            )
        cfg.scene.policy_camera = cam
        applied["policy_camera"] = {
            "pos": [round(float(v), 6) for v in cam.offset.pos],
            "rot_xyzw": [round(float(v), 6) for v in cam.offset.rot],
        }

    # 3. Granule friction & mass
    if (
        profile.granule_static_friction is not None
        or profile.granule_dynamic_friction is not None
        or profile.granule_mass_kg is not None
    ):
        import isaaclab.sim as sim_utils

        for rigid_cfg in cfg.scene.payload_cubes.rigid_objects.values():
            rigid_cfg.spawn = deepcopy(rigid_cfg.spawn)
            if (
                profile.granule_static_friction is not None
                or profile.granule_dynamic_friction is not None
            ):
                mat = deepcopy(rigid_cfg.spawn.physics_material)
                if profile.granule_static_friction is not None:
                    mat.static_friction = float(profile.granule_static_friction)
                if profile.granule_dynamic_friction is not None:
                    mat.dynamic_friction = float(profile.granule_dynamic_friction)
                rigid_cfg.spawn.physics_material = mat
            if profile.granule_mass_kg is not None:
                rigid_cfg.spawn.mass_props = sim_utils.MassPropertiesCfg(
                    mass=float(profile.granule_mass_kg)
                )
        if profile.granule_mass_kg is not None:
            cfg.particle_mass_kg = float(profile.granule_mass_kg)
        applied["granule_physics"] = {
            "static_friction": profile.granule_static_friction,
            "dynamic_friction": profile.granule_dynamic_friction,
            "mass_kg": profile.granule_mass_kg,
        }

    # 4. Pile offset & jitter
    if profile.pile_xy_offset_m is not None:
        ox, oy = profile.pile_xy_offset_m
        if not (SAFE_PILE_OFFSET_X_RANGE_M[0] <= ox <= SAFE_PILE_OFFSET_X_RANGE_M[1]):
            raise ValueError(
                f"pile_xy_offset_m x={ox} outside safe downhill range {SAFE_PILE_OFFSET_X_RANGE_M}."
            )
        if not (SAFE_PILE_OFFSET_Y_RANGE_M[0] <= oy <= SAFE_PILE_OFFSET_Y_RANGE_M[1]):
            raise ValueError(
                f"pile_xy_offset_m y={oy} outside safe lateral range {SAFE_PILE_OFFSET_Y_RANGE_M}."
            )
        cfg.pile_xy_offset = (float(ox), float(oy))
        applied["pile_xy_offset_m"] = [float(ox), float(oy)]

    if profile.pile_xy_jitter_m is not None:
        jx, jy = profile.pile_xy_jitter_m
        cfg.pile_xy_jitter = (float(jx), float(jy))
        applied["pile_xy_jitter_m"] = [float(jx), float(jy)]

    return applied


__all__ = [
    "BASELINE_CAMERA_POS_M",
    "BASELINE_CAMERA_QUAT_XYZW",
    "BASELINE_DOME_COLOR",
    "BASELINE_DOME_INTENSITY",
    "BASELINE_GRANULE_DYNAMIC_FRICTION",
    "BASELINE_GRANULE_MASS_KG",
    "BASELINE_GRANULE_STATIC_FRICTION",
    "BASELINE_KEY_AZIMUTH_DEG",
    "BASELINE_KEY_COLOR",
    "BASELINE_KEY_ELEVATION_DEG",
    "BASELINE_KEY_INTENSITY",
    "BASELINE_PILE_XY_JITTER_M",
    "BASELINE_PILE_XY_OFFSET_M",
    "DelayPipeline",
    "NoisyEntryLocalOdometryTracker",
    "SAFE_PILE_OFFSET_X_RANGE_M",
    "SAFE_PILE_OFFSET_Y_RANGE_M",
    "STAGE3A_PROFILES",
    "STAGE3A_PROFILES_BY_NAME",
    "STAGE3A_SCHEMA",
    "Stage3AStressProfile",
    "apply_stage3a_profile_to_env_cfg",
    "compose_camera_quat_xyzw",
    "euler_rpy_deg_to_quat_xyzw",
    "get_stage3a_profile",
    "stage3a_suite_dict",
    "stage3a_suite_sha256",
    "sun_quat_xyzw",
]
