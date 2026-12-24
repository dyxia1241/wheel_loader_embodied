"""Pre-registered V7 W4 5-Dimension Robustness & Hydraulic Smoothness Stress Suite.

Pure Python / NumPy (zero Isaac Sim imports at import time) so all profile specs,
delay FIFO pipelines, noisy V7 18-D onboard odometry perturbations, and camera/light
quaternion helpers are unit-tested offline before running any closed-loop simulation.

Never touches any frozen V6 file.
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

from .wide_yard_v7_vision_contract import (
    V7_CAMERA_MOUNT_POSITION_M,
    V7_CAMERA_MOUNT_QUAT_XYZW,
    V7_VISION_STATE_DIM,
)


V7_STRESS_SCHEMA = "wheel_loader_wide_yard_v7_stress_suite_v1"

V7_BASELINE_DOME_INTENSITY: float = 700.0
V7_BASELINE_DOME_COLOR: tuple[float, float, float] = (0.76, 0.85, 0.98)
V7_BASELINE_KEY_INTENSITY: float = 2700.0
V7_BASELINE_KEY_COLOR: tuple[float, float, float] = (1.0, 0.94, 0.84)
V7_BASELINE_KEY_AZIMUTH_DEG: float = 135.0
V7_BASELINE_KEY_ELEVATION_DEG: float = 42.0
V7_BASELINE_GRAVEL_STATIC_FRICTION: float = 0.82
V7_BASELINE_GRAVEL_DYNAMIC_FRICTION: float = 0.68


@dataclass(frozen=True)
class V7StressProfile:
    """Immutable specification of one pre-registered V7 robustness/ablation condition."""

    name: str
    dimension: str
    zh_label: str
    description: str
    requires_usd_scene_rebuild: bool

    # Hydraulic smoothing toggle (allows exact before/after rock-flight A/B!)
    smooth_hydraulics: bool = True

    # Particle count override (e.g. 2000 for zero-shot heavy-pile density scaling)
    particles: int = 1600

    # Dim 1: Lighting & camera mount perturbation
    dome_intensity: float | None = None
    dome_color: tuple[float, float, float] | None = None
    key_intensity: float | None = None
    key_color: tuple[float, float, float] | None = None
    key_azimuth_deg: float | None = None
    key_elevation_deg: float | None = None
    camera_pos_delta_m: tuple[float, float, float] | None = None
    camera_rpy_delta_deg: tuple[float, float, float] | None = None

    # Dim 2: Rock physics & pile spatial shift
    rock_mass_scale: float = 1.0
    gravel_static_friction: float | None = None
    gravel_dynamic_friction: float | None = None
    pile_xy_shift_m: tuple[float, float] = (0.0, 0.0)

    # Dim 3: Sensor & actuator transport latency (in 10 Hz control ticks = 100 ms/tick)
    obs_delay_steps: int = 0
    action_delay_steps: int = 0

    # Dim 4: Onboard entry-local odometry wheel-slip & drift
    odom_dx_scale: float = 1.0
    odom_dy_scale: float = 1.0
    odom_xy_noise_std_m: float = 0.0
    odom_yaw_noise_std_rad: float = 0.0
    odom_xy_drift_std_m_per_step: float = 0.0
    odom_dy_drift_bias_m_per_step: float = 0.0
    odom_yaw_drift_std_rad_per_step: float = 0.0

    def has_odom_perturbation(self) -> bool:
        return (
            abs(self.odom_dx_scale - 1.0) > 1e-9
            or abs(self.odom_dy_scale - 1.0) > 1e-9
            or self.odom_xy_noise_std_m > 0.0
            or self.odom_yaw_noise_std_rad > 0.0
            or self.odom_xy_drift_std_m_per_step > 0.0
            or abs(self.odom_dy_drift_bias_m_per_step) > 1e-9
            or self.odom_yaw_drift_std_rad_per_step > 0.0
        )

    def has_latency_perturbation(self) -> bool:
        return self.obs_delay_steps > 0 or self.action_delay_steps > 0


# Pre-registered V7 W4 Stress & Hydraulic Smoothness Profiles (LOCKED BEFORE RUNNING).
V7_STRESS_PROFILES: tuple[V7StressProfile, ...] = (
    # --- Runtime-only batch (share one clean Isaac Sim process) ---
    V7StressProfile(
        name="v7_clean_unfiltered",
        dimension="hydraulics",
        zh_label="干净基线(未限速原版液压)",
        description="Nominal 1600-rock held-out benchmark with original W3 unfiltered hydraulic commands.",
        requires_usd_scene_rebuild=False,
        smooth_hydraulics=False,
    ),
    V7StressProfile(
        name="v7_clean_smooth_hydraulics",
        dimension="hydraulics",
        zh_label="干净基线(W4平滑液压+Z-bar防后撒)",
        description="Nominal 1600-rock held-out benchmark with W4 120Hz smooth hydraulic ramps + Z-bar guard.",
        requires_usd_scene_rebuild=False,
        smooth_hydraulics=True,
    ),
    V7StressProfile(
        name="v7_latency_100ms",
        dimension="latency",
        zh_label="传输延迟-轻度(100ms)",
        description="1 tick (100 ms) camera + state observation delay @ 10 Hz under smooth hydraulics.",
        requires_usd_scene_rebuild=False,
        smooth_hydraulics=True,
        obs_delay_steps=1,
        action_delay_steps=0,
    ),
    V7StressProfile(
        name="v7_latency_200ms",
        dimension="latency",
        zh_label="传输延迟-重度(200ms)",
        description="1 tick (100 ms) obs delay + 1 tick (100 ms) action delay = 200 ms round-trip @ 10 Hz.",
        requires_usd_scene_rebuild=False,
        smooth_hydraulics=True,
        obs_delay_steps=1,
        action_delay_steps=1,
    ),
    V7StressProfile(
        name="v7_odom_slip_under",
        dimension="odom_slip",
        zh_label="里程打滑-低估(0.85x+随机漂移)",
        description="0.85x forward / 0.90x lateral odom scale + 3.5 cm XY noise + 0.025 rad yaw noise + random walk.",
        requires_usd_scene_rebuild=False,
        smooth_hydraulics=True,
        odom_dx_scale=0.85,
        odom_dy_scale=0.90,
        odom_xy_noise_std_m=0.035,
        odom_yaw_noise_std_rad=0.025,
        odom_xy_drift_std_m_per_step=0.008,
        odom_yaw_drift_std_rad_per_step=0.004,
    ),
    V7StressProfile(
        name="v7_odom_spin_over",
        dimension="odom_slip",
        zh_label="里程打滑-空转高估(1.18x+侧偏)",
        description="1.18x forward wheel-spin / 1.10x lateral scale + noise + 5 mm/step lateral drift bias.",
        requires_usd_scene_rebuild=False,
        smooth_hydraulics=True,
        odom_dx_scale=1.18,
        odom_dy_scale=1.10,
        odom_xy_noise_std_m=0.035,
        odom_yaw_noise_std_rad=0.025,
        odom_xy_drift_std_m_per_step=0.008,
        odom_dy_drift_bias_m_per_step=0.005,
        odom_yaw_drift_std_rad_per_step=0.004,
    ),
    # --- USD / Scene rebuild batch (one clean Isaac Sim process each) ---
    V7StressProfile(
        name="v7_lighting_dim_dusk",
        dimension="lighting_camera",
        zh_label="光照扰动-黄昏暗光逆侧光",
        description="Overcast dusk (dome 240) + low-angle opposite sun (key 900, az 220 deg, el 16 deg).",
        requires_usd_scene_rebuild=True,
        smooth_hydraulics=True,
        dome_intensity=240.0,
        dome_color=(0.56, 0.66, 0.84),
        key_intensity=900.0,
        key_color=(1.0, 0.76, 0.54),
        key_azimuth_deg=220.0,
        key_elevation_deg=16.0,
    ),
    V7StressProfile(
        name="v7_lighting_harsh_glare",
        dimension="lighting_camera",
        zh_label="光照扰动-正午强光高反差",
        description="Harsh midday sun (dome 1250, key 4800, az 45 deg, el 62 deg).",
        requires_usd_scene_rebuild=True,
        smooth_hydraulics=True,
        dome_intensity=1250.0,
        dome_color=(0.88, 0.92, 1.0),
        key_intensity=4800.0,
        key_color=(1.0, 0.98, 0.92),
        key_azimuth_deg=45.0,
        key_elevation_deg=62.0,
    ),
    V7StressProfile(
        name="v7_camera_pose_shift",
        dimension="lighting_camera",
        zh_label="相机安装偏移(±7cm+多轴偏转)",
        description="Cab-roof camera shifted (+7, +7, -7) cm and rotated (+2.0 roll, +3.0 pitch, -2.5 yaw) deg.",
        requires_usd_scene_rebuild=True,
        smooth_hydraulics=True,
        camera_pos_delta_m=(0.07, 0.07, -0.07),
        camera_rpy_delta_deg=(2.0, 3.0, -2.5),
    ),
    V7StressProfile(
        name="v7_physics_light_slippery",
        dimension="physics_pile",
        zh_label="物料物理-轻滑碎石(0.70x重/低摩擦)",
        description="0.70x rock mass (1.72 t total) + low friction (static 0.45, dynamic 0.35).",
        requires_usd_scene_rebuild=True,
        smooth_hydraulics=True,
        rock_mass_scale=0.70,
        gravel_static_friction=0.45,
        gravel_dynamic_friction=0.35,
    ),
    V7StressProfile(
        name="v7_physics_heavy_rough",
        dimension="physics_pile",
        zh_label="物料物理-重涩碎石(1.45x重/高摩擦)",
        description="1.45x rock mass (3.57 t total!) + high friction (static 1.05, dynamic 0.90).",
        requires_usd_scene_rebuild=True,
        smooth_hydraulics=True,
        rock_mass_scale=1.45,
        gravel_static_friction=1.05,
        gravel_dynamic_friction=0.90,
    ),
    V7StressProfile(
        name="v7_pile_xy_shift",
        dimension="physics_pile",
        zh_label="料堆整体偏移(前移30cm+左偏35cm)",
        description="Settled pile shifted (-0.30 m X, +0.35 m Y) inside concrete bay walls.",
        requires_usd_scene_rebuild=True,
        smooth_hydraulics=True,
        pile_xy_shift_m=(-0.30, 0.35),
    ),
    V7StressProfile(
        name="v7_density_2000_rocks",
        dimension="physics_pile",
        zh_label="零样本扩容(2,000颗/3.08吨)",
        description="2,000 fractured rocks (+25% volume & mass, 3.08 t) under W4 smooth hydraulics.",
        requires_usd_scene_rebuild=True,
        smooth_hydraulics=True,
        particles=2000,
    ),
)

V7_STRESS_PROFILES_BY_NAME: dict[str, V7StressProfile] = {p.name: p for p in V7_STRESS_PROFILES}


def get_v7_stress_profile(name: str) -> V7StressProfile:
    if name not in V7_STRESS_PROFILES_BY_NAME:
        raise KeyError(f"Unknown V7 stress profile {name!r}. Known: {', '.join(V7_STRESS_PROFILES_BY_NAME)}")
    return V7_STRESS_PROFILES_BY_NAME[name]


def v7_stress_suite_dict() -> dict[str, Any]:
    return {"schema": V7_STRESS_SCHEMA, "profiles": [asdict(p) for p in V7_STRESS_PROFILES]}


def v7_stress_suite_sha256() -> str:
    payload = json.dumps(
        v7_stress_suite_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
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


def euler_rpy_deg_to_quat_xyzw(roll_deg: float, pitch_deg: float, yaw_deg: float) -> tuple[float, float, float, float]:
    hr = 0.5 * math.radians(roll_deg)
    hp = 0.5 * math.radians(pitch_deg)
    hy = 0.5 * math.radians(yaw_deg)
    qr = (math.sin(hr), 0.0, 0.0, math.cos(hr))
    qp = (0.0, math.sin(hp), 0.0, math.cos(hp))
    qy = (0.0, 0.0, math.sin(hy), math.cos(hy))
    return _quat_mul_xyzw(_quat_mul_xyzw(qy, qp), qr)


def compose_v7_camera_quat_xyzw(
    base_xyzw: tuple[float, float, float, float],
    delta_rpy_deg: tuple[float, float, float],
) -> tuple[float, float, float, float]:
    return _quat_mul_xyzw(base_xyzw, euler_rpy_deg_to_quat_xyzw(*delta_rpy_deg))


def sun_quat_xyzw(azimuth_deg: float, elevation_deg: float) -> tuple[float, float, float, float]:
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
    xn = math.sqrt(xx * xx + xy * xy + xz * xz)
    x_axis = (xx / xn, xy / xn, xz / xn)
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
        return ((m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, 0.25 * s)
    idx = max(range(3), key=lambda i: m[i][i])
    if idx == 0:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        return (0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s)
    if idx == 1:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        return ((m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s)
    s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
    return ((m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s, (m[1][0] - m[0][1]) / s)


class V7DelayPipeline:
    """Deterministic FIFO obs & action delay pipeline for 10 Hz V7 stress testing."""

    def __init__(self, obs_delay_steps: int = 0, action_delay_steps: int = 0) -> None:
        if obs_delay_steps < 0 or action_delay_steps < 0:
            raise ValueError("Delay steps must be non-negative.")
        self.obs_delay_steps = int(obs_delay_steps)
        self.action_delay_steps = int(action_delay_steps)
        self._obs_q: deque[tuple[np.ndarray, np.ndarray]] = deque()
        self._act_q: deque[np.ndarray] = deque()
        self._hold_act: np.ndarray | None = None

    def reset(self, init_state: np.ndarray, init_rgb: np.ndarray, hold_action: np.ndarray) -> None:
        st = np.asarray(init_state, dtype=np.float32).copy()
        rg = np.asarray(init_rgb, dtype=np.uint8).copy()
        ha = np.asarray(hold_action, dtype=np.float32).copy()
        self._hold_act = ha
        self._obs_q = deque((st.copy(), rg.copy()) for _ in range(self.obs_delay_steps))
        self._act_q = deque(ha.copy() for _ in range(self.action_delay_steps))

    def step_obs(self, state_18: np.ndarray, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        st = np.asarray(state_18, dtype=np.float32).copy()
        rg = np.asarray(rgb, dtype=np.uint8).copy()
        if self.obs_delay_steps == 0:
            return st, rg
        if not self._obs_q:
            for _ in range(self.obs_delay_steps):
                self._obs_q.append((st.copy(), rg.copy()))
        self._obs_q.append((st, rg))
        return self._obs_q.popleft()

    def step_action(self, policy_act: np.ndarray) -> np.ndarray:
        ac = np.asarray(policy_act, dtype=np.float32).copy()
        if self.action_delay_steps == 0:
            return ac
        if not self._act_q:
            fill = self._hold_act if self._hold_act is not None else ac
            for _ in range(self.action_delay_steps):
                self._act_q.append(fill.copy())
        self._act_q.append(ac)
        return self._act_q.popleft()


class V7NoisyOdomPerturber:
    """Perturbs ONLY the 6 entry-local odometry channels [11:17] of V7's 18-D onboard state."""

    def __init__(self, profile: V7StressProfile) -> None:
        self.profile = profile
        self.reset(rng_seed=0)

    def reset(self, *, rng_seed: int) -> None:
        self._rng = np.random.default_rng(int(rng_seed))
        self._drift_dx = 0.0
        self._drift_dy = 0.0
        self._drift_yaw = 0.0
        self._obs_max_dx = 0.0
        self._obs_max_abs_dy = 0.0
        self.max_abs_dx_err_m = 0.0
        self.max_abs_dy_err_m = 0.0
        self.max_abs_yaw_err_rad = 0.0

    def perturb_state_18(self, clean_state_18: np.ndarray) -> np.ndarray:
        out = np.asarray(clean_state_18, dtype=np.float32).copy()
        if out.shape != (V7_VISION_STATE_DIM,):
            raise ValueError(f"Expected V7 state shape ({V7_VISION_STATE_DIM},), got {out.shape}.")
        p = self.profile
        if not p.has_odom_perturbation():
            return out

        true_dx = float(out[11]) * 8.0
        true_dy = float(out[12]) * 4.0
        true_yaw = math.atan2(float(out[13]), float(out[14]))

        if p.odom_xy_drift_std_m_per_step > 0.0:
            self._drift_dx += float(self._rng.normal(0.0, p.odom_xy_drift_std_m_per_step))
            self._drift_dy += float(self._rng.normal(0.0, p.odom_xy_drift_std_m_per_step))
        self._drift_dy += float(p.odom_dy_drift_bias_m_per_step)
        if p.odom_yaw_drift_std_rad_per_step > 0.0:
            self._drift_yaw += float(self._rng.normal(0.0, p.odom_yaw_drift_std_rad_per_step))

        nx = float(self._rng.normal(0.0, p.odom_xy_noise_std_m)) if p.odom_xy_noise_std_m > 0.0 else 0.0
        ny = float(self._rng.normal(0.0, p.odom_xy_noise_std_m)) if p.odom_xy_noise_std_m > 0.0 else 0.0
        nyaw = float(self._rng.normal(0.0, p.odom_yaw_noise_std_rad)) if p.odom_yaw_noise_std_rad > 0.0 else 0.0

        dx_obs = true_dx * float(p.odom_dx_scale) + self._drift_dx + nx
        dy_obs = true_dy * float(p.odom_dy_scale) + self._drift_dy + ny
        yaw_obs = true_yaw + self._drift_yaw + nyaw

        self._obs_max_dx = max(self._obs_max_dx, dx_obs)
        self._obs_max_abs_dy = max(self._obs_max_abs_dy, abs(dy_obs))
        self.max_abs_dx_err_m = max(self.max_abs_dx_err_m, abs(dx_obs - true_dx))
        self.max_abs_dy_err_m = max(self.max_abs_dy_err_m, abs(dy_obs - true_dy))
        self.max_abs_yaw_err_rad = max(self.max_abs_yaw_err_rad, abs(yaw_obs - true_yaw))

        out[11] = float(np.clip(dx_obs / 8.0, -2.0, 2.0))
        out[12] = float(np.clip(dy_obs / 4.0, -2.0, 2.0))
        out[13] = float(np.clip(math.sin(yaw_obs), -1.0, 1.0))
        out[14] = float(np.clip(math.cos(yaw_obs), -1.0, 1.0))
        out[15] = float(np.clip(self._obs_max_dx / 8.0, 0.0, 2.0))
        out[16] = float(np.clip(self._obs_max_abs_dy / 4.0, 0.0, 2.0))
        return out


def apply_v7_stress_profile_to_scene_cfg(scene_cfg: Any, profile: V7StressProfile) -> dict[str, Any]:
    """Apply lighting, camera pose, and gravel physics perturbations to a WideYardV7VisionSceneCfg."""
    applied: dict[str, Any] = {"profile": profile.name}

    if profile.dome_intensity is not None or profile.dome_color is not None:
        dome = deepcopy(scene_cfg.dome_light)
        if profile.dome_intensity is not None:
            dome.spawn.intensity = float(profile.dome_intensity)
        if profile.dome_color is not None:
            dome.spawn.color = tuple(float(c) for c in profile.dome_color)
        scene_cfg.dome_light = dome
        applied["dome_light"] = {"intensity": dome.spawn.intensity, "color": list(dome.spawn.color)}

    if (
        profile.key_intensity is not None
        or profile.key_color is not None
        or profile.key_azimuth_deg is not None
        or profile.key_elevation_deg is not None
    ):
        key = deepcopy(scene_cfg.key_light)
        if profile.key_intensity is not None:
            key.spawn.intensity = float(profile.key_intensity)
        if profile.key_color is not None:
            key.spawn.color = tuple(float(c) for c in profile.key_color)
        if profile.key_azimuth_deg is not None or profile.key_elevation_deg is not None:
            az = float(profile.key_azimuth_deg if profile.key_azimuth_deg is not None else V7_BASELINE_KEY_AZIMUTH_DEG)
            el = float(profile.key_elevation_deg if profile.key_elevation_deg is not None else V7_BASELINE_KEY_ELEVATION_DEG)
            key.init_state.rot = sun_quat_xyzw(az, el)
        scene_cfg.key_light = key
        applied["key_light"] = {
            "intensity": key.spawn.intensity,
            "color": list(key.spawn.color),
            "rot_xyzw": [round(float(v), 6) for v in key.init_state.rot],
        }

    if profile.camera_pos_delta_m is not None or profile.camera_rpy_delta_deg is not None:
        cam = deepcopy(scene_cfg.policy_camera)
        bx, by, bz = V7_CAMERA_MOUNT_POSITION_M
        if profile.camera_pos_delta_m is not None:
            dx, dy, dz = profile.camera_pos_delta_m
            cam.offset.pos = (bx + dx, by + dy, bz + dz)
        if profile.camera_rpy_delta_deg is not None:
            cam.offset.rot = compose_v7_camera_quat_xyzw(
                V7_CAMERA_MOUNT_QUAT_XYZW, profile.camera_rpy_delta_deg
            )
        scene_cfg.policy_camera = cam
        applied["policy_camera"] = {
            "pos": [round(float(v), 6) for v in cam.offset.pos],
            "rot_xyzw": [round(float(v), 6) for v in cam.offset.rot],
        }

    if profile.gravel_static_friction is not None or profile.gravel_dynamic_friction is not None:
        for rigid_cfg in scene_cfg.gravel.rigid_objects.values():
            rigid_cfg.spawn = deepcopy(rigid_cfg.spawn)
            mat = deepcopy(rigid_cfg.spawn.physics_material)
            if profile.gravel_static_friction is not None:
                mat.static_friction = float(profile.gravel_static_friction)
            if profile.gravel_dynamic_friction is not None:
                mat.dynamic_friction = float(profile.gravel_dynamic_friction)
            rigid_cfg.spawn.physics_material = mat
        applied["gravel_friction"] = {
            "static": profile.gravel_static_friction,
            "dynamic": profile.gravel_dynamic_friction,
        }

    if abs(profile.rock_mass_scale - 1.0) > 1e-6:
        applied["rock_mass_scale"] = float(profile.rock_mass_scale)
    if profile.pile_xy_shift_m != (0.0, 0.0):
        applied["pile_xy_shift_m"] = [float(profile.pile_xy_shift_m[0]), float(profile.pile_xy_shift_m[1])]

    return applied


__all__ = [
    "V7DelayPipeline",
    "V7NoisyOdomPerturber",
    "V7StressProfile",
    "V7_STRESS_PROFILES",
    "V7_STRESS_PROFILES_BY_NAME",
    "V7_STRESS_SCHEMA",
    "apply_v7_stress_profile_to_scene_cfg",
    "compose_v7_camera_quat_xyzw",
    "euler_rpy_deg_to_quat_xyzw",
    "get_v7_stress_profile",
    "sun_quat_xyzw",
    "v7_stress_suite_dict",
    "v7_stress_suite_sha256",
]
