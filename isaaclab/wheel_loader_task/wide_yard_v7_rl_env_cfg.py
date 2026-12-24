"""DirectRLEnv configuration for V7 Wide-Yard 4-DoF Pile-Adaptive Scooping RL Teacher.

Completely standalone from frozen V6 two_scoop_v6 tasks:
- Full 4-DoF articulated control (wheel drive, full +/-0.48 rad steering, boom, bucket)
- Particle-count-agnostic 275-D 2D heightmap + density privileged observation
- Pre-locked 6-mode pile distribution & objective success criteria
"""

from __future__ import annotations

from isaaclab.envs import DirectRLEnvCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from .wide_yard_v7_layout import ALL_PILE_MODES, PileMode
from .wide_yard_v7_obs import V7_PRIVILEGED_OBS_DIM
from .wide_yard_v7_scene_cfg import (
    WideYardV7SceneCfg,
    build_wide_yard_v7_scene_cfg,
    make_v7_sim_cfg,
)

WIDE_YARD_V7_RL_TASK_ID = "WheelLoader-WideYardV7ScoopRL-Direct-v0"


@configclass
class WideYardV7RLEnvCfg(DirectRLEnvCfg):
    """Standalone 4-DoF pile-adaptive scooping RL environment config."""

    seed: int = 42
    decimation: int = 12  # 120 Hz physics -> 10.0 Hz policy control
    episode_length_s: float = 22.0  # 220 policy steps
    is_finite_horizon: bool = True
    action_space: int = 4
    observation_space: int = V7_PRIVILEGED_OBS_DIM
    state_space: int = 0
    ui_window_class_type = None

    sim: SimulationCfg = make_v7_sim_cfg(dt=1.0 / 120.0, render_interval=12, device="cuda:0")
    scene: WideYardV7SceneCfg = build_wide_yard_v7_scene_cfg(
        num_envs=1,
        particle_count=1600,
        pile_mode="center_mound",
        seed=42,
        env_spacing=34.0,
    )

    # Particle inventory and initial GPU bank settling.
    particle_count: int = 1600
    bank_settle_policy_steps: int = 25  # 2.5 s settle once at startup
    fixed_pile_mode: str | None = None  # None -> stratified across all 6 modes
    pile_modes: tuple[PileMode, ...] = ALL_PILE_MODES
    enable_y_flip_augmentation: bool = True
    pile_reset_xy_jitter: tuple[float, float] = (0.18, 0.22)

    # Optional V7 W4 multi-scoop & robustness training toggles (all False by default so W2 is unchanged!).
    enable_smooth_hydraulics: bool = False
    enable_residual_depletion_dr: bool = False
    enable_physics_dr: bool = False
    residual_depletion_prob: float = 0.50
    residual_min_success_mass_kg: float = 250.0

    # Loader joint / body names.
    wheel_joint_pattern: str = ".*_wheel_joint"
    steering_joint_name: str = "articulation_joint"
    boom_joint_name: str = "boom_lift_joint"
    bucket_joint_name: str = "bucket_tilt_joint"
    bucket_body_name: str = "bucket_link"
    front_body_name: str = "front_chassis_link"

    # Full 4-DoF action envelope (NO V6 narrow-channel steering clamp!).
    wheel_target_range: tuple[float, float] = (-3.20, 3.60)
    steering_target_range: tuple[float, float] = (-0.48, 0.48)
    boom_target_range: tuple[float, float] = (-0.17, 0.46)
    bucket_target_range: tuple[float, float] = (-0.88, 0.60)
    wheel_differential_gain: float = 0.35

    # Open workpad spawn distribution giving ~6.0-7.5 m of S-curve approach room
    # in front of the 8.40 m wide quarry bay (bay front at x = 5.40 m).
    loader_spawn_x_range: tuple[float, float] = (-3.50, -2.70)
    loader_spawn_y_range: tuple[float, float] = (-0.55, 0.55)
    loader_spawn_yaw_range: tuple[float, float] = (-0.12, 0.12)
    loader_spawn_z: float = 0.82
    eval_deterministic_reset: bool = False  # True -> fixed clean apron pose (-3.1, 0, 0)

    # ------------------------------------------------------------------
    # Pre-locked V7 W2 Evaluation & Acceptance Criteria (DO NOT EDIT POST-HOC)
    # ------------------------------------------------------------------
    min_success_mass_kg: float = 320.0  # >~205 rocks cleanly retained & lifted
    target_fill_mass_kg: float = 780.0  # continuous fill incentive up to brim
    success_min_boom_rad: float = 0.26
    success_max_bucket_rad: float = -0.58
    success_max_root_x: float = 3.00  # backed cleanly clear of pile face
    success_hold_s: float = 0.60  # 6 continuous steps at 10 Hz

    # Safety thresholds.
    wall_warn_clearance_m: float = 0.14
    wall_hard_clearance_m: float = -0.04
    min_upright_z: float = 0.78
    yard_x_bounds: tuple[float, float] = (-9.0, 12.2)
    yard_abs_y_max: float = 7.8

    # ------------------------------------------------------------------
    # 4-Stage Physical Reward Weights (ZERO center-line steering bias!)
    # ------------------------------------------------------------------
    rew_approach_progress: float = 3.5  # per meter closer to nearest dense pile cell
    rew_blade_ready_bonus: float = 0.08  # low cutting blade while approaching
    rew_fill_hwm_per_100kg: float = 18.0  # new high-water-mark mass gain (up to 780 kg)
    rew_carry_retention_step: float = 0.0  # do NOT reward sitting uncurled inside the pile
    rew_spill_per_100kg: float = -8.0  # penalize losing useful (<550 kg) load after curling
    rew_curl_progress: float = 40.0  # progress curling bucket to <= -0.75 rad once filled
    rew_lift_progress: float = 45.0  # progress lifting boom to >= +0.36 rad once curled
    rew_retract_progress: float = 16.0  # per meter backing out to root_x <= 2.6 m once filled+curled
    rew_post_fill_pose_step: float = 0.35  # step shaping toward curled+lifted+retracted hold pose
    rew_post_fill_ram_penalty: float = -0.40  # V6-style discipline: stop ramming forward/flat once full
    rew_hold_step_bonus: float = 5.0  # per consecutive step satisfying full hold gate
    rew_success_base: float = 120.0  # terminal bonus on clean hold completion
    rew_success_per_100kg: float = 30.0  # extra terminal bonus proportional to retained mass
    rew_success_time_bonus: float = 25.0  # bonus for faster clean cycle
    rew_wall_proximity_penalty: float = -1.5  # soft penalty when bucket within 14 cm of concrete wall
    rew_action_rate_penalty: float = -0.06  # smooth human-like operator commands
    rew_step_cost: float = -0.08  # discourage stalling in the pile after filling
    rew_unsafe_termination: float = -60.0  # flip / OOB / NaN termination


def make_wide_yard_v7_rl_env_cfg(
    *,
    num_envs: int = 32,
    particle_count: int = 1600,
    seed: int = 42,
    device: str = "cuda:0",
    fixed_pile_mode: PileMode | None = None,
    eval_deterministic_reset: bool = False,
    enable_y_flip_augmentation: bool = True,
    enable_smooth_hydraulics: bool = False,
    enable_residual_depletion_dr: bool = False,
    enable_physics_dr: bool = False,
    wall_penalty_scale: float = 1.0,
) -> WideYardV7RLEnvCfg:
    """Factory that builds a consistent WideYardV7RLEnvCfg for training or evaluation."""
    cfg = WideYardV7RLEnvCfg()
    cfg.seed = int(seed)
    cfg.particle_count = int(particle_count)
    cfg.fixed_pile_mode = fixed_pile_mode
    cfg.eval_deterministic_reset = bool(eval_deterministic_reset)
    cfg.enable_y_flip_augmentation = bool(enable_y_flip_augmentation)
    cfg.enable_smooth_hydraulics = bool(enable_smooth_hydraulics)
    cfg.enable_residual_depletion_dr = bool(enable_residual_depletion_dr)
    cfg.enable_physics_dr = bool(enable_physics_dr)
    if float(wall_penalty_scale) != 1.0:
        cfg.rew_wall_proximity_penalty = float(cfg.rew_wall_proximity_penalty) * float(wall_penalty_scale)
        cfg.wall_warn_clearance_m = 0.20
    if cfg.enable_smooth_hydraulics:
        cfg.pile_reset_xy_jitter = (0.30, 0.35)
    high_budget = (int(num_envs) * int(particle_count)) >= 12000
    cfg.sim = make_v7_sim_cfg(
        dt=1.0 / 120.0,
        render_interval=cfg.decimation,
        device=device,
        high_particle_budget=high_budget,
    )
    init_mode: PileMode = fixed_pile_mode if fixed_pile_mode is not None else "center_mound"
    cfg.scene = build_wide_yard_v7_scene_cfg(
        num_envs=int(num_envs),
        particle_count=int(particle_count),
        pile_mode=init_mode,
        seed=int(seed),
        env_spacing=34.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )
    return cfg


__all__ = [
    "WIDE_YARD_V7_RL_TASK_ID",
    "WideYardV7RLEnvCfg",
    "make_wide_yard_v7_rl_env_cfg",
]
