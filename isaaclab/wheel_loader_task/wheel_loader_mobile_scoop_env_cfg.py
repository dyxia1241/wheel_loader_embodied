"""Configuration for the mobile wheel-loader pile-scooping task."""

from __future__ import annotations

from isaaclab.envs import DirectRLEnvCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from .wheel_loader_mobile_scene_cfg import MobileCubeScoopSceneCfg, PILE_CUBE_LEVELS


@configclass
class WheelLoaderMobileScoopEnvCfg(DirectRLEnvCfg):
    """Drive into a ground pile, retain at least one cube, and lift it."""

    seed = 42
    decimation = 4
    episode_length_s = 12.0
    is_finite_horizon = True
    action_space = 3
    observation_space = 155
    state_observation_dim = 155
    state_space = 0
    ui_window_class_type = None

    sim: SimulationCfg = SimulationCfg(dt=1.0 / 120.0, render_interval=decimation)
    scene: MobileCubeScoopSceneCfg = MobileCubeScoopSceneCfg(
        num_envs=1,
        env_spacing=18.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )

    wheel_joint_pattern = ".*_wheel_joint"
    steering_joint_name = "articulation_joint"
    boom_joint_name = "boom_lift_joint"
    bucket_joint_name = "bucket_tilt_joint"
    bucket_body_name = "bucket_link"

    wheel_target_range = (-1.05, 1.05)
    boom_target_range = (-0.17, 0.45)
    bucket_target_range = (-0.45, 0.58)
    # Keep the first formal smoke near the validated contact geometry. Wider
    # lateral/domain randomization belongs behind a separate quality gate.
    pile_xy_jitter = (0.005, 0.0)
    # Explicit per-process overrides used by the versioned LeRobot pilot plan.
    # Defaults preserve the validated smoke task exactly.
    pile_xy_offset = (0.0, 0.0)
    pile_layer_xy_offsets = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0))
    payload_levels = PILE_CUBE_LEVELS
    initial_boom_offset_rad = 0.0
    initial_bucket_offset_rad = 0.0
    expert_motion_scale = 1.0

    # The first mobile task formalizes "scoop at least part of the pile". A
    # later robustness gate can raise this to a multi-cube throughput target.
    minimum_success_cubes = 1
    success_height = 1.50
    success_hold_s = 0.40
    bucket_local_x_range = (-0.12, 1.65)
    bucket_local_abs_y_max = 0.92
    bucket_local_z_range = (-0.62, 0.52)

    approach_reward_scale = 0.5
    containment_reward_scale = 3.0
    lift_reward_scale = 7.0
    success_reward = 30.0
    action_rate_penalty_scale = -0.015
    lateral_drift_penalty_scale = -0.05
    invalid_state_penalty = -10.0

    expert_settle_s = 0.90
    expert_approach_x = 0.68
    expert_approach_timeout_s = 3.20
    expert_curl_timeout_s = 3.30
    expert_bucket_closed_rad = -0.30
    expert_boom_lifted_rad = 0.34
    expert_action_delta_limits = (0.18, 0.025, 0.028)
