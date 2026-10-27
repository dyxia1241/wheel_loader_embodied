"""Configuration for the V4 fixed-hopper loading task."""

from __future__ import annotations

from isaaclab.utils import configclass

from .hopper_layout import HOPPER_CENTER_XY
from .wheel_loader_gravity_feed_env_cfg import WheelLoaderGravityFeedEnvCfg
from .wheel_loader_hopper_scene_cfg import GravityFeedHopperSceneCfg


@configclass
class WheelLoaderHopperEnvCfg(WheelLoaderGravityFeedEnvCfg):
    """Scoop, execute one fixed V turn, and unload into a colliding hopper."""

    episode_length_s = 45.0
    action_space = 4
    observation_space = 156
    state_observation_dim = 156
    scene: GravityFeedHopperSceneCfg = GravityFeedHopperSceneCfg(
        num_envs=1,
        env_spacing=28.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )

    steering_target_range = (-0.48, 0.48)
    bucket_target_range = (-0.45, 0.75)
    hopper_center_xy = HOPPER_CENTER_XY

    minimum_delivered_cubes = 2
    delivery_hold_s = 0.60
    delivered_speed_max = 0.24
    delivered_center_height_max = 1.05
    hopper_reward_scale = 9.0
    clearance_penalty_scale = -0.8
    unsafe_clearance_penalty = -20.0
    lateral_drift_penalty_scale = 0.0

    expert_reverse_clear_x = -0.85
    expert_reverse_clear_timeout_s = 5.0
    expert_turn_timeout_s = 8.0
    expert_approach_timeout_s = 8.0
    expert_dump_timeout_s = 5.0
    expert_retreat_after_dump_s = 2.4
    expert_dump_boom_rad = 0.30
    expert_dump_bucket_rad = 0.75
    expert_action_delta_limits = (0.18, 0.035, 0.025, 0.028)


__all__ = ["WheelLoaderHopperEnvCfg"]
