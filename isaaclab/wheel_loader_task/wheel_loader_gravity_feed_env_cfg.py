"""Configuration for the V2 gravity-fed wheel-loader task."""

from __future__ import annotations

from isaaclab.utils import configclass

from .wheel_loader_gravity_feed_scene_cfg import GravityFeedLoadingBaySceneCfg
from .wheel_loader_mobile_scoop_env_cfg import WheelLoaderMobileScoopEnvCfg


@configclass
class WheelLoaderGravityFeedEnvCfg(WheelLoaderMobileScoopEnvCfg):
    """Scoop two cubes from a self-refilling bay, with one allowed retry."""

    episode_length_s = 20.0
    scene: GravityFeedLoadingBaySceneCfg = GravityFeedLoadingBaySceneCfg(
        num_envs=1,
        env_spacing=20.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )

    pile_xy_jitter = (0.01, 0.0)
    minimum_success_cubes = 2
    minimum_pickup_ready_cubes = 4
    success_height = 1.50
    success_hold_s = 0.40

    feed_ready_reward_scale = 0.20
    spill_penalty_scale = -0.04

    expert_settle_s = 3.20
    expert_feed_timeout_s = 4.20
    expert_approach_x = 0.70
    expert_approach_timeout_s = 3.00
    expert_curl_timeout_s = 3.40
    expert_load_check_s = 0.25
    expert_reverse_x = 0.20
    expert_reverse_timeout_s = 2.20
    expert_retry_approach_x = 0.74
    expert_retry_approach_timeout_s = 2.80
    expert_retry_curl_timeout_s = 3.20
    expert_retry_limit = 1
    expert_bucket_closed_rad = -0.30
    expert_boom_lifted_rad = 0.34


__all__ = ["WheelLoaderGravityFeedEnvCfg"]
