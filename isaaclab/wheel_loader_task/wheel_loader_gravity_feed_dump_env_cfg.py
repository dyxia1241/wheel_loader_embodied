"""Configuration for the minimal V3 scoop-and-unload task."""

from __future__ import annotations

from isaaclab.utils import configclass

from .wheel_loader_gravity_feed_dump_scene_cfg import GravityFeedDumpSceneCfg
from .wheel_loader_gravity_feed_env_cfg import WheelLoaderGravityFeedEnvCfg


@configclass
class WheelLoaderGravityFeedDumpEnvCfg(WheelLoaderGravityFeedEnvCfg):
    """Scoop two cubes, reverse in a straight line, and unload onto a fixed pad."""

    episode_length_s = 30.0
    scene: GravityFeedDumpSceneCfg = GravityFeedDumpSceneCfg(
        num_envs=1,
        env_spacing=20.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )

    minimum_delivered_cubes = 2
    delivery_hold_s = 0.60
    delivered_speed_max = 0.22
    delivery_reward_scale = 8.0
    bucket_target_range = (-0.45, 0.75)

    # A straight reverse is enough to align the raised bucket over the pad.
    # Steering remains locked and the action space therefore stays 3-D.
    expert_dump_root_x = -1.45
    expert_dump_reverse_timeout_s = 5.0
    expert_dump_boom_rad = 0.30
    expert_dump_bucket_rad = 0.75
    expert_dump_timeout_s = 5.0


__all__ = ["WheelLoaderGravityFeedDumpEnvCfg"]
