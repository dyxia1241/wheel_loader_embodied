"""Camera-enabled configuration for the V2 gravity-feed task."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from isaaclab.utils import configclass

from .gravity_feed_vision_contract import (
    GRAVITY_FEED_ACTOR_PROPRIO_DIM,
    GRAVITY_FEED_CAMERA_CHANNELS,
    GRAVITY_FEED_CAMERA_HEIGHT,
    GRAVITY_FEED_CAMERA_WIDTH,
)
from .wheel_loader_gravity_feed_env_cfg import WheelLoaderGravityFeedEnvCfg
from .wheel_loader_gravity_feed_vision_scene_cfg import (
    GravityFeedLoadingBayVisionSceneCfg,
)


@configclass
class WheelLoaderGravityFeedVisionEnvCfg(WheelLoaderGravityFeedEnvCfg):
    actor_proprio_dim = GRAVITY_FEED_ACTOR_PROPRIO_DIM
    observation_space = spaces.Dict(
        {
            "state": spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(GRAVITY_FEED_ACTOR_PROPRIO_DIM,),
                dtype=np.float32,
            ),
            "rgb": spaces.Box(
                low=0,
                high=255,
                shape=(
                    GRAVITY_FEED_CAMERA_HEIGHT,
                    GRAVITY_FEED_CAMERA_WIDTH,
                    GRAVITY_FEED_CAMERA_CHANNELS,
                ),
                dtype=np.uint8,
            ),
        }
    )
    num_rerenders_on_reset = 1
    scene: GravityFeedLoadingBayVisionSceneCfg = GravityFeedLoadingBayVisionSceneCfg(
        num_envs=1,
        env_spacing=20.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )


__all__ = ["WheelLoaderGravityFeedVisionEnvCfg"]
