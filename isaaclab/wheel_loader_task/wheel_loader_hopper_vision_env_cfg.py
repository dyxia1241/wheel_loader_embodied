"""Camera-enabled configuration for the V4.1 fixed-hopper task."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from isaaclab.utils import configclass

from .hopper_vision_contract import (
    HOPPER_ACTOR_PROPRIO_DIM,
    HOPPER_CAMERA_CHANNELS,
    HOPPER_CAMERA_HEIGHT,
    HOPPER_CAMERA_WIDTH,
)
from .wheel_loader_hopper_env_cfg import WheelLoaderHopperEnvCfg
from .wheel_loader_hopper_vision_scene_cfg import GravityFeedHopperVisionSceneCfg


@configclass
class WheelLoaderHopperVisionEnvCfg(WheelLoaderHopperEnvCfg):
    """Expose deployable proprioception and RGB while retaining V4 diagnostics."""

    actor_proprio_dim = HOPPER_ACTOR_PROPRIO_DIM
    # The scripted expert is queried at the 15 Hz dataset rate and its command
    # is held for two 30 Hz control steps.  Doubling only its slew limit keeps
    # the physical target ranges unchanged while matching the 30 Hz baseline.
    expert_motion_scale = 2.0
    observation_space = spaces.Dict(
        {
            "state": spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(HOPPER_ACTOR_PROPRIO_DIM,),
                dtype=np.float32,
            ),
            "rgb": spaces.Box(
                low=0,
                high=255,
                shape=(
                    HOPPER_CAMERA_HEIGHT,
                    HOPPER_CAMERA_WIDTH,
                    HOPPER_CAMERA_CHANNELS,
                ),
                dtype=np.uint8,
            ),
        }
    )
    num_rerenders_on_reset = 1
    scene: GravityFeedHopperVisionSceneCfg = GravityFeedHopperVisionSceneCfg(
        num_envs=1,
        env_spacing=28.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )


__all__ = ["WheelLoaderHopperVisionEnvCfg"]
