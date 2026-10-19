"""Configuration for the camera-enabled mobile wheel-loader scoop task."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from isaaclab.utils import configclass

from .vision_contract import (
    POLICY_CAMERA_CHANNELS,
    POLICY_CAMERA_HEIGHT,
    POLICY_CAMERA_WIDTH,
)
from .wheel_loader_mobile_scoop_env_cfg import WheelLoaderMobileScoopEnvCfg
from .wheel_loader_mobile_vision_scene_cfg import MobileCubeScoopVisionSceneCfg


@configclass
class WheelLoaderMobileScoopVisionEnvCfg(WheelLoaderMobileScoopEnvCfg):
    """Keep the state task intact and add raw RGB under a structured policy input."""

    observation_space = spaces.Dict(
        {
            "state": spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(155,),
                dtype=np.float32,
            ),
            "rgb": spaces.Box(
                low=0,
                high=255,
                shape=(
                    POLICY_CAMERA_HEIGHT,
                    POLICY_CAMERA_WIDTH,
                    POLICY_CAMERA_CHANNELS,
                ),
                dtype=np.uint8,
            ),
        }
    )
    num_rerenders_on_reset = 1
    scene: MobileCubeScoopVisionSceneCfg = MobileCubeScoopVisionSceneCfg(
        num_envs=1,
        env_spacing=18.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )


__all__ = ["WheelLoaderMobileScoopVisionEnvCfg"]
