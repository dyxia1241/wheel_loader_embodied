"""Gravity-feed loading bay with one bounded loader-mounted RGB camera."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from .gravity_feed_vision_contract import (
    GRAVITY_FEED_CAMERA_CLIPPING_RANGE_M,
    GRAVITY_FEED_CAMERA_FOCAL_LENGTH_MM,
    GRAVITY_FEED_CAMERA_HEIGHT,
    GRAVITY_FEED_CAMERA_HORIZONTAL_APERTURE_MM,
    GRAVITY_FEED_CAMERA_MOUNT_POSITION_M,
    GRAVITY_FEED_CAMERA_MOUNT_QUAT_XYZW,
    GRAVITY_FEED_CAMERA_UPDATE_PERIOD_S,
    GRAVITY_FEED_CAMERA_WIDTH,
)
from .wheel_loader_gravity_feed_scene_cfg import GravityFeedLoadingBaySceneCfg


@configclass
class GravityFeedLoadingBayVisionSceneCfg(GravityFeedLoadingBaySceneCfg):
    policy_camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/WheelLoader/Geometry/base_link/GravityFeedPolicyCamera",
        update_period=GRAVITY_FEED_CAMERA_UPDATE_PERIOD_S,
        height=GRAVITY_FEED_CAMERA_HEIGHT,
        width=GRAVITY_FEED_CAMERA_WIDTH,
        data_types=["rgb"],
        update_latest_camera_pose=True,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=GRAVITY_FEED_CAMERA_FOCAL_LENGTH_MM,
            focus_distance=7.0,
            horizontal_aperture=GRAVITY_FEED_CAMERA_HORIZONTAL_APERTURE_MM,
            clipping_range=GRAVITY_FEED_CAMERA_CLIPPING_RANGE_M,
        ),
        offset=CameraCfg.OffsetCfg(
            pos=GRAVITY_FEED_CAMERA_MOUNT_POSITION_M,
            rot=GRAVITY_FEED_CAMERA_MOUNT_QUAT_XYZW,
            convention="world",
        ),
    )


__all__ = ["GravityFeedLoadingBayVisionSceneCfg"]
