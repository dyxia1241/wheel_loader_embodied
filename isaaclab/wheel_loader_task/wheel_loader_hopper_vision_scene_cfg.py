"""V4 hopper scene with one low-bandwidth loader-mounted RGB camera."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from .hopper_vision_contract import (
    HOPPER_CAMERA_CLIPPING_RANGE_M,
    HOPPER_CAMERA_FOCAL_LENGTH_MM,
    HOPPER_CAMERA_HEIGHT,
    HOPPER_CAMERA_HORIZONTAL_APERTURE_MM,
    HOPPER_CAMERA_MOUNT_POSITION_M,
    HOPPER_CAMERA_MOUNT_QUAT_XYZW,
    HOPPER_CAMERA_UPDATE_PERIOD_S,
    HOPPER_CAMERA_WIDTH,
)
from .wheel_loader_hopper_scene_cfg import GravityFeedHopperSceneCfg


@configclass
class GravityFeedHopperVisionSceneCfg(GravityFeedHopperSceneCfg):
    """Attach exactly one forward policy camera to the loader base body."""

    policy_camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/WheelLoader/Geometry/base_link/HopperPolicyCamera",
        update_period=HOPPER_CAMERA_UPDATE_PERIOD_S,
        height=HOPPER_CAMERA_HEIGHT,
        width=HOPPER_CAMERA_WIDTH,
        data_types=["rgb"],
        update_latest_camera_pose=True,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=HOPPER_CAMERA_FOCAL_LENGTH_MM,
            focus_distance=10.0,
            horizontal_aperture=HOPPER_CAMERA_HORIZONTAL_APERTURE_MM,
            clipping_range=HOPPER_CAMERA_CLIPPING_RANGE_M,
        ),
        offset=CameraCfg.OffsetCfg(
            pos=HOPPER_CAMERA_MOUNT_POSITION_M,
            rot=HOPPER_CAMERA_MOUNT_QUAT_XYZW,
            convention="world",
        ),
    )


__all__ = ["GravityFeedHopperVisionSceneCfg"]
