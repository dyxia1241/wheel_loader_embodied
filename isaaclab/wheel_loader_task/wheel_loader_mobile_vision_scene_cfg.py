"""Mobile scoop scene with one low-bandwidth cab-mounted RGB camera."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from .vision_contract import (
    POLICY_CAMERA_CLIPPING_RANGE_M,
    POLICY_CAMERA_FOCAL_LENGTH_MM,
    POLICY_CAMERA_HEIGHT,
    POLICY_CAMERA_HORIZONTAL_APERTURE_MM,
    POLICY_CAMERA_MOUNT_POSITION_M,
    POLICY_CAMERA_MOUNT_QUAT_XYZW,
    POLICY_CAMERA_UPDATE_PERIOD_S,
    POLICY_CAMERA_WIDTH,
)
from .wheel_loader_mobile_scene_cfg import MobileCubeScoopSceneCfg


@configclass
class MobileCubeScoopVisionSceneCfg(MobileCubeScoopSceneCfg):
    """Attach a single RGB policy camera to the loader base rigid body."""

    policy_camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/WheelLoader/Geometry/base_link/PolicyCamera",
        update_period=POLICY_CAMERA_UPDATE_PERIOD_S,
        height=POLICY_CAMERA_HEIGHT,
        width=POLICY_CAMERA_WIDTH,
        data_types=["rgb"],
        update_latest_camera_pose=True,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=POLICY_CAMERA_FOCAL_LENGTH_MM,
            focus_distance=8.0,
            horizontal_aperture=POLICY_CAMERA_HORIZONTAL_APERTURE_MM,
            clipping_range=POLICY_CAMERA_CLIPPING_RANGE_M,
        ),
        offset=CameraCfg.OffsetCfg(
            pos=POLICY_CAMERA_MOUNT_POSITION_M,
            rot=POLICY_CAMERA_MOUNT_QUAT_XYZW,
            convention="world",
        ),
    )


__all__ = ["MobileCubeScoopVisionSceneCfg"]
