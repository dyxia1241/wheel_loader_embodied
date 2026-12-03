"""Onboard front-facing RGB + 23-D proprioception wrapper for V6 TwoScoopTransferEnv.

Preserves the exact frozen V6 physics, 38-deg cheeked apron, and action ranges
(`boom_target_range = (-0.17, 0.65)`) while attaching one deployable loader-mounted
RGB camera (`240x320x3` uint8 at 30 Hz) for visual local scoop skill learning.
"""

from __future__ import annotations

from copy import deepcopy
import math

from gymnasium import spaces
import numpy as np
import torch
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from .two_scoop_transfer_env import TwoScoopTransferEnv
from .two_scoop_transfer_env_cfg import TwoScoopTransferEnvCfg, TwoScoopTransferSceneCfg
from .wheel_loader_hopper_vision_env import WheelLoaderHopperVisionEnv
from .wheel_loader_hopper_vision_scene_cfg import GravityFeedHopperVisionSceneCfg


TWO_SCOOP_VISION_TASK_ID = "Isaac-WheelLoader-TwoScoopTransfer-RGB-Direct-v0"
TWO_SCOOP_CAMERA_POSITION_M = (1.0, 0.0, 4.25)
# 32 deg downward pitch around local +Y (matches WholePileVisionEnv framing)
TWO_SCOOP_CAMERA_QUATERNION_XYZW = (
    0.0,
    math.sin(math.radians(16.0)),
    0.0,
    math.cos(math.radians(16.0)),
)


@configclass
class TwoScoopVisionSceneCfg(TwoScoopTransferSceneCfg):
    """V6 cheeked-apron scene + single loader-mounted forward policy camera."""

    policy_camera: CameraCfg = deepcopy(GravityFeedHopperVisionSceneCfg().policy_camera)
    policy_camera.prim_path = (
        "{ENV_REGEX_NS}/WheelLoader/Geometry/base_link/TwoScoopPolicyCamera"
    )
    policy_camera.update_period = 0.0
    policy_camera.offset.pos = TWO_SCOOP_CAMERA_POSITION_M
    policy_camera.offset.rot = TWO_SCOOP_CAMERA_QUATERNION_XYZW


@configclass
class TwoScoopVisionEnvCfg(TwoScoopTransferEnvCfg):
    """Frozen V6 two-scoop env cfg exposing ONLY 23-D proprioception + 240x320 RGB."""

    actor_proprio_dim = 23
    observation_space = spaces.Dict(
        {
            "state": spaces.Box(-np.inf, np.inf, shape=(23,), dtype=np.float32),
            "rgb": spaces.Box(0, 255, shape=(240, 320, 3), dtype=np.uint8),
        }
    )
    scene: TwoScoopVisionSceneCfg = TwoScoopVisionSceneCfg(
        num_envs=1,
        env_spacing=24.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )
    num_rerenders_on_reset = 1


class TwoScoopVisionEnv(TwoScoopTransferEnv):
    """Frozen V6 two-scoop transfer env with deployable onboard RGB camera."""

    cfg: TwoScoopVisionEnvCfg

    def __init__(self, cfg: TwoScoopVisionEnvCfg, **kwargs) -> None:
        super().__init__(cfg, **kwargs)
        self.policy_camera = self.scene["policy_camera"]
        self._last_camera_frame = torch.full(
            (self.num_envs,), -1, dtype=torch.long, device=self.device
        )
        self._camera_timestamp_s = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )

    _get_observations = WheelLoaderHopperVisionEnv._get_observations

    def sync_policy_camera(self, *, warmup_renders: int = 2) -> dict[str, dict[str, torch.Tensor]]:
        """Enable RTX rendering and flush fresh camera frames at scoop-skill entry."""
        self.render_enabled = True
        for _ in range(max(1, int(warmup_renders))):
            self.sim.render()
        self.policy_camera.update(dt=0.0, force_recompute=True)
        return self._get_observations()


__all__ = [
    "TWO_SCOOP_CAMERA_POSITION_M",
    "TWO_SCOOP_CAMERA_QUATERNION_XYZW",
    "TWO_SCOOP_VISION_TASK_ID",
    "TwoScoopVisionEnv",
    "TwoScoopVisionEnvCfg",
    "TwoScoopVisionSceneCfg",
]
