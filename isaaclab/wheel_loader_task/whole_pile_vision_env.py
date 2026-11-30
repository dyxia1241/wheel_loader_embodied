"""One loader-mounted RGB camera for the original granular transfer task."""

from copy import deepcopy

from gymnasium import spaces
import numpy as np
import torch
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from .wheel_loader_granular_multicycle_scene_cfg import GranularMultiCycleSceneCfg
from .wheel_loader_hopper_vision_env import WheelLoaderHopperVisionEnv
from .wheel_loader_hopper_vision_scene_cfg import GravityFeedHopperVisionSceneCfg
from .whole_pile_transfer_env import WholePileContinuation160EnvCfg, WholePileTransferEnv
from .whole_pile_vision_contract import CAMERA_POSITION_M, CAMERA_QUATERNION_XYZW


@configclass
class WholePileVisionSceneCfg(GranularMultiCycleSceneCfg):
    policy_camera: CameraCfg = deepcopy(GravityFeedHopperVisionSceneCfg().policy_camera)
    policy_camera.prim_path = "{ENV_REGEX_NS}/WheelLoader/Geometry/base_link/GranularPolicyCamera"
    # Lazy capture on each observation avoids float32 period comparisons at
    # long sensor uptimes. Observations are queried once per 30 Hz control tick.
    policy_camera.update_period = 0.0
    policy_camera.offset.pos = CAMERA_POSITION_M
    policy_camera.offset.rot = CAMERA_QUATERNION_XYZW


@configclass
class WholePileVisionEnvCfg(WholePileContinuation160EnvCfg):
    actor_proprio_dim = 23
    observation_space = spaces.Dict({
        "state": spaces.Box(-np.inf, np.inf, shape=(23,), dtype=np.float32),
        "rgb": spaces.Box(0, 255, shape=(240, 320, 3), dtype=np.uint8),
    })
    scene: WholePileVisionSceneCfg = WholePileVisionSceneCfg(
        num_envs=1, env_spacing=24.0, replicate_physics=True, clone_in_fabric=True
    )
    num_rerenders_on_reset = 1
    expert_later_retry_entry_offset_m = -0.20
    expert_stage_later_load = True
    expert_lift_before_curl = True
    expert_later_cleanup_scoops = True
    expert_seam_roll_third_scoop = True
    expert_seam_roll_fourth_scoop = True
    expert_pile_selected_cut = True


class WholePileVisionEnv(WholePileTransferEnv):
    cfg: WholePileVisionEnvCfg

    def __init__(self, cfg: WholePileVisionEnvCfg, **kwargs):
        super().__init__(cfg, **kwargs)
        self.policy_camera = self.scene["policy_camera"]
        self._last_camera_frame = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self._camera_timestamp_s = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

    # Both tasks share the same robot-only diagnostic prefix and camera API.
    _get_observations = WheelLoaderHopperVisionEnv._get_observations
