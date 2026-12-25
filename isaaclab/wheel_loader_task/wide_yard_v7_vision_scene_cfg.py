"""Standalone V7 Wide-Yard Vision scene config adding a wide-angle cab-roof RGB camera.

Keeps WideYardV7SceneCfg (used by multi-env RL training) completely free of camera overhead,
and never modifies any frozen V6 files.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from .two_scoop_asset_paths import require_two_scoop_loader_asset
from .wheel_loader_granular_multicycle_scene_cfg import GRANULAR_WHEEL_LOADER_CFG
from .wide_yard_v7_assets import ensure_v7_quarry_loader_asset
from .wide_yard_v7_layout import LOADER_DEFAULT_SPAWN_POS, PileMode
from .wide_yard_v7_scene_cfg import (
    WideYardV7SceneCfg,
    build_gravel_collection_cfg,
)
from .wide_yard_v7_vision_contract import (
    V7_CAMERA_CLIPPING_RANGE_M,
    V7_CAMERA_FOCAL_LENGTH_MM,
    V7_CAMERA_HEIGHT,
    V7_CAMERA_HORIZONTAL_APERTURE_MM,
    V7_CAMERA_MOUNT_POSITION_M,
    V7_CAMERA_MOUNT_QUAT_XYZW,
    V7_CAMERA_UPDATE_PERIOD_S,
    V7_CAMERA_WIDTH,
    V7EntryLocalOdomTracker,
)
from .wide_yard_v7_obs import quat_rotate_inverse_torch, quat_to_yaw_torch


@configclass
class WideYardV7VisionSceneCfg(WideYardV7SceneCfg):
    """WideYardV7SceneCfg with one wide-angle cab-roof policy RGB camera on base_link."""

    policy_camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/WheelLoader/Geometry/base_link/WideYardV7PolicyCamera",
        update_period=V7_CAMERA_UPDATE_PERIOD_S,
        height=V7_CAMERA_HEIGHT,
        width=V7_CAMERA_WIDTH,
        data_types=["rgb"],
        update_latest_camera_pose=True,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=V7_CAMERA_FOCAL_LENGTH_MM,
            focus_distance=7.5,
            horizontal_aperture=V7_CAMERA_HORIZONTAL_APERTURE_MM,
            clipping_range=V7_CAMERA_CLIPPING_RANGE_M,
        ),
        offset=CameraCfg.OffsetCfg(
            pos=V7_CAMERA_MOUNT_POSITION_M,
            rot=V7_CAMERA_MOUNT_QUAT_XYZW,
            convention="world",
        ),
    )


def build_wide_yard_v7_vision_scene_cfg(
    *,
    num_envs: int = 1,
    particle_count: int = 1600,
    pile_mode: PileMode = "center_mound",
    seed: int = 42,
    env_spacing: float = 34.0,
    replicate_physics: bool = True,
    clone_in_fabric: bool = True,
    use_quarry_spill_guard_bucket: bool = False,
) -> WideYardV7VisionSceneCfg:
    """Build WideYardV7VisionSceneCfg matching V7 RL physics & hydraulic limits 1:1."""
    loader_usd = (
        ensure_v7_quarry_loader_asset()
        if use_quarry_spill_guard_bucket
        else require_two_scoop_loader_asset()
    )
    loader_cfg = deepcopy(GRANULAR_WHEEL_LOADER_CFG)
    loader_cfg.spawn.usd_path = str(loader_usd)
    loader_cfg.init_state.pos = LOADER_DEFAULT_SPAWN_POS
    loader_cfg.actuators["bucket"].joint_effort_limit = 160000.0
    loader_cfg.actuators["bucket"].joint_velocity_limit = 0.65
    loader_cfg.actuators["boom"].joint_effort_limit = 140000.0
    loader_cfg.actuators["boom"].joint_velocity_limit = 0.40

    cfg = WideYardV7VisionSceneCfg(
        num_envs=num_envs,
        env_spacing=env_spacing,
        replicate_physics=replicate_physics,
        clone_in_fabric=clone_in_fabric,
    )
    cfg.loader = loader_cfg
    cfg.gravel = build_gravel_collection_cfg(
        particle_count,
        pile_mode=pile_mode,
        seed=seed,
    )
    return cfg


def make_v7_policy_camera_cfg() -> CameraCfg:
    """Return a fresh wide-angle cab-roof CameraCfg for attaching to WideYardV7ScoopRLEnvCfg."""
    return deepcopy(WideYardV7VisionSceneCfg().policy_camera)


def make_v7_overview_camera_cfg(*, width: int = 1280, height: int = 720) -> CameraCfg:
    """Return the fixed wide-yard overview CameraCfg used for W2/W3 proof videos."""
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/OverviewCam",
        update_period=0.0,
        height=int(height),
        width=int(width),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=18.0,
            focus_distance=14.0,
            horizontal_aperture=24.0,
            clipping_range=(0.1, 100.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(-6.2, -5.8, 7.8),
            rot=(0.74, -0.30, 0.25, 0.55),
            convention="world",
        ),
    )


def _t(x) -> torch.Tensor:
    return x.torch if hasattr(x, "torch") else x


def extract_v7_onboard_state(
    env,
    odom_tracker: V7EntryLocalOdomTracker,
    *,
    env_index: int = 0,
    reset_odom: bool = False,
) -> np.ndarray:
    """Extract the strictly deployable 18-D onboard proprioception + entry-local odom vector.

    Reads ONLY onboard wheel-loader sensors (body IMU velocities, joint encoders, wheel
    encoders, entry-local pose deltas, and episode timer). Zero heightmap, zero rock
    coordinates, zero contained_mass_kg, zero global bay coordinates, zero prev_action.
    """
    env_origin = _t(env.scene.env_origins)[env_index]
    root_pos_local = _t(env.loader.data.root_pos_w)[env_index] - env_origin
    root_quat_wxyz = _t(env.loader.data.root_quat_w)[env_index : env_index + 1]
    root_lin_vel_w = _t(env.loader.data.root_lin_vel_w)[env_index : env_index + 1]
    root_ang_vel_w = _t(env.loader.data.root_ang_vel_w)[env_index : env_index + 1]

    lin_vel_b = quat_rotate_inverse_torch(root_quat_wxyz, root_lin_vel_w)[0]
    ang_vel_b = quat_rotate_inverse_torch(root_quat_wxyz, root_ang_vel_w)[0]
    yaw_rad = float(quat_to_yaw_torch(root_quat_wxyz)[0].item())

    root_xy = (float(root_pos_local[0].item()), float(root_pos_local[1].item()))
    if reset_odom:
        odom_tracker.reset(root_xy, yaw_rad)

    joint_pos = _t(env.loader.data.joint_pos)[env_index]
    joint_vel = _t(env.loader.data.joint_vel)[env_index]
    steer_pos = float(joint_pos[env.steering_joint_ids[0]].item())
    boom_pos = float(joint_pos[env.boom_joint_ids[0]].item())
    bucket_pos = float(joint_pos[env.bucket_joint_ids[0]].item())
    steer_vel = float(joint_vel[env.steering_joint_ids[0]].item())
    boom_vel = float(joint_vel[env.boom_joint_ids[0]].item())
    bucket_vel = float(joint_vel[env.bucket_joint_ids[0]].item())

    wheel_vels = _t(env.loader.data.joint_vel)[env_index : env_index + 1, env.wheel_joint_ids]
    left_vel = float(wheel_vels[:, env._left_wheel_cols].mean().item())
    right_vel = float(wheel_vels[:, env._right_wheel_cols].mean().item())
    wheel_vel_mean = 0.5 * (left_vel + right_vel)
    wheel_vel_diff = right_vel - left_vel

    elapsed_s = float(env.episode_length_buf[env_index].item()) * float(env.step_dt)

    return odom_tracker.build_state_18(
        root_xy=root_xy,
        root_yaw_rad=yaw_rad,
        lin_vel_b_xy=(float(lin_vel_b[0].item()), float(lin_vel_b[1].item())),
        ang_vel_bz=float(ang_vel_b[2].item()),
        steer_pos=steer_pos,
        boom_pos=boom_pos,
        bucket_pos=bucket_pos,
        steer_vel=steer_vel,
        boom_vel=boom_vel,
        bucket_vel=bucket_vel,
        wheel_vel_mean=wheel_vel_mean,
        wheel_vel_diff=wheel_vel_diff,
        elapsed_s=elapsed_s,
    )


def capture_v7_camera_rgb(
    env,
    *,
    camera_name: str = "policy_camera",
    env_index: int = 0,
    flush_frames: int = 0,
) -> np.ndarray:
    """Capture an RGB uint8 frame from a scene camera, optionally flushing RTX/DLSS history."""
    if flush_frames > 0:
        for _ in range(int(flush_frames)):
            env.sim.render()
    cam = env.scene[camera_name]
    cam.update(dt=0.0, force_recompute=True)
    out = cam.data.output["rgb"]
    tensor = _t(out)
    rgb = tensor[env_index, ..., :3].detach().cpu().numpy()
    if rgb.dtype != np.uint8:
        scale = 255.0 if float(np.nanmax(rgb)) <= 1.5 else 1.0
        rgb = np.clip(rgb * scale, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(rgb)


__all__ = [
    "WideYardV7VisionSceneCfg",
    "build_wide_yard_v7_vision_scene_cfg",
    "capture_v7_camera_rgb",
    "extract_v7_onboard_state",
    "make_v7_overview_camera_cfg",
    "make_v7_policy_camera_cfg",
]
