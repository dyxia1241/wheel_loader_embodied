"""Shared privileged-state observation and entry-odometry utilities for Stage-1 RL.

Used identically by both:
1. ``TwoScoopLocalRLEnv`` (multi-env GPU PPO training without cameras), and
2. ``eval_two_scoop_local_rl.py`` (closed-loop rollout inside the frozen
   ``TwoScoopTransferEnv`` + ``FixedTransferPlanner`` via ``LearnedScoopSkillAdapter``).
"""

from __future__ import annotations

import math
from typing import Any

import torch
from isaaclab.utils.math import quat_apply

from .gravity_feed_layout import FEED_ZONE_X_RANGE, PICKUP_ZONE_X_RANGE
from .transfer_apron_layout import (
    CHEEK_CHANNEL_WIDTH_M,
    CHEEK_OUTER_WIDTH_M,
    CHEEK_SIDE_PITCH_DEG,
    CHEEK_START_X_M,
    STEEPER_SURFACE_SEGMENTS,
)
from .two_scoop_transfer_contract import PARTICLE_COUNT

# Front lower cutting edge of the V5/V6 bucket blade in bucket-link local frame
# (exact same constants as ``single_scoop_controller.py``).
_PLATE_ANGLE = 0.55
_COS_PLATE = math.cos(_PLATE_ANGLE)
_SIN_PLATE = math.sin(_PLATE_ANGLE)
BUCKET_LIP_LOCAL_XYZ = (
    1.86 + 0.40 * _COS_PLATE + 0.04 * _SIN_PLATE,
    0.0,
    -0.23 + 0.40 * _SIN_PLATE - 0.04 * _COS_PLATE,
)
BUCKET_BLADE_POINTS_LOCAL = (
    (BUCKET_LIP_LOCAL_XYZ[0], -1.40, BUCKET_LIP_LOCAL_XYZ[2]),
    BUCKET_LIP_LOCAL_XYZ,
    (BUCKET_LIP_LOCAL_XYZ[0], 1.40, BUCKET_LIP_LOCAL_XYZ[2]),
)
_TAN_CHEEK_PITCH = math.tan(math.radians(CHEEK_SIDE_PITCH_DEG))

# Exact observation layout (42-D, all bounded & scale-normalized):
#   [0:19]  deployable robot proprioception (exact raw_state[:, 3:22])
#   [19:23] deployable entry-relative local odometry (dx/4, dy/1, sin(dyaw), max_dx/4)
#   [23:27] previous 4-D normalized action
#   [27:42] 15-D privileged pile, bucket, lift-progress, and tire-clearance features
PROPRIO_DIM = 19
ENTRY_ODOM_DIM = 4
ACTION_DIM = 4
PRIVILEGED_SUMMARY_DIM = 15
PRIVILEGED_OBS_DIM = PROPRIO_DIM + ENTRY_ODOM_DIM + ACTION_DIM + PRIVILEGED_SUMMARY_DIM

# Frozen LearnedScoopSkillAdapter lift-verification threshold (rad).
HANDOFF_BOOM_RAD = 0.28
ENTRY_BOOM_REF_RAD = -0.12


def front_heading_yaw_from_quat(front_quat: torch.Tensor) -> torch.Tensor:
    """Compute world-frame front-chassis yaw (rad) from xyzw quaternion ``[B, 4]``."""
    x_unit = torch.zeros((front_quat.shape[0], 3), device=front_quat.device, dtype=front_quat.dtype)
    x_unit[:, 0] = 1.0
    front_axis = quat_apply(front_quat, x_unit)
    return torch.atan2(front_axis[:, 1], front_axis[:, 0])


class VectorizedEntryOdometry:
    """Batched entry-relative odometry matching ``EntryLocalOdometryTracker``."""

    def __init__(self, num_envs: int, device: torch.device | str) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.origin_xy = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
        self.origin_yaw = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self.max_dx = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)

    def reset(
        self,
        env_ids: torch.Tensor | None,
        root_xy_local: torch.Tensor,
        front_yaw_rad: torch.Tensor,
    ) -> None:
        """Latch entry pose for ``env_ids`` (or all envs when ``None``)."""
        if env_ids is None:
            self.origin_xy.copy_(root_xy_local)
            self.origin_yaw.copy_(front_yaw_rad)
            self.max_dx.zero_()
            return
        self.origin_xy[env_ids] = root_xy_local[env_ids]
        self.origin_yaw[env_ids] = front_yaw_rad[env_ids]
        self.max_dx[env_ids] = 0.0

    def update_and_encode(
        self,
        root_xy_local: torch.Tensor,
        front_yaw_rad: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(odom_4d, dx_m, dy_m, max_dx_m)`` in entry-local frame."""
        wx = root_xy_local[:, 0] - self.origin_xy[:, 0]
        wy = root_xy_local[:, 1] - self.origin_xy[:, 1]
        c = torch.cos(self.origin_yaw)
        s = torch.sin(self.origin_yaw)
        dx = c * wx + s * wy
        dy = -s * wx + c * wy
        dyaw = torch.atan2(
            torch.sin(front_yaw_rad - self.origin_yaw),
            torch.cos(front_yaw_rad - self.origin_yaw),
        )
        self.max_dx[:] = torch.maximum(self.max_dx, dx)
        odom = torch.stack(
            (
                torch.clamp(dx / 4.0, -1.5, 2.0),
                torch.clamp(dy / 1.0, -2.5, 2.5),
                torch.sin(dyaw),
                torch.clamp(self.max_dx / 4.0, 0.0, 2.0),
            ),
            dim=-1,
        )
        return odom, dx, dy, self.max_dx


def compute_bucket_lip_local(task: Any) -> torch.Tensor:
    """Return bucket cutting-lip position ``[B, 3]`` in env-local coordinates."""
    data = task.loader.data
    bucket_pos_local = (
        data.body_pos_w.torch[:, task.bucket_body_id] - task.scene.env_origins
    )
    bucket_quat = data.body_quat_w.torch[:, task.bucket_body_id]
    lip_offset = torch.tensor(
        BUCKET_LIP_LOCAL_XYZ, dtype=bucket_pos_local.dtype, device=bucket_pos_local.device
    ).unsqueeze(0).expand(bucket_pos_local.shape[0], -1)
    return bucket_pos_local + quat_apply(bucket_quat, lip_offset)


def apron_support_height_torch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Vectorized exact top-surface height of the frozen V6 4/14/24 deg cheeked apron."""
    z = torch.zeros_like(x)
    abs_y = torch.abs(y)
    in_corridor = abs_y <= (CHEEK_OUTER_WIDTH_M / 2.0)
    in_x_span = torch.zeros_like(in_corridor)
    for (x0, z0), (x1, z1) in STEEPER_SURFACE_SEGMENTS:
        seg_mask = (x >= x0) & (x <= x1) & in_corridor
        seg_z = z0 + (z1 - z0) * ((x - x0) / (x1 - x0))
        z = torch.where(seg_mask, seg_z, z)
        in_x_span = in_x_span | seg_mask
    lateral = torch.clamp(abs_y - (CHEEK_CHANNEL_WIDTH_M / 2.0), min=0.0)
    cheek_rise = torch.where(
        in_x_span & (x >= CHEEK_START_X_M),
        _TAN_CHEEK_PITCH * lateral,
        torch.zeros_like(z),
    )
    return z + cheek_rise


def compute_bucket_blade_clearance_m(task: Any) -> torch.Tensor:
    """Return minimum vertical clearance ``[B]`` across left/center/right cutting edge."""
    data = task.loader.data
    bucket_pos_local = (
        data.body_pos_w.torch[:, task.bucket_body_id] - task.scene.env_origins
    )
    bucket_quat = data.body_quat_w.torch[:, task.bucket_body_id]
    pts_local = torch.tensor(
        BUCKET_BLADE_POINTS_LOCAL,
        dtype=bucket_pos_local.dtype,
        device=bucket_pos_local.device,
    )  # [3, 3]
    b = bucket_pos_local.shape[0]
    quat_exp = bucket_quat.unsqueeze(1).expand(b, 3, 4).reshape(b * 3, 4)
    pts_exp = pts_local.unsqueeze(0).expand(b, 3, 3).reshape(b * 3, 3)
    blade_world = bucket_pos_local.unsqueeze(1) + quat_apply(quat_exp, pts_exp).reshape(b, 3, 3)
    support_z = apron_support_height_torch(blade_world[..., 0], blade_world[..., 1])
    return (blade_world[..., 2] - support_z).amin(dim=-1)


def compute_current_wheel_material_clearance(task: Any) -> torch.Tensor:
    """Return instantaneous minimum tire-to-particle clearance ``[B]`` in meters.

    Uses the exact finite-cylinder clearance formula from
    ``WheelLoaderGranularMultiCycleEnv._compute_wheel_material_state``.
    """
    wheel_centers = task.loader.data.body_pos_w.torch[:, task.wheel_body_ids]
    cube_positions = task.cubes.data.body_pos_w.torch
    delta = cube_positions.unsqueeze(2) - wheel_centers.unsqueeze(1)
    radial_xz = torch.linalg.vector_norm(delta[..., (0, 2)], dim=-1)
    particle_half = float(task.cfg.particle_collision_half_extent_m)
    radial_clearance = radial_xz - (
        float(task.cfg.wheel_radius_m) + (2.0**0.5) * particle_half
    )
    lateral_clearance = torch.abs(delta[..., 1]) - (
        float(task.cfg.wheel_collision_half_width_m) + particle_half
    )
    pair_clearance = torch.maximum(radial_clearance, lateral_clearance)
    # Ignore already-credited hopper deliveries when measuring approach clearance.
    if hasattr(task, "_credited_delivery"):
        ignore = task._credited_delivery.unsqueeze(-1)
        pair_clearance = torch.where(ignore, torch.full_like(pair_clearance, 10.0), pair_clearance)
    return pair_clearance.amin(dim=(1, 2))


def compute_active_pile_stats(
    cube_local: torch.Tensor,
    contained_mask: torch.Tensor,
    credited_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute permutation-invariant active source-pile geometry ``[B]``."""
    active = (
        (cube_local[..., 0] >= PICKUP_ZONE_X_RANGE[0] - 0.45)
        & (cube_local[..., 0] <= FEED_ZONE_X_RANGE[1] + 0.55)
        & (torch.abs(cube_local[..., 1]) <= 2.15)
        & (cube_local[..., 2] >= -0.05)
        & (cube_local[..., 2] <= 3.0)
        & (~contained_mask)
        & (~credited_mask)
    )
    active_f = active.float()
    count = active_f.sum(dim=-1)
    denom = count.clamp_min(1.0)
    has_pile = count > 0.5

    x = cube_local[..., 0]
    y = cube_local[..., 1]
    z = cube_local[..., 2]

    # 5th-percentile-like robust front x using sorted active x values.
    x_for_sort = torch.where(active, x, torch.full_like(x, 1e6))
    x_sorted, _ = torch.sort(x_for_sort, dim=-1)
    front_idx = torch.clamp((0.05 * count).long(), min=0, max=x.shape[1] - 1)
    front_x_raw = x_sorted.gather(1, front_idx.unsqueeze(-1)).squeeze(-1)
    front_x = torch.where(has_pile, front_x_raw, torch.full_like(front_x_raw, 7.5))

    mean_x = torch.where(has_pile, (x * active_f).sum(dim=-1) / denom, front_x + 0.8)
    mean_y = torch.where(has_pile, (y * active_f).sum(dim=-1) / denom, torch.zeros_like(front_x))

    # Front-slice (first 1.5 m from active front face) for local targeting & density.
    front_slice = active & (x <= front_x.unsqueeze(-1) + 1.50)
    front_slice_f = front_slice.float()
    front_count = front_slice_f.sum(dim=-1)
    front_y = torch.where(
        front_count > 0.5,
        (y * front_slice_f).sum(dim=-1) / front_count.clamp_min(1.0),
        mean_y,
    )

    var_y = ((y - mean_y.unsqueeze(-1)) ** 2 * active_f).sum(dim=-1) / denom
    spread_y = torch.where(has_pile, torch.sqrt(var_y.clamp_min(0.0)), torch.zeros_like(var_y))

    z_masked = torch.where(active, z, torch.zeros_like(z))
    max_z = torch.where(has_pile, z_masked.amax(dim=-1).clamp_min(0.0), torch.zeros_like(front_x))

    return {
        "active_mask": active,
        "count": count,
        "front_x": front_x,
        "front_y": front_y,
        "front_count": front_count,
        "mean_x": mean_x,
        "mean_y": mean_y,
        "spread_y": spread_y,
        "max_z": max_z,
    }


def compute_front_wheel_x_gap(
    task: Any,
    cube_local: torch.Tensor,
    contained_mask: torch.Tensor,
    credited_mask: torch.Tensor,
) -> torch.Tensor:
    """Return ``min_ground_stone_x - max_front_wheel_x`` in meters ``[B]``.

    Measures pure X-axis separation between the foremost wheel center and the
    closest uncontained, uncredited stone in the source/apron yard (``y >= -3.5``).
    When ``>= 1.25 m``, FixedTransferPlanner.REVERSE_CLEAR can articulate freely
    while reversing without any wheel ever reaching a ground stone's X coordinate.
    """
    wheel_local = (
        task.loader.data.body_pos_w.torch[:, task.wheel_body_ids]
        - task.scene.env_origins.unsqueeze(1)
    )
    front_wheel_max_x = wheel_local[..., 0].amax(dim=-1)
    ground_mask = (~contained_mask) & (~credited_mask) & (cube_local[..., 2] >= -0.05) & (cube_local[..., 1] >= -3.5)
    if hasattr(task, "_in_hopper"):
        ground_mask = ground_mask & (~task._in_hopper)
    ground_x = torch.where(
        ground_mask,
        cube_local[..., 0],
        torch.full_like(cube_local[..., 0], 1e6),
    )
    min_ground_x = ground_x.amin(dim=-1)
    has_ground = ground_mask.any(dim=-1)
    return torch.where(
        has_ground,
        min_ground_x - front_wheel_max_x,
        torch.full_like(front_wheel_max_x, 5.0),
    )


def build_privileged_local_scoop_obs(
    *,
    proprio_19: torch.Tensor,
    entry_odom_4: torch.Tensor,
    prev_action_4: torch.Tensor,
    lip_local: torch.Tensor,
    pile_stats: dict[str, torch.Tensor],
    contained_count: torch.Tensor,
    max_contained_count: torch.Tensor,
    required_loaded: torch.Tensor,
    boom_rad: torch.Tensor,
    stable_hold_steps: torch.Tensor,
    required_hold_steps: int,
    wheel_clearance_m: torch.Tensor,
    remaining_time_frac: torch.Tensor,
    front_wheel_x_gap_m: torch.Tensor | None = None,
    root_x_m: torch.Tensor | None = None,
) -> torch.Tensor:
    """Assemble the exact 42-D privileged RL observation tensor ``[B, 42]``."""
    lip_to_front_x = torch.clamp((pile_stats["front_x"] - lip_local[:, 0]) / 3.0, -2.0, 2.0)
    lip_to_mean_x = torch.clamp((pile_stats["mean_x"] - lip_local[:, 0]) / 4.0, -2.0, 2.0)
    lip_to_front_y = torch.clamp((pile_stats["front_y"] - lip_local[:, 1]) / 1.5, -2.0, 2.0)
    pile_count_frac = torch.clamp(pile_stats["count"] / float(PARTICLE_COUNT), 0.0, 1.0)
    front_count_frac = torch.clamp(pile_stats["front_count"] / 60.0, 0.0, 1.5)
    pile_max_z_norm = torch.clamp(pile_stats["max_z"] / 2.0, 0.0, 1.5)
    if front_wheel_x_gap_m is None:
        front_wheel_x_gap_norm = torch.clamp(pile_stats["spread_y"] / 1.5, 0.0, 1.5)
    else:
        front_wheel_x_gap_norm = torch.clamp(front_wheel_x_gap_m / 3.0, -1.5, 2.0)

    contained_f = contained_count.float()
    max_contained_f = max_contained_count.float()
    req_f = required_loaded.float()
    contained_norm = torch.clamp(contained_f / 50.0, 0.0, 2.0)
    max_contained_norm = torch.clamp(max_contained_f / 50.0, 0.0, 2.0)
    # Slot 36 carries V-cycle staging root_x relative to the Rule Expert handoff sweet spot (+1.35 m)
    # so the policy knows exact distance to FixedTransferPlanner.reverse_clear_x_m (-2.60 m).
    if root_x_m is None:
        stage_x_or_req_norm = torch.clamp(req_f / 50.0, 0.0, 1.0)
    else:
        stage_x_or_req_norm = torch.clamp((root_x_m - 1.35) / 2.5, -2.0, 2.0)
    meets_req = (contained_f >= req_f).float()

    boom_lift_prog = torch.clamp(
        (boom_rad - ENTRY_BOOM_REF_RAD) / (HANDOFF_BOOM_RAD - ENTRY_BOOM_REF_RAD),
        -0.5,
        1.8,
    )
    hold_prog = torch.clamp(
        stable_hold_steps.float() / float(max(1, required_hold_steps)),
        0.0,
        1.0,
    )
    clearance_norm = torch.clamp(wheel_clearance_m, -0.25, 2.0)
    time_rem = torch.clamp(remaining_time_frac, 0.0, 1.0)

    priv = torch.stack(
        (
            lip_to_front_x,
            lip_to_mean_x,
            lip_to_front_y,
            pile_count_frac,
            front_count_frac,
            pile_max_z_norm,
            front_wheel_x_gap_norm,
            contained_norm,
            max_contained_norm,
            stage_x_or_req_norm,
            meets_req,
            boom_lift_prog,
            hold_prog,
            clearance_norm,
            time_rem,
        ),
        dim=-1,
    )
    obs = torch.cat((proprio_19, entry_odom_4, prev_action_4, priv), dim=-1)
    return torch.nan_to_num(obs, nan=0.0, posinf=2.0, neginf=-2.0)


def extract_privileged_obs_from_task(
    task: Any,
    *,
    entry_odom: VectorizedEntryOdometry,
    prev_action: torch.Tensor,
    max_contained: torch.Tensor,
    required_loaded: torch.Tensor,
    stable_hold_steps: torch.Tensor,
    required_hold_steps: int,
    remaining_time_frac: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the 42-D observation + auxiliary tensors directly from a live task."""
    raw_state = task._get_state_observation()
    proprio_19 = raw_state[:, 3:22]

    root_local = task.loader.data.root_pos_w.torch[:, :2] - task.scene.env_origins[:, :2]
    front_quat = task.loader.data.body_quat_w.torch[:, task.front_chassis_body_id]
    front_yaw = front_heading_yaw_from_quat(front_quat)
    odom_4, dx_local, dy_local, max_dx_local = entry_odom.update_and_encode(
        root_local, front_yaw
    )

    cube_local = task.cubes.data.body_pos_w.torch - task.scene.env_origins.unsqueeze(1)
    contained_mask = task._contained & (~task._credited_delivery)
    if hasattr(task, "_in_hopper"):
        contained_mask = contained_mask & (~task._in_hopper)
    contained_count = contained_mask.sum(dim=-1)
    max_contained_next = torch.maximum(max_contained, contained_count)

    pile_stats = compute_active_pile_stats(
        cube_local, contained_mask, task._credited_delivery
    )
    lip_local = compute_bucket_lip_local(task)
    boom_rad = task.loader.data.joint_pos.torch[:, task.boom_joint_ids[0]]
    bucket_rad = task.loader.data.joint_pos.torch[:, task.bucket_joint_ids[0]]
    steering_rad = task.loader.data.joint_pos.torch[:, task.steering_joint_ids[0]]
    wheel_clearance = compute_current_wheel_material_clearance(task)
    front_wheel_x_gap = compute_front_wheel_x_gap(
        task, cube_local, contained_mask, task._credited_delivery
    )

    obs = build_privileged_local_scoop_obs(
        proprio_19=proprio_19,
        entry_odom_4=odom_4,
        prev_action_4=prev_action,
        lip_local=lip_local,
        pile_stats=pile_stats,
        contained_count=contained_count,
        max_contained_count=max_contained_next,
        required_loaded=required_loaded,
        boom_rad=boom_rad,
        stable_hold_steps=stable_hold_steps,
        required_hold_steps=required_hold_steps,
        wheel_clearance_m=wheel_clearance,
        remaining_time_frac=remaining_time_frac,
        front_wheel_x_gap_m=front_wheel_x_gap,
        root_x_m=root_local[:, 0],
    )
    aux = {
        "lip_local": lip_local,
        "pile_stats": pile_stats,
        "contained_count": contained_count,
        "max_contained_count": max_contained_next,
        "boom_rad": boom_rad,
        "bucket_rad": bucket_rad,
        "steering_rad": steering_rad,
        "wheel_clearance_m": wheel_clearance,
        "front_wheel_x_gap_m": front_wheel_x_gap,
        "dx_local": dx_local,
        "dy_local": dy_local,
        "max_dx_local": max_dx_local,
        "root_local": root_local,
    }
    return obs, aux


__all__ = [
    "BUCKET_BLADE_POINTS_LOCAL",
    "BUCKET_LIP_LOCAL_XYZ",
    "ENTRY_BOOM_REF_RAD",
    "HANDOFF_BOOM_RAD",
    "PRIVILEGED_OBS_DIM",
    "VectorizedEntryOdometry",
    "apron_support_height_torch",
    "build_privileged_local_scoop_obs",
    "compute_active_pile_stats",
    "compute_bucket_blade_clearance_m",
    "compute_bucket_lip_local",
    "compute_current_wheel_material_clearance",
    "extract_privileged_obs_from_task",
    "front_heading_yaw_from_quat",
]
