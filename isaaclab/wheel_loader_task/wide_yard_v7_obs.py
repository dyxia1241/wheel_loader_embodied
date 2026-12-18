"""GPU-vectorized 2D heightmap observation, bucket containment, and bay-wall safety for V7 RL.

Pure PyTorch (zero Isaac Sim imports) so all geometric invariants, particle-count
invariance, and multi-peak target selection are unit-tested offline on CPU.
"""

from __future__ import annotations

import torch

from .wide_yard_v7_assets import GRAVEL_VARIANTS
from .wide_yard_v7_layout import (
    BAY_BACK_X_M,
    BAY_FRONT_X_M,
    BAY_INNER_HALF_WIDTH_M,
    HEIGHTMAP_CELLS,
    HEIGHTMAP_NX,
    HEIGHTMAP_NY,
    HEIGHTMAP_X_BOUNDS,
    HEIGHTMAP_Y_BOUNDS,
)

# Verified V6/V7 thin-wedge bucket physical interior box (bucket_link frame).
BUCKET_LOCAL_X_MIN = 0.20
BUCKET_LOCAL_X_MAX = 2.15
BUCKET_LOCAL_ABS_Y_MAX = 1.32
BUCKET_LOCAL_Z_MIN = -0.32
BUCKET_LOCAL_Z_MAX = 0.68

# Cutting-edge lip center and front corners in bucket_link local frame.
BUCKET_LIP_LOCAL = (2.15, 0.0, -0.24)
BUCKET_CORNERS_LOCAL = (
    (2.15, 1.40, -0.20),
    (2.15, -1.40, -0.20),
    (0.35, 1.40, 0.20),
    (0.35, -1.40, 0.20),
)

# Observation dimension layout (strictly independent of particle count N):
#   23 proprioception & task state
# +  4 previous 4-DoF action
# +120 10x12 2D pile max-height grid (normalized by 1.2 m)
# +120 10x12 2D pile mass/density grid (normalized by 60 kg/cell)
# +  8 heightmap-derived multi-lobe pile summary cues
V7_PROPRIO_DIM = 23
V7_PREV_ACTION_DIM = 4
V7_PILE_SUMMARY_DIM = 8
V7_PRIVILEGED_OBS_DIM = (
    V7_PROPRIO_DIM
    + V7_PREV_ACTION_DIM
    + 2 * HEIGHTMAP_CELLS
    + V7_PILE_SUMMARY_DIM
)  # 275


def quat_rotate_torch(quat_xyzw: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vectors by unit quaternions in Isaac Lab 3.0 (x, y, z, w) convention."""
    q_xyz = quat_xyzw[..., 0:3]
    q_w = quat_xyzw[..., 3:4]
    t = 2.0 * torch.cross(q_xyz, vec, dim=-1)
    return vec + q_w * t + torch.cross(q_xyz, t, dim=-1)


def quat_rotate_inverse_torch(quat_xyzw: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Inverse-rotate 3D vectors by unit quaternions in Isaac Lab 3.0 (x, y, z, w) convention."""
    q_xyz = quat_xyzw[..., 0:3]
    q_w = quat_xyzw[..., 3:4]
    t = 2.0 * torch.cross(q_xyz, vec, dim=-1)
    return vec - q_w * t + torch.cross(q_xyz, t, dim=-1)


def quat_to_yaw_torch(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """Extract yaw angle (radians) around +Z from Isaac Lab 3.0 (x, y, z, w) quaternion."""
    x = quat_xyzw[..., 0]
    y = quat_xyzw[..., 1]
    z = quat_xyzw[..., 2]
    w = quat_xyzw[..., 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny_cosp, cosy_cosp)


def quat_up_z_torch(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """Return Z component of the body's local +Z axis in world frame (1.0 = upright, xyzw)."""
    x = quat_xyzw[..., 0]
    y = quat_xyzw[..., 1]
    return 1.0 - 2.0 * (x * x + y * y)


def particle_masses_tensor(count: int, device: torch.device | str) -> torch.Tensor:
    """Return exact per-rock mass vector (N,) matching V7 3-variant quarry rock mix."""
    masses = [
        GRAVEL_VARIANTS[0 if (idx % 25) < 10 else (1 if (idx % 25) < 19 else 2)].mass_kg
        for idx in range(count)
    ]
    return torch.tensor(masses, dtype=torch.float32, device=device)


def heightmap_cell_centers_torch(device: torch.device | str) -> torch.Tensor:
    """Return (HEIGHTMAP_CELLS, 2) tensor of bay-local (x, y) cell center coordinates."""
    x_min, x_max = HEIGHTMAP_X_BOUNDS
    y_min, y_max = HEIGHTMAP_Y_BOUNDS
    dx = (x_max - x_min) / HEIGHTMAP_NX
    dy = (y_max - y_min) / HEIGHTMAP_NY
    xs = torch.linspace(x_min + 0.5 * dx, x_max - 0.5 * dx, HEIGHTMAP_NX, device=device)
    ys = torch.linspace(y_min + 0.5 * dy, y_max - 0.5 * dy, HEIGHTMAP_NY, device=device)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    return torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)


def compute_bucket_containment_torch(
    rock_pos_local: torch.Tensor,
    bucket_pos_local: torch.Tensor,
    bucket_quat_wxyz: torch.Tensor,
    particle_masses: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact per-env bucket containment mask, rock count, mass (kg), and lip pos.

    Args:
        rock_pos_local: (E, N, 3) env-local rock positions.
        bucket_pos_local: (E, 3) env-local bucket_link positions.
        bucket_quat_wxyz: (E, 4) bucket_link orientation quaternions (w, x, y, z).
        particle_masses: (N,) mass in kg for each rock.

    Returns:
        contained_mask: (E, N) bool tensor of rocks physically supported inside bucket.
        contained_count: (E,) int64 count of contained rocks.
        contained_mass_kg: (E,) float32 contained mass in kg.
        lip_pos_local: (E, 3) env-local bucket cutting lip position.
    """
    rel = rock_pos_local - bucket_pos_local.unsqueeze(1)
    q_exp = bucket_quat_wxyz.unsqueeze(1).expand(-1, rock_pos_local.shape[1], -1)
    local = quat_rotate_inverse_torch(q_exp, rel)

    contained = (
        (local[..., 0] >= BUCKET_LOCAL_X_MIN)
        & (local[..., 0] <= BUCKET_LOCAL_X_MAX)
        & (local[..., 1].abs() <= BUCKET_LOCAL_ABS_Y_MAX)
        & (local[..., 2] >= BUCKET_LOCAL_Z_MIN)
        & (local[..., 2] <= BUCKET_LOCAL_Z_MAX)
    )
    contained_count = contained.sum(dim=-1)
    contained_mass_kg = (contained.to(torch.float32) * particle_masses.unsqueeze(0)).sum(dim=-1)

    lip_offset = torch.tensor(
        BUCKET_LIP_LOCAL, dtype=bucket_pos_local.dtype, device=bucket_pos_local.device
    ).unsqueeze(0).expand(bucket_pos_local.shape[0], -1)
    lip_pos_local = bucket_pos_local + quat_rotate_torch(bucket_quat_wxyz, lip_offset)
    return contained, contained_count, contained_mass_kg, lip_pos_local


def compute_pile_heightmap_torch(
    rock_pos_local: torch.Tensor,
    particle_masses: torch.Tensor,
    lip_pos_local: torch.Tensor,
    *,
    exclude_mask: torch.Tensor | None = None,
    cell_centers_xy: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build particle-count-agnostic 10x12 2D height & mass grids plus multi-lobe target cues.

    Critically avoids the global-centroid trap on twin_peak_residual (where mean y = 0 is
    empty!): instead selects the closest high-density pile cell to the current bucket lip
    and the highest-density bay peak cell.

    Returns:
        height_norm: (E, 120) normalized max rock z per cell (z / 1.2, clamped [0, 2]).
        density_norm: (E, 120) normalized rock mass per cell (kg / 60.0, clamped [0, 2]).
        summary_8d: (E, 8) [left_frac, center_frac, right_frac,
                            peak_dx/6, peak_dy/4.2, peak_z/1.2,
                            nearest_dense_dx/6, nearest_dense_dy/4.2].
        nearest_dense_xy: (E, 2) world bay-local (x, y) of nearest high-density pile cell.
    """
    num_envs, num_rocks, _ = rock_pos_local.shape
    device = rock_pos_local.device
    dtype = rock_pos_local.dtype

    x_min, x_max = HEIGHTMAP_X_BOUNDS
    y_min, y_max = HEIGHTMAP_Y_BOUNDS
    inv_dx = HEIGHTMAP_NX / (x_max - x_min)
    inv_dy = HEIGHTMAP_NY / (y_max - y_min)

    rx = rock_pos_local[..., 0]
    ry = rock_pos_local[..., 1]
    rz = rock_pos_local[..., 2]

    in_grid = (
        (rx >= x_min)
        & (rx < x_max)
        & (ry >= y_min)
        & (ry < y_max)
        & (rz > -0.05)
        & (rz < 3.0)
    )
    if exclude_mask is not None:
        in_grid = in_grid & (~exclude_mask)

    ix = torch.clamp(((rx - x_min) * inv_dx).to(torch.long), 0, HEIGHTMAP_NX - 1)
    iy = torch.clamp(((ry - y_min) * inv_dy).to(torch.long), 0, HEIGHTMAP_NY - 1)
    cell_idx = ix * HEIGHTMAP_NY + iy  # (E, N)

    # Zero out excluded/out-of-grid rocks before scatter_add / scatter_reduce amax.
    valid_f = in_grid.to(dtype)
    mass_vals = valid_f * particle_masses.unsqueeze(0)
    z_vals = torch.where(in_grid, torch.clamp(rz, min=0.0), torch.zeros_like(rz))

    mass_grid = torch.zeros((num_envs, HEIGHTMAP_CELLS), dtype=dtype, device=device)
    mass_grid.scatter_add_(1, cell_idx, mass_vals)

    height_grid = torch.zeros((num_envs, HEIGHTMAP_CELLS), dtype=dtype, device=device)
    height_grid.scatter_reduce_(1, cell_idx, z_vals, reduce="amax", include_self=True)

    height_norm = torch.clamp(height_grid / 1.20, 0.0, 2.0)
    density_norm = torch.clamp(mass_grid / 60.0, 0.0, 2.0)

    if cell_centers_xy is None:
        cell_centers_xy = heightmap_cell_centers_torch(device)  # (120, 2)

    # Left / center / right mass distribution across the 8.40 m bay width.
    total_mass = mass_grid.sum(dim=-1).clamp(min=1e-3)
    left_mask = (cell_centers_xy[:, 1] > 0.90).to(dtype)
    right_mask = (cell_centers_xy[:, 1] < -0.90).to(dtype)
    center_mask = (cell_centers_xy[:, 1].abs() <= 0.90).to(dtype)
    left_frac = (mass_grid * left_mask.unsqueeze(0)).sum(dim=-1) / total_mass
    center_frac = (mass_grid * center_mask.unsqueeze(0)).sum(dim=-1) / total_mass
    right_frac = (mass_grid * right_mask.unsqueeze(0)).sum(dim=-1) / total_mass

    # Global highest-mass cell (weighted slightly by height so peaks dominate edges).
    peak_score = mass_grid + 25.0 * height_grid
    peak_idx = torch.argmax(peak_score, dim=-1)  # (E,)
    peak_xy = cell_centers_xy[peak_idx]  # (E, 2)
    peak_z = height_grid.gather(1, peak_idx.unsqueeze(-1)).squeeze(-1)

    # Nearest dense cell to the bucket lip: consider all cells with >= 45% of each env's
    # max cell mass (and at least 12 kg), then pick the minimum Euclidean distance to lip.
    # For twin_peak_residual, both left (+2.5 m) and right (-2.5 m) lobes qualify while
    # the empty center trough (0 kg) is strictly excluded!
    max_cell_mass = mass_grid.max(dim=-1, keepdim=True).values
    dense_thresh = torch.clamp(0.45 * max_cell_mass, min=12.0)
    dense_mask = mass_grid >= dense_thresh
    # Fallback to peak cell if pile is almost depleted.
    has_dense = dense_mask.any(dim=-1, keepdim=True)
    peak_one_hot = torch.zeros_like(dense_mask)
    peak_one_hot.scatter_(1, peak_idx.unsqueeze(-1), True)
    dense_mask = torch.where(has_dense, dense_mask, peak_one_hot)

    lip_xy = lip_pos_local[:, :2]  # (E, 2)
    diff = cell_centers_xy.unsqueeze(0) - lip_xy.unsqueeze(1)  # (E, 120, 2)
    dist_sq = (diff[..., 0] ** 2) + (diff[..., 1] ** 2)
    # Add tiny deterministic tie-break bias toward slightly forward front-face access.
    masked_dist = torch.where(dense_mask, dist_sq, torch.full_like(dist_sq, 1e6))
    nearest_idx = torch.argmin(masked_dist, dim=-1)  # (E,)
    nearest_dense_xy = cell_centers_xy[nearest_idx]  # (E, 2)

    summary_8d = torch.stack(
        (
            left_frac,
            center_frac,
            right_frac,
            torch.clamp((peak_xy[:, 0] - lip_xy[:, 0]) / 6.0, -2.0, 2.0),
            torch.clamp((peak_xy[:, 1] - lip_xy[:, 1]) / 4.2, -2.0, 2.0),
            torch.clamp(peak_z / 1.20, 0.0, 2.0),
            torch.clamp((nearest_dense_xy[:, 0] - lip_xy[:, 0]) / 6.0, -2.0, 2.0),
            torch.clamp((nearest_dense_xy[:, 1] - lip_xy[:, 1]) / 4.2, -2.0, 2.0),
        ),
        dim=-1,
    )
    return height_norm, density_norm, summary_8d, nearest_dense_xy


def compute_bay_wall_clearance_torch(
    bucket_pos_local: torch.Tensor,
    bucket_quat_wxyz: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute minimum horizontal clearance (m) from bucket outer corners to bay walls.

    Returns:
        min_clearance_m: (E,) positive inside bay walls, <= 0 on contact/penetration.
        in_bay_mask: (E,) bool indicating any bucket corner has entered x >= BAY_FRONT_X_M.
    """
    num_envs = bucket_pos_local.shape[0]
    corners = torch.tensor(
        BUCKET_CORNERS_LOCAL,
        dtype=bucket_pos_local.dtype,
        device=bucket_pos_local.device,
    )  # (4, 3)
    q_exp = bucket_quat_wxyz.unsqueeze(1).expand(-1, corners.shape[0], -1)
    c_exp = corners.unsqueeze(0).expand(num_envs, -1, -1)
    corners_w = bucket_pos_local.unsqueeze(1) + quat_rotate_torch(q_exp, c_exp)  # (E, 4, 3)

    cx = corners_w[..., 0]
    cy = corners_w[..., 1]

    in_bay_corner = cx >= (BAY_FRONT_X_M - 0.10)
    in_bay_mask = in_bay_corner.any(dim=-1)

    # Clearance to rear wall (x <= BAY_BACK_X_M) and side walls (|y| <= BAY_INNER_HALF_WIDTH_M).
    back_clr = BAY_BACK_X_M - cx
    side_clr = BAY_INNER_HALF_WIDTH_M - cy.abs()
    # Side wall only exists for x >= BAY_FRONT_X_M - 0.10.
    side_clr_eff = torch.where(in_bay_corner, side_clr, torch.full_like(side_clr, 5.0))
    corner_clr = torch.minimum(back_clr, side_clr_eff)
    min_clearance_m = corner_clr.min(dim=-1).values
    return min_clearance_m, in_bay_mask


def build_v7_privileged_obs(
    *,
    root_pos_local: torch.Tensor,
    root_quat_wxyz: torch.Tensor,
    root_lin_vel_b: torch.Tensor,
    root_ang_vel_b: torch.Tensor,
    front_quat_wxyz: torch.Tensor,
    lip_pos_local: torch.Tensor,
    steer_pos: torch.Tensor,
    boom_pos: torch.Tensor,
    bucket_pos: torch.Tensor,
    steer_vel: torch.Tensor,
    boom_vel: torch.Tensor,
    bucket_vel: torch.Tensor,
    wheel_vel_mean: torch.Tensor,
    wheel_vel_diff: torch.Tensor,
    contained_mass_kg: torch.Tensor,
    hold_frac: torch.Tensor,
    rem_time_frac: torch.Tensor,
    prev_actions: torch.Tensor,
    height_norm: torch.Tensor,
    density_norm: torch.Tensor,
    summary_8d: torch.Tensor,
) -> torch.Tensor:
    """Assemble the fixed 275-D V7 privileged teacher observation tensor."""
    root_yaw = quat_to_yaw_torch(root_quat_wxyz)
    front_yaw = quat_to_yaw_torch(front_quat_wxyz)

    proprio = torch.stack(
        (
            torch.clamp(root_pos_local[:, 0] / 6.0, -2.5, 2.5),
            torch.clamp(root_pos_local[:, 1] / 4.2, -2.5, 2.5),
            torch.sin(root_yaw),
            torch.cos(root_yaw),
            torch.clamp(root_lin_vel_b[:, 0] / 3.0, -2.5, 2.5),
            torch.clamp(root_lin_vel_b[:, 1] / 2.0, -2.5, 2.5),
            torch.clamp(root_ang_vel_b[:, 2] / 1.5, -2.5, 2.5),
            torch.sin(front_yaw),
            torch.cos(front_yaw),
            torch.clamp((lip_pos_local[:, 0] - BAY_FRONT_X_M) / 6.0, -2.5, 2.5),
            torch.clamp(lip_pos_local[:, 1] / 4.2, -2.5, 2.5),
            torch.clamp(lip_pos_local[:, 2] / 2.0, -1.0, 2.5),
            torch.clamp(steer_pos / 0.48, -1.5, 1.5),
            torch.clamp(boom_pos / 0.46, -1.5, 1.5),
            torch.clamp(bucket_pos / 0.88, -1.5, 1.5),
            torch.clamp(steer_vel / 1.5, -2.0, 2.0),
            torch.clamp(boom_vel / 1.0, -2.0, 2.0),
            torch.clamp(bucket_vel / 1.5, -2.0, 2.0),
            torch.clamp(wheel_vel_mean / 3.6, -2.0, 2.0),
            torch.clamp(wheel_vel_diff / 2.0, -2.0, 2.0),
            torch.clamp(contained_mass_kg / 700.0, 0.0, 2.0),
            torch.clamp(hold_frac, 0.0, 1.0),
            torch.clamp(rem_time_frac, 0.0, 1.0),
        ),
        dim=-1,
    )
    obs = torch.cat((proprio, prev_actions, height_norm, density_norm, summary_8d), dim=-1)
    if obs.shape[-1] != V7_PRIVILEGED_OBS_DIM:
        raise ValueError(
            f"Expected V7 privileged obs dim {V7_PRIVILEGED_OBS_DIM}, got {obs.shape[-1]}"
        )
    return torch.nan_to_num(obs, nan=0.0, posinf=2.5, neginf=-2.5)


__all__ = [
    "BUCKET_CORNERS_LOCAL",
    "BUCKET_LIP_LOCAL",
    "BUCKET_LOCAL_ABS_Y_MAX",
    "BUCKET_LOCAL_X_MAX",
    "BUCKET_LOCAL_X_MIN",
    "BUCKET_LOCAL_Z_MAX",
    "BUCKET_LOCAL_Z_MIN",
    "V7_PILE_SUMMARY_DIM",
    "V7_PREV_ACTION_DIM",
    "V7_PRIVILEGED_OBS_DIM",
    "V7_PROPRIO_DIM",
    "build_v7_privileged_obs",
    "compute_bay_wall_clearance_torch",
    "compute_bucket_containment_torch",
    "compute_pile_heightmap_torch",
    "heightmap_cell_centers_torch",
    "particle_masses_tensor",
    "quat_rotate_inverse_torch",
    "quat_rotate_torch",
    "quat_to_yaw_torch",
    "quat_up_z_torch",
]
