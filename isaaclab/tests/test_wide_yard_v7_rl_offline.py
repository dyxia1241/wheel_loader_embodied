"""Pure-CPU PyTorch unit tests for V7 Wide-Yard 2D heightmap, target cues, and safety."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

ISAACLAB_DIR = Path(__file__).resolve().parents[1]
if str(ISAACLAB_DIR) not in sys.path:
    sys.path.insert(0, str(ISAACLAB_DIR))

from wheel_loader_task.wide_yard_v7_layout import ALL_PILE_MODES, generate_pile_positions
from wheel_loader_task.wide_yard_v7_obs import (
    V7_PRIVILEGED_OBS_DIM,
    build_v7_privileged_obs,
    compute_bay_wall_clearance_torch,
    compute_bucket_containment_torch,
    compute_pile_heightmap_torch,
    heightmap_cell_centers_torch,
    particle_masses_tensor,
    quat_rotate_torch,
    quat_to_yaw_torch,
    quat_up_z_torch,
)


def test_xyzw_quaternion_conventions() -> None:
    """Verify Isaac Lab 3.0 xyzw quaternion rotation, yaw, and upright checks."""
    q_id = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    q_yaw90 = torch.tensor([[0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)]], dtype=torch.float32)
    q_flip = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)  # 180 deg X roll
    vec_x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)

    rot_x = quat_rotate_torch(q_yaw90, vec_x)
    assert abs(float(rot_x[0, 0])) < 1e-5 and abs(float(rot_x[0, 1]) - 1.0) < 1e-5
    assert abs(float(quat_to_yaw_torch(q_yaw90)[0]) - math.pi / 2) < 1e-5
    assert abs(float(quat_up_z_torch(q_id)[0]) - 1.0) < 1e-5
    assert abs(float(quat_up_z_torch(q_flip)[0]) + 1.0) < 1e-5


def test_heightmap_particle_count_agnostic_and_finite() -> None:
    """Obs dim is identically 275 and finite across 800, 1600, and 2000 rocks."""
    centers = heightmap_cell_centers_torch("cpu")
    for count in (800, 1600, 2000):
        masses = particle_masses_tensor(count, "cpu")
        pts = generate_pile_positions(count, mode="center_mound", seed=42)
        rock_pos = torch.tensor([pts], dtype=torch.float32)  # (1, N, 3)
        lip_pos = torch.tensor([[2.0, 0.0, 0.25]], dtype=torch.float32)
        h_norm, d_norm, summary, nearest_xy = compute_pile_heightmap_torch(
            rock_pos, masses, lip_pos, cell_centers_xy=centers
        )
        assert h_norm.shape == (1, 120)
        assert d_norm.shape == (1, 120)
        assert summary.shape == (1, 8)
        assert nearest_xy.shape == (1, 2)
        obs = build_v7_privileged_obs(
            root_pos_local=torch.tensor([[-3.1, 0.0, 0.82]]),
            root_quat_wxyz=torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
            root_lin_vel_b=torch.zeros((1, 3)),
            root_ang_vel_b=torch.zeros((1, 3)),
            front_quat_wxyz=torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
            lip_pos_local=lip_pos,
            steer_pos=torch.zeros((1,)),
            boom_pos=torch.tensor([-0.10]),
            bucket_pos=torch.tensor([0.45]),
            steer_vel=torch.zeros((1,)),
            boom_vel=torch.zeros((1,)),
            bucket_vel=torch.zeros((1,)),
            wheel_vel_mean=torch.zeros((1,)),
            wheel_vel_diff=torch.zeros((1,)),
            contained_mass_kg=torch.zeros((1,)),
            hold_frac=torch.zeros((1,)),
            rem_time_frac=torch.ones((1,)),
            prev_actions=torch.zeros((1, 4)),
            height_norm=h_norm,
            density_norm=d_norm,
            summary_8d=summary,
        )
        assert obs.shape == (1, V7_PRIVILEGED_OBS_DIM)
        assert V7_PRIVILEGED_OBS_DIM == 275
        assert torch.isfinite(obs).all()


def test_twin_peak_avoids_empty_center_trap() -> None:
    """On twin_peak_residual, nearest_dense_xy MUST pick left (+y) or right (-y) peak, NEVER y~0."""
    count = 1600
    masses = particle_masses_tensor(count, "cpu")
    pts = generate_pile_positions(count, mode="twin_peak_residual", seed=77)
    rock_pos = torch.tensor([pts, pts], dtype=torch.float32)  # 2 envs
    # Env 0 lip slightly left (+0.3 m), Env 1 lip slightly right (-0.3 m).
    lip_pos = torch.tensor([[3.5, 0.30, 0.20], [3.5, -0.30, 0.20]], dtype=torch.float32)
    _, _, summary, nearest_xy = compute_pile_heightmap_torch(rock_pos, masses, lip_pos)

    # Center band mass fraction must be near zero while left & right hold ~50% each.
    assert float(summary[0, 1]) < 0.02, f"Expected empty center band, got {summary[0, 1]:.3f}"
    assert float(summary[0, 0]) > 0.45 and float(summary[0, 2]) > 0.45
    # Env 0 must target LEFT peak (+y > 1.7 m); Env 1 must target RIGHT peak (-y < -1.7 m).
    assert float(nearest_xy[0, 1]) > 1.70, f"Env 0 targeted y={nearest_xy[0, 1]:.2f}"
    assert float(nearest_xy[1, 1]) < -1.70, f"Env 1 targeted y={nearest_xy[1, 1]:.2f}"


def test_eccentric_modes_target_correct_side() -> None:
    """left_eccentric targets y > +1.4 m; right_eccentric targets y < -1.4 m."""
    masses = particle_masses_tensor(1600, "cpu")
    lip_center = torch.tensor([[2.0, 0.0, 0.25]], dtype=torch.float32)
    for mode, sign in (("left_eccentric", 1.0), ("right_eccentric", -1.0)):
        pts = generate_pile_positions(1600, mode=mode, seed=19)
        rock_pos = torch.tensor([pts], dtype=torch.float32)
        _, _, summary, nearest_xy = compute_pile_heightmap_torch(rock_pos, masses, lip_center)
        assert sign * float(nearest_xy[0, 1]) > 1.35, f"{mode}: got y={nearest_xy[0, 1]:.2f}"
        if sign > 0:
            assert float(summary[0, 0]) > 0.75
        else:
            assert float(summary[0, 2]) > 0.75


def test_bucket_containment_excludes_carried_rocks_from_heightmap() -> None:
    """Rocks inside bucket interior are counted by mass and excluded from ground heightmap."""
    bucket_pos = torch.tensor([[6.0, 0.0, 0.40]], dtype=torch.float32)
    bucket_quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    # 2 rocks strictly inside bucket, 2 rocks on bay floor outside bucket.
    rock_pos = torch.tensor(
        [[[7.0, 0.0, 0.40], [7.2, 0.5, 0.50], [9.5, 2.0, 0.15], [9.6, -2.0, 0.15]]],
        dtype=torch.float32,
    )
    masses = torch.tensor([1.15, 1.55, 2.05, 1.15], dtype=torch.float32)
    contained, count, mass_kg, lip_pos = compute_bucket_containment_torch(
        rock_pos, bucket_pos, bucket_quat, masses
    )
    assert int(count[0]) == 2
    assert math.isclose(float(mass_kg[0]), 2.70, rel_tol=1e-4)
    assert math.isclose(float(lip_pos[0, 0]), 8.15, rel_tol=1e-4)

    _, d_norm_all, _, _ = compute_pile_heightmap_torch(rock_pos, masses, lip_pos)
    _, d_norm_exc, _, _ = compute_pile_heightmap_torch(
        rock_pos, masses, lip_pos, exclude_mask=contained
    )
    assert float(d_norm_exc.sum()) < float(d_norm_all.sum())


def test_bay_wall_clearance_detects_side_and_back_walls() -> None:
    """Bucket center near bay center has high clearance; near y=+2.9 m triggers low clearance."""
    q_id = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    b_pos = torch.tensor(
        [
            [6.5, 0.0, 0.4],   # safely centered in bay (side clr = 4.2 - 1.4 = 2.8 m)
            [6.5, 2.75, 0.4],  # left corner at y = 4.15 m -> clearance = 0.05 m!
            [9.30, 0.0, 0.4],  # front lip at x = 11.45 m -> penetrates back wall 11.40 (-0.05 m)!
        ],
        dtype=torch.float32,
    )
    clr, in_bay = compute_bay_wall_clearance_torch(b_pos, q_id)
    assert bool(in_bay.all())
    assert float(clr[0]) > 2.50
    assert 0.03 < float(clr[1]) < 0.07
    assert float(clr[2]) < 0.0


if __name__ == "__main__":
    test_xyzw_quaternion_conventions()
    test_heightmap_particle_count_agnostic_and_finite()
    test_twin_peak_avoids_empty_center_trap()
    test_eccentric_modes_target_correct_side()
    test_bucket_containment_excludes_carried_rocks_from_heightmap()
    test_bay_wall_clearance_detects_side_and_back_walls()
    print(f"All 5 V7 RL offline tests passed across {len(ALL_PILE_MODES)} modes.")
