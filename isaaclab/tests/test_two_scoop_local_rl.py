"""Unit tests for Stage-1 Privileged-State RL Local Scoop observation & contract parity."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

ISAACLAB_DIR = Path(__file__).resolve().parents[1]
if str(ISAACLAB_DIR) not in sys.path:
    sys.path.insert(0, str(ISAACLAB_DIR))

from two_scoop_act import EntryLocalOdometryTracker
from wheel_loader_task.two_scoop_local_rl_obs import (
    PRIVILEGED_OBS_DIM,
    VectorizedEntryOdometry,
    build_privileged_local_scoop_obs,
    compute_active_pile_stats,
)
from wheel_loader_task.two_scoop_transfer_contract import frozen_contract_sha256


def test_vectorized_entry_odom_matches_scalar_v2_tracker() -> None:
    """Ensure RL entry-relative odometry matches V2 ACT EntryLocalOdometryTracker 1:1."""
    vec = VectorizedEntryOdometry(num_envs=2, device="cpu")
    t0 = EntryLocalOdometryTracker()
    t1 = EntryLocalOdometryTracker()

    p0 = torch.tensor([[-0.95, 0.12], [0.40, -0.25]], dtype=torch.float32)
    y0 = torch.tensor([0.10, -0.15], dtype=torch.float32)
    vec.reset(None, p0, y0)
    t0.reset((-0.95, 0.12), (math.cos(0.10), math.sin(0.10)))
    t1.reset((0.40, -0.25), (math.cos(-0.15), math.sin(-0.15)))

    trajectory = [
        (torch.tensor([[-0.20, 0.20], [1.60, -0.40]]), torch.tensor([0.14, -0.12])),
        (torch.tensor([[2.10, 0.35], [3.20, -0.10]]), torch.tensor([0.05, 0.02])),
        (torch.tensor([[1.40, 0.28], [2.45, -0.18]]), torch.tensor([-0.02, 0.05])),
    ]
    for pos, yaw in trajectory:
        odom_vec, _, _, _ = vec.update_and_encode(pos, yaw)
        raw0 = np.zeros(23, dtype=np.float32)
        raw0[6], raw0[7] = math.cos(float(yaw[0])), math.sin(float(yaw[0]))
        raw1 = np.zeros(23, dtype=np.float32)
        raw1[6], raw1[7] = math.cos(float(yaw[1])), math.sin(float(yaw[1]))
        s0 = t0.build_v2_state(raw0, (float(pos[0, 0]), float(pos[0, 1])))[19:23]
        s1 = t1.build_v2_state(raw1, (float(pos[1, 0]), float(pos[1, 1])))[19:23]
        np.testing.assert_allclose(odom_vec[0].numpy(), s0, atol=1e-5)
        np.testing.assert_allclose(odom_vec[1].numpy(), s1, atol=1e-5)


def test_active_pile_stats_permutation_invariance_and_empty_safety() -> None:
    """Privileged pile summary must be permutation-invariant and NaN-free when empty."""
    torch.manual_seed(7)
    B, N = 3, 160
    cubes = torch.zeros((B, N, 3), dtype=torch.float32)
    cubes[..., 0] = 6.2 + 3.5 * torch.rand((B, N))
    cubes[..., 1] = -0.9 + 1.8 * torch.rand((B, N))
    cubes[..., 2] = 0.2 + 1.1 * torch.rand((B, N))

    contained = torch.zeros((B, N), dtype=torch.bool)
    credited = torch.zeros((B, N), dtype=torch.bool)
    credited[1, :70] = True
    credited[2, :] = True  # completely empty active pile edge case

    stats = compute_active_pile_stats(cubes, contained, credited)
    assert stats["count"][0].item() == 160.0
    assert stats["count"][1].item() == 90.0
    assert stats["count"][2].item() == 0.0
    for key, val in stats.items():
        if key != "active_mask":
            assert torch.isfinite(val).all(), f"Non-finite {key}"

    perm = torch.randperm(N)
    stats_perm = compute_active_pile_stats(cubes[:, perm], contained[:, perm], credited[:, perm])
    for key in ("count", "front_x", "front_y", "front_count", "mean_x", "mean_y", "spread_y", "max_z"):
        torch.testing.assert_close(stats[key], stats_perm[key], atol=1e-5, rtol=1e-5)


def test_privileged_obs_shape_bounds_and_nan_guard() -> None:
    B = 4
    cubes = torch.zeros((B, 160, 3), dtype=torch.float32)
    cubes[..., 0] = 7.0
    cubes[..., 2] = 0.5
    pstats = compute_active_pile_stats(
        cubes, torch.zeros((B, 160), dtype=torch.bool), torch.zeros((B, 160), dtype=torch.bool)
    )
    obs = build_privileged_local_scoop_obs(
        proprio_19=torch.zeros((B, 19)),
        entry_odom_4=torch.zeros((B, 4)),
        prev_action_4=torch.zeros((B, 4)),
        lip_local=torch.tensor([[6.1, 0.0, 0.1]]).expand(B, -1),
        pile_stats=pstats,
        contained_count=torch.tensor([0, 6, 35, 65]),
        max_contained_count=torch.tensor([0, 8, 40, 65]),
        required_loaded=torch.tensor([6, 6, 4, 4]),
        boom_rad=torch.tensor([-0.12, 0.0, 0.28, 0.40]),
        stable_hold_steps=torch.tensor([0, 0, 7, 15]),
        required_hold_steps=15,
        wheel_clearance_m=torch.tensor([float("inf"), 0.5, 0.05, -0.02]),
        remaining_time_frac=torch.tensor([1.0, 0.8, 0.4, 0.1]),
    )
    assert obs.shape == (B, PRIVILEGED_OBS_DIM)
    assert PRIVILEGED_OBS_DIM == 42
    assert torch.isfinite(obs).all()
    # meets_req flag at index 27+10 = 37
    assert obs[:, 37].tolist() == [0.0, 1.0, 1.0, 1.0]
    # clearance clamped at index 27+13 = 40 (inf -> 2.0)
    assert math.isclose(float(obs[0, 40].item()), 2.0, abs_tol=1e-5)

    # Passing root_x_m encodes V-cycle staging position centered at +1.35 m in slot 36.
    obs_x = build_privileged_local_scoop_obs(
        proprio_19=torch.zeros((B, 19)),
        entry_odom_4=torch.zeros((B, 4)),
        prev_action_4=torch.zeros((B, 4)),
        lip_local=torch.tensor([[6.1, 0.0, 0.1]]).expand(B, -1),
        pile_stats=pstats,
        contained_count=torch.tensor([0, 6, 35, 65]),
        max_contained_count=torch.tensor([0, 8, 40, 65]),
        required_loaded=torch.tensor([6, 6, 4, 4]),
        boom_rad=torch.tensor([-0.12, 0.0, 0.28, 0.40]),
        stable_hold_steps=torch.tensor([0, 0, 7, 15]),
        required_hold_steps=15,
        wheel_clearance_m=torch.tensor([float("inf"), 0.5, 0.05, -0.02]),
        remaining_time_frac=torch.tensor([1.0, 0.8, 0.4, 0.1]),
        root_x_m=torch.tensor([-1.15, 0.95, 1.35, 2.35]),
    )
    assert math.isclose(float(obs_x[0, 36].item()), -1.0, abs_tol=1e-5)
    assert math.isclose(float(obs_x[2, 36].item()), 0.0, abs_tol=1e-5)
    assert math.isclose(float(obs_x[3, 36].item()), 0.4, abs_tol=1e-5)


def test_frozen_two_scoop_contract_hash_unchanged() -> None:
    assert (
        frozen_contract_sha256()
        == "4961dd88bdf7cd1b74bfadb2c711ec67174e4ff05842aaca38b5dc53030eb0d2"
    )


def test_vectorized_apron_support_height_matches_scalar_layout() -> None:
    """Vectorized GPU apron height must match transfer_apron_layout.support_height 1:1."""
    from wheel_loader_task.transfer_apron_layout import support_height
    from wheel_loader_task.two_scoop_local_rl_obs import apron_support_height_torch

    xs = [4.5, 5.77, 5.78, 5.98, 6.18, 6.21, 6.22, 7.10, 7.93, 8.20, 8.43, 9.50, 10.94, 11.20]
    ys = [-2.20, -2.04, -1.80, -1.55, -0.80, 0.0, 0.80, 1.55, 1.85, 2.05, 2.25]
    grid_x, grid_y = torch.meshgrid(
        torch.tensor(xs, dtype=torch.float32),
        torch.tensor(ys, dtype=torch.float32),
        indexing="ij",
    )
    vec = apron_support_height_torch(grid_x, grid_y)
    ref = torch.tensor(
        [
            [support_height(xv, yv, steeper=True, side_cheeks=True) for yv in ys]
            for xv in xs
        ],
        dtype=torch.float32,
    )
    torch.testing.assert_close(vec, ref, atol=1e-5, rtol=1e-5)


def test_policy_action_envelope_matches_fixed_planner_carry_targets() -> None:
    from wheel_loader_task.hierarchical_transfer_planner import FixedPlannerConfig
    from wheel_loader_task.two_scoop_local_rl_env_cfg import TwoScoopLocalRLEnvCfg
    from wheel_loader_task.two_scoop_local_rl_obs import HANDOFF_BOOM_RAD

    cfg = TwoScoopLocalRLEnvCfg()
    planner_cfg = FixedPlannerConfig()
    boom_min, boom_max = cfg.boom_target_range
    bucket_min, bucket_max = cfg.bucket_target_range
    min_boom_rad = boom_min + 0.5 * (cfg.policy_min_boom_action + 1.0) * (boom_max - boom_min)
    max_boom_rad = boom_min + 0.5 * (cfg.policy_max_boom_action + 1.0) * (boom_max - boom_min)
    handoff_min_boom_rad = boom_min + 0.5 * (cfg.handoff_min_boom_cmd + 1.0) * (boom_max - boom_min)
    min_bucket_rad = bucket_min + 0.5 * (cfg.policy_min_bucket_action + 1.0) * (
        bucket_max - bucket_min
    )
    min_bucket_rad_later = bucket_min + 0.5 * (cfg.policy_min_bucket_action_later + 1.0) * (
        bucket_max - bucket_min
    )
    max_bucket_rad = bucket_min + 0.5 * (cfg.policy_max_bucket_action + 1.0) * (
        bucket_max - bucket_min
    )
    assert math.isclose(max_boom_rad, planner_cfg.transport_boom_rad, abs_tol=0.005)
    assert math.isclose(min_bucket_rad, planner_cfg.transport_first_bucket_rad, abs_tol=0.005)
    # Unified deep carry curl across all trips (eliminates Trip 1 vs Trip 2+ multimodality).
    assert math.isclose(min_bucket_rad_later, min_bucket_rad, abs_tol=1e-6)
    # Ban apron-seam blade snagging while preserving smooth floor skim on the rising ramp.
    assert -0.130 <= min_boom_rad <= -0.070
    assert 0.340 <= max_bucket_rad <= 0.500
    # Straight-channel steering envelope prevents Trip-2 sideways drift in the narrow pile chute.
    assert 0.0 < cfg.policy_max_abs_steer_action <= 0.25
    # Handoff boom command must stay strictly above HANDOFF_BOOM_RAD (+0.28 rad) to prevent reverse_clear dip.
    assert handoff_min_boom_rad > HANDOFF_BOOM_RAD

