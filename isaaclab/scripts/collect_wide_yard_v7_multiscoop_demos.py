#!/usr/bin/env python3
"""Collect strictly zero-privileged (18-D state + cab-roof RGB) V7 W4 Multi-Scoop Smooth Demos.

Runs the W2 privileged 2D-heightmap RL teacher(s) through REAL continuous 3-cycle short V-cycle
clearing under W4 smooth hydraulics on strictly disjoint training pile seeds (e.g. 2011..2016,
never touching held-out 9000..19999!).

Key scientific advantages over W3 single-scoop demos:
1. Covers REAL physically carved Cycle-2 and Cycle-3 residual / depleted piles (the teacher's
   live 10x12 2D heightmap automatically steers deep into remaining corner mounds!).
2. Records natively smooth hydraulic commands (filtered through V7HydraulicActionFilter with
   Z-bar rack-back protection) so the distilled pure-vision student naturally eliminates flying rocks.
3. Supports optional per-seed rock mass & friction domain randomization (`--physics-dr`) to boost
   generalization across light/slippery and heavy/rough quarry rock piles.
4. Outputs the exact `V7_DEMO_SCHEMA` manifest so episodes merge seamlessly with W3 demos or
   train standalone in `train_wide_yard_v7_act.py` with pile-seed-grouped anti-leakage splits!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

from isaaclab.app import AppLauncher


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-mode", choices=("rl", "heightmap_expert"), default="rl")
    parser.add_argument("--teacher", type=Path, default=None, help="Default W2/W4 RL teacher .pt (required for --teacher-mode rl)")
    parser.add_argument("--twin-peak-teacher", type=Path, default=None, help="Wall-safe W2 RL teacher .pt")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--particles", type=int, default=1600)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument(
        "--episode-budget-s",
        type=float,
        default=None,
        help="Total sim time budget per pile (auto-scales to max(280, 100*cycles) when omitted).",
    )
    parser.add_argument("--quarry-bucket", action="store_true", default=True, help="Use V7 solid quarry rock-bucket asset.")
    parser.add_argument("--legacy-bucket", dest="quarry_bucket", action="store_false")
    parser.add_argument(
        "--fast-cycle-reset",
        action="store_true",
        default=False,
        help="Offline collection speedup: after each physical scoop finishes clear of the bay, transfer ONLY the scooped bucket rocks to the hopper, settle remaining bay rocks 1.5 s, and respawn loader on the apron distribution for Cycle K+1.",
    )
    parser.add_argument(
        "--pile-bank-seeds",
        type=int,
        nargs="+",
        default=[2011, 2012, 2013, 2014, 2015, 2016],
        help="Disjoint training pile seeds (strictly outside 9000..19999 and W3's 2001..2008).",
    )
    parser.add_argument("--modes", nargs="*", default=None)
    parser.add_argument("--physics-dr", action="store_true", default=False, help="Stratify rock mass/friction across seeds.")
    parser.add_argument("--pile-xy-jitter", action="store_true", default=False, help="Add safe random bay-clamped XY shift per seed/mode.")
    parser.add_argument("--min-cycle1-mass-kg", type=float, default=300.0)
    parser.add_argument("--min-residual-mass-kg", type=float, default=200.0)
    parser.add_argument("--min-wall-clearance-m", type=float, default=-0.02)
    parser.add_argument("--reset-flush-frames", type=int, default=16)
    parser.add_argument("--jpeg-quality", type=int, default=92)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    args.enable_cameras = True
    return args


def _t(x: Any):
    return x.torch if hasattr(x, "torch") else x


def _shoemake_quats_xyzw(count: int, seed_offset: int, device):
    import torch

    idx = torch.arange(count, dtype=torch.float32, device=device) + float(seed_offset)
    u1 = torch.remainder(idx * 0.61803398875 + 0.13, 1.0)
    u2 = torch.remainder(idx * 0.75487766625 + 0.37, 1.0) * (2.0 * math.pi)
    u3 = torch.remainder(idx * 0.56984029099 + 0.71, 1.0) * (2.0 * math.pi)
    s1 = torch.sqrt(torch.clamp(1.0 - u1, min=0.0))
    s2 = torch.sqrt(torch.clamp(u1, min=0.0))
    return torch.stack(
        (s1 * torch.sin(u2), s1 * torch.cos(u2), s2 * torch.sin(u3), s2 * torch.cos(u3)),
        dim=-1,
    )


def _load_rl_actor(policy_path: Path, device: str):
    import torch
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    ckpt = torch.load(str(policy_path), map_location=device, weights_only=False)
    state_dict = ckpt.get("actor_state_dict") or ckpt.get("model_state_dict")
    if state_dict is None:
        raise KeyError(f"Checkpoint {policy_path} has neither actor_state_dict nor model_state_dict.")
    obs_dim = int(ckpt.get("obs_dim", 275))
    hidden_dims = list(ckpt.get("hidden_dims", [512, 256, 128]))
    activation = str(ckpt.get("activation", "elu"))
    obs_norm = bool(ckpt.get("obs_normalization", True))
    if "hidden_dims" not in ckpt:
        inferred = []
        idx = 0
        while f"mlp.{idx}.weight" in state_dict:
            w = state_dict[f"mlp.{idx}.weight"]
            inferred.append(int(w.shape[0]))
            idx += 2
        if len(inferred) >= 2:
            hidden_dims = inferred[:-1]

    sample_obs = TensorDict({"policy": torch.zeros((1, obs_dim), device=device)}, batch_size=[1])
    actor = MLPModel(
        obs=sample_obs,
        obs_groups={"actor": ["policy"]},
        obs_set="actor",
        output_dim=4,
        hidden_dims=hidden_dims,
        activation=activation,
        obs_normalization=obs_norm,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.1, "std_type": "scalar"},
    ).to(device)
    actor.load_state_dict(state_dict, strict=True)
    actor.eval()
    return actor


def main() -> None:
    args = _parse_args()
    isaaclab_dir = Path(__file__).resolve().parents[1]
    if str(isaaclab_dir) not in sys.path:
        sys.path.insert(0, str(isaaclab_dir))

    from wide_yard_v7_act import (
        ACTION_DIM,
        CONTROL_HZ,
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        STATE_DIM,
        V7_DEMO_SCHEMA,
        assert_not_held_out_seed,
        build_v7_vision_contract,
        encode_rgb_jpeg,
        sha256_file,
    )

    for s in args.pile_bank_seeds:
        assert_not_held_out_seed(int(s))

    out_dir = args.output_dir.resolve()
    ep_dir = out_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    launcher = AppLauncher(args)
    simulation_app = launcher.app

    import numpy as np
    import torch
    from tensordict import TensorDict

    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext

    from wheel_loader_task.wide_yard_v7_layout import (
        ALL_PILE_MODES,
        BAY_BACK_X_M,
        BAY_FRONT_X_M,
        BAY_INNER_HALF_WIDTH_M,
        generate_pile_positions,
    )
    from wheel_loader_task.wide_yard_v7_multiscoop_contract import (
        V7MultiScoopContract,
        V7_MULTISCOOP_MIN_UPRIGHT_Z,
        V7_MULTISCOOP_YARD_X_BOUNDS,
        V7_MULTISCOOP_YARD_Y_BOUNDS,
        compute_hopper_chassis_clearance_m,
        compute_hopper_delivered_rocks,
    )
    from wheel_loader_task.wide_yard_v7_obs import (
        build_v7_privileged_obs,
        compute_bay_wall_clearance_torch,
        compute_bucket_containment_torch,
        compute_pile_heightmap_torch,
        heightmap_cell_centers_torch,
        particle_masses_tensor,
        quat_rotate_inverse_torch,
        quat_to_yaw_torch,
        quat_up_z_torch,
    )
    from wheel_loader_task.wide_yard_v7_scene_cfg import make_v7_sim_cfg
    from wheel_loader_task.wide_yard_v7_smooth_control import (
        V7HydraulicActionFilter,
        V7_BOOM_RANGE,
        V7_BUCKET_RANGE,
        V7_SMOOTH_HYDRAULIC_CFG,
        V7_STEER_RANGE,
        V7_WHEEL_RANGE,
        norm_to_phys,
    )
    from wheel_loader_task.wide_yard_v7_vcycle_planner import (
        V7PhysicalCommand,
        V7VCyclePlannerConfig,
        V7VCycleSnapshot,
        V7VCycleStage,
        WideYardV7VCyclePlanner,
    )
    from wheel_loader_task.wide_yard_v7_heightmap_teacher import (
        V7_QUARRY_CLEARING_TEACHER_CFG,
        WideYardV7HeightmapMultiScoopTeacher,
    )
    from wheel_loader_task.wide_yard_v7_vision_contract import V7EntryLocalOdomTracker
    from wheel_loader_task.wide_yard_v7_vision_scene_cfg import build_wide_yard_v7_vision_scene_cfg

    contract = build_v7_vision_contract()
    if args.teacher_mode == "rl":
        if args.teacher is None:
            raise ValueError("--teacher is required when --teacher-mode rl.")
        teacher_path = args.teacher.resolve()
        teacher_sha = sha256_file(teacher_path)
        default_actor = _load_rl_actor(teacher_path, device="cuda:0")
        twin_path = args.twin_peak_teacher.resolve() if args.twin_peak_teacher is not None else None
        twin_sha = sha256_file(twin_path) if twin_path is not None else teacher_sha
        twin_actor = _load_rl_actor(twin_path, device="cuda:0") if twin_path is not None else default_actor
        hm_teacher = None
    else:
        teacher_path = Path(__file__).resolve().parents[1] / "wheel_loader_task" / "wide_yard_v7_heightmap_teacher.py"
        teacher_sha = sha256_file(teacher_path)
        twin_path = None
        twin_sha = teacher_sha
        default_actor = None
        twin_actor = None
        hm_teacher = WideYardV7HeightmapMultiScoopTeacher(
            cfg=V7_QUARRY_CLEARING_TEACHER_CFG if args.quarry_bucket else None
        )

    eval_modes = tuple(args.modes) if args.modes else ALL_PILE_MODES
    ep_budget_s = (
        float(args.episode_budget_s)
        if args.episode_budget_s is not None
        else max(280.0, 100.0 * float(args.cycles))
    )
    dt = 1.0 / 120.0
    decimation = 12
    step_dt = dt * decimation
    sim = SimulationContext(make_v7_sim_cfg(dt=dt, render_interval=decimation, device="cuda:0", high_particle_budget=True))
    scene_cfg = build_wide_yard_v7_vision_scene_cfg(
        num_envs=1,
        particle_count=int(args.particles),
        pile_mode=eval_modes[0],
        seed=int(args.pile_bank_seeds[0]),
        env_spacing=34.0,
        replicate_physics=True,
        clone_in_fabric=True,
        use_quarry_spill_guard_bucket=bool(args.quarry_bucket),
    )
    scene_cfg.loader.actuators["boom"].joint_velocity_limit = 0.28 if args.quarry_bucket else 0.30
    scene_cfg.loader.actuators["bucket"].joint_velocity_limit = 0.60 if args.quarry_bucket else 0.85
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    loader = scene["loader"]
    gravel = scene["gravel"]
    policy_cam = scene["policy_camera"]

    wheel_joint_ids, _ = loader.find_joints([".*_wheel_joint"])
    steering_joint_ids, _ = loader.find_joints(["articulation_joint"])
    boom_joint_ids, _ = loader.find_joints(["boom_lift_joint"])
    bucket_joint_ids, _ = loader.find_joints(["bucket_tilt_joint"])
    pos_joint_ids = steering_joint_ids + boom_joint_ids + bucket_joint_ids
    wheel_names = [loader.joint_names[i] for i in wheel_joint_ids]
    left_cols = tuple(i for i, n in enumerate(wheel_names) if "left" in n)
    right_cols = tuple(i for i, n in enumerate(wheel_names) if "right" in n)
    bucket_body_id = loader.find_bodies(["bucket_link"])[0][0]
    front_body_id = loader.find_bodies(["front_chassis_link"])[0][0]

    device = sim.device
    num_rocks = int(gravel.num_bodies)
    base_masses_t = particle_masses_tensor(num_rocks, device)
    base_physx_mass_t = _t(gravel.data.body_mass).clone()
    _rv_init = getattr(gravel, "root_view", None)
    base_physx_inertia_np = (
        np.asarray(
            _rv_init.get_inertias().numpy() if hasattr(_rv_init.get_inertias(), "numpy") else _rv_init.get_inertias(),
            dtype=np.float32,
        ).copy()
        if (_rv_init is not None and hasattr(_rv_init, "get_inertias"))
        else None
    )
    cell_centers_xy = heightmap_cell_centers_torch(device)
    env_ids = torch.tensor([0], dtype=torch.long, device=device)
    env_origin = _t(scene.env_origins)[0]

    def _apply_targets(cmd: V7PhysicalCommand) -> None:
        steer = float(cmd.steer_rad)
        turn = max(-1.0, min(1.0, steer / 0.48))
        gain = 0.35
        w_arr = [float(cmd.wheel_vel_rad_s)] * 4
        for c in left_cols:
            w_arr[c] = max(-3.6, min(3.6, w_arr[c] * (1.0 - gain * turn)))
        for c in right_cols:
            w_arr[c] = max(-3.6, min(3.6, w_arr[c] * (1.0 + gain * turn)))
        loader.set_joint_velocity_target_index(
            target=torch.tensor([w_arr], dtype=torch.float32, device=device),
            joint_ids=wheel_joint_ids,
        )
        loader.set_joint_position_target_index(
            target=torch.tensor([[steer, float(cmd.boom_rad), float(cmd.bucket_rad)]], dtype=torch.float32, device=device),
            joint_ids=pos_joint_ids,
        )

    def _step_interp(prev_cmd: V7PhysicalCommand, curr_cmd: V7PhysicalCommand) -> None:
        for sub in range(decimation):
            a = float(sub + 1) / float(decimation)
            sc = V7PhysicalCommand(
                wheel_vel_rad_s=prev_cmd.wheel_vel_rad_s + a * (curr_cmd.wheel_vel_rad_s - prev_cmd.wheel_vel_rad_s),
                steer_rad=prev_cmd.steer_rad + a * (curr_cmd.steer_rad - prev_cmd.steer_rad),
                boom_rad=prev_cmd.boom_rad + a * (curr_cmd.boom_rad - prev_cmd.boom_rad),
                bucket_rad=prev_cmd.bucket_rad + a * (curr_cmd.bucket_rad - prev_cmd.bucket_rad),
                dump_valve_fast=curr_cmd.dump_valve_fast,
            )
            _apply_targets(sc)
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(dt=dt)

    # Stratified rock physics regimes when --physics-dr is enabled (kept strictly inside DR envelope,
    # distinct from held-out stress extremes 0.70x / 1.45x!).
    dr_regimes = [
        ("nominal", 1.00, 0.82, 0.68),
        ("light_med", 0.78, 0.55, 0.44),
        ("heavy_med", 1.32, 0.96, 0.82),
    ]

    episodes_meta: list[dict[str, Any]] = []
    attempts_total = 0
    rejected_total = 0
    t_start = time.perf_counter()
    rng = np.random.default_rng(20261224)

    with torch.inference_mode():
        for seed_idx, bank_seed in enumerate(args.pile_bank_seeds):
            bank_seed = int(bank_seed)
            if args.physics_dr:
                reg_name, m_scale, sf, df = dr_regimes[seed_idx % len(dr_regimes)]
            else:
                reg_name, m_scale, sf, df = ("nominal", 1.00, 0.82, 0.68)

            eff_masses_t = base_masses_t * float(m_scale)
            eff_masses_np = eff_masses_t.detach().cpu().numpy()
            gravel.set_masses_index(masses=base_physx_mass_t * float(m_scale))
            rv = getattr(gravel, "root_view", None)
            if rv is not None and base_physx_inertia_np is not None and hasattr(rv, "set_inertias"):
                import warp as wp

                scaled_i = np.ascontiguousarray(base_physx_inertia_np * float(m_scale), dtype=np.float32)
                rv.set_inertias(
                    wp.array(scaled_i, device="cpu"),
                    indices=wp.array(np.arange(scaled_i.shape[0], dtype=np.int32), device="cpu"),
                )
            if rv is not None and hasattr(rv, "get_material_properties") and hasattr(rv, "set_material_properties"):
                import warp as wp

                cur_mat = rv.get_material_properties().numpy() if hasattr(rv.get_material_properties(), "numpy") else np.asarray(rv.get_material_properties())
                new_mat = cur_mat.astype(np.float32, copy=True)
                new_mat[..., 0] = float(sf)
                new_mat[..., 1] = float(df)
                rv.set_material_properties(
                    wp.array(new_mat, device="cpu"),
                    wp.array(np.arange(new_mat.shape[0], dtype=np.int32), device="cpu"),
                )

            print(
                f"[v7_w4_collect] seed={bank_seed} ({seed_idx + 1}/{len(args.pile_bank_seeds)}) "
                f"phys={reg_name} (mass x{m_scale:.2f}, mu={sf:.2f}/{df:.2f})",
                flush=True,
            )

            for mode_name in eval_modes:
                slot_idx = ALL_PILE_MODES.index(mode_name)
                pile_seed = bank_seed * 1009 + slot_idx * 37
                pts = generate_pile_positions(num_rocks, mode=mode_name, seed=pile_seed)
                pos_t = torch.tensor(pts, dtype=torch.float32, device=device)
                quat_t = _shoemake_quats_xyzw(num_rocks, seed_offset=slot_idx * 13, device=device)
                rock_poses = torch.zeros((1, num_rocks, 7), dtype=torch.float32, device=device)
                rock_poses[0, :, :3] = pos_t + env_origin.unsqueeze(0)
                rock_poses[0, :, 3:] = quat_t
                zero_rock_vel = torch.zeros((1, num_rocks, 6), dtype=torch.float32, device=device)

                # Settle pile 2.5 s with loader parked away.
                park_pose = _t(loader.data.default_root_pose).clone()
                park_pose[0, 0] = -4.20 + env_origin[0]
                park_pose[0, 1] = 0.0 + env_origin[1]
                park_pose[0, 2] = 0.82 + env_origin[2]
                park_pose[0, 3:] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device)
                zero_rvel = torch.zeros((1, 6), dtype=torch.float32, device=device)
                park_jpos = _t(loader.data.default_joint_pos).clone()
                park_jpos[0, steering_joint_ids[0]] = 0.0
                park_jpos[0, boom_joint_ids[0]] = 0.05
                park_jpos[0, bucket_joint_ids[0]] = 0.45
                zero_jvel = torch.zeros_like(park_jpos)

                loader.write_root_pose_to_sim_index(root_pose=park_pose, env_ids=env_ids)
                loader.write_root_velocity_to_sim_index(root_velocity=zero_rvel, env_ids=env_ids)
                loader.write_joint_position_to_sim_index(position=park_jpos, env_ids=env_ids)
                loader.write_joint_velocity_to_sim_index(velocity=zero_jvel, env_ids=env_ids)
                gravel.write_body_pose_to_sim_index(body_poses=rock_poses, env_ids=env_ids)
                gravel.write_body_com_velocity_to_sim_index(body_velocities=zero_rock_vel, env_ids=env_ids)
                for _ in range(25 * decimation):
                    _apply_targets(V7PhysicalCommand(0.0, 0.0, 0.05, 0.45))
                    scene.write_data_to_sim()
                    sim.step(render=False)
                    scene.update(dt=dt)

                if args.pile_xy_jitter:
                    settled_p = _t(gravel.data.body_pose_w).clone()
                    local_xyz = settled_p[0, :, :3] - env_origin.unsqueeze(0)
                    dx_j = float(rng.uniform(-0.28, 0.28))
                    dy_j = float(rng.uniform(-0.32, 0.32))
                    dx_c = max(
                        (BAY_FRONT_X_M + 0.14) - float(local_xyz[:, 0].min().item()),
                        min((BAY_BACK_X_M - 0.16) - float(local_xyz[:, 0].max().item()), dx_j),
                    )
                    dy_c = max(
                        (-BAY_INNER_HALF_WIDTH_M + 0.16) - float(local_xyz[:, 1].min().item()),
                        min((BAY_INNER_HALF_WIDTH_M - 0.16) - float(local_xyz[:, 1].max().item()), dy_j),
                    )
                    settled_p[0, :, 0] += dx_c
                    settled_p[0, :, 1] += dy_c
                    gravel.write_body_pose_to_sim_index(body_poses=settled_p, env_ids=env_ids)
                    gravel.write_body_com_velocity_to_sim_index(body_velocities=zero_rock_vel, env_ids=env_ids)

                # Spawn loader with slight continuous random apron jitter for Cycle 1.
                sx = float(rng.uniform(-3.40, -2.80))
                sy = float(rng.uniform(-0.42, 0.42))
                syaw = float(rng.uniform(-0.07, 0.07))
                sp_pose = park_pose.clone()
                sp_pose[0, 0] = sx + env_origin[0]
                sp_pose[0, 1] = sy + env_origin[1]
                sp_pose[0, 2] = 0.82 + env_origin[2]
                sp_pose[0, 3] = 0.0
                sp_pose[0, 4] = 0.0
                sp_pose[0, 5] = math.sin(0.5 * syaw)
                sp_pose[0, 6] = math.cos(0.5 * syaw)
                sp_jpos = park_jpos.clone()
                sp_jpos[0, boom_joint_ids[0]] = -0.10
                sp_jpos[0, bucket_joint_ids[0]] = 0.45
                loader.write_root_pose_to_sim_index(root_pose=sp_pose, env_ids=env_ids)
                loader.write_root_velocity_to_sim_index(root_velocity=zero_rvel, env_ids=env_ids)
                loader.write_joint_position_to_sim_index(position=sp_jpos, env_ids=env_ids)
                loader.write_joint_velocity_to_sim_index(velocity=zero_jvel, env_ids=env_ids)
                gravel.write_body_com_velocity_to_sim_index(body_velocities=zero_rock_vel, env_ids=env_ids)
                _apply_targets(V7PhysicalCommand(0.0, 0.0, -0.10, 0.45))
                scene.write_data_to_sim()
                scene.update(dt=0.0)

                planner = WideYardV7VCyclePlanner(
                    cfg=V7VCyclePlannerConfig(target_cycles=int(args.cycles), episode_budget_s=ep_budget_s),
                    contract=V7MultiScoopContract(target_cycles=int(args.cycles), episode_budget_s=ep_budget_s),
                )
                odom = V7EntryLocalOdomTracker()
                hyd_filter = V7HydraulicActionFilter(V7_SMOOTH_HYDRAULIC_CFG)
                prev_phys_cmd = V7PhysicalCommand(0.0, 0.0, -0.10, 0.45)
                prev_rl_action_t = torch.zeros((1, 4), dtype=torch.float32, device=device)

                states_buf: list[np.ndarray] = []
                actions_buf: list[np.ndarray] = []
                jpegs_buf: list[bytes] = []
                scoop_step_i = 0
                cycle_min_wall_clr = 5.0
                cycle_max_mass = 0.0
                cycle_peak_steer = 0.0
                cycle_cut_lip_y = 0.0
                cycle_spawn = (sx, sy, syaw)
                first_cam_after_reset = True
                fast_hopper_placed = 0

                for _step_i in range(int(round(ep_budget_s * 10.0)) + 10):
                    if planner.is_done:
                        break
                    entering_scoop = planner.just_entered_scoop
                    if entering_scoop:
                        states_buf = []
                        actions_buf = []
                        jpegs_buf = []
                        scoop_step_i = 0
                        cycle_min_wall_clr = 5.0
                        cycle_max_mass = 0.0
                        cycle_peak_steer = 0.0
                        cycle_cut_lip_y = 0.0
                        prev_rl_action_t.zero_()
                        first_cam_after_reset = True
                        if hm_teacher is not None:
                            hm_teacher.reset()

                    # Read loader & rock tensors.
                    root_pos_local_t = _t(loader.data.root_pos_w) - env_origin.unsqueeze(0)
                    root_quat_t = _t(loader.data.root_quat_w)
                    front_quat_t = _t(loader.data.body_quat_w)[:, front_body_id]
                    root_lin_w = _t(loader.data.root_lin_vel_w)
                    root_ang_w = _t(loader.data.root_ang_vel_w)
                    lin_b = quat_rotate_inverse_torch(root_quat_t, root_lin_w)
                    ang_b = quat_rotate_inverse_torch(root_quat_t, root_ang_w)
                    rear_yaw = float(quat_to_yaw_torch(root_quat_t)[0].item())
                    front_yaw = float(quat_to_yaw_torch(front_quat_t)[0].item())
                    upright_z = float(quat_up_z_torch(root_quat_t)[0].item())

                    jpos = _t(loader.data.joint_pos)
                    jvel = _t(loader.data.joint_vel)
                    st_p = jpos[:, steering_joint_ids[0]]
                    bm_p = jpos[:, boom_joint_ids[0]]
                    bk_p = jpos[:, bucket_joint_ids[0]]
                    st_v = jvel[:, steering_joint_ids[0]]
                    bm_v = jvel[:, boom_joint_ids[0]]
                    bk_v = jvel[:, bucket_joint_ids[0]]
                    w_v = jvel[:, wheel_joint_ids]
                    l_v = w_v[:, left_cols].mean(dim=-1)
                    r_v = w_v[:, right_cols].mean(dim=-1)
                    w_mean = 0.5 * (l_v + r_v)
                    w_diff = r_v - l_v

                    rx = float(root_pos_local_t[0, 0].item())
                    ry = float(root_pos_local_t[0, 1].item())
                    rz = float(root_pos_local_t[0, 2].item())
                    speed_xy = float(math.hypot(float(root_lin_w[0, 0].item()), float(root_lin_w[0, 1].item())))

                    if entering_scoop:
                        odom.reset((rx, ry), rear_yaw)
                        cycle_spawn = (rx, ry, rear_yaw)
                        hyd_filter.reset(
                            wheel_vel=float(w_mean[0].item()),
                            steer_pos=float(st_p[0].item()),
                            boom_pos=float(bm_p[0].item()),
                            bucket_pos=float(bk_p[0].item()),
                        )

                    state_18 = odom.build_state_18(
                        root_xy=(rx, ry),
                        root_yaw_rad=rear_yaw,
                        lin_vel_b_xy=(float(lin_b[0, 0].item()), float(lin_b[0, 1].item())),
                        ang_vel_bz=float(ang_b[0, 2].item()),
                        steer_pos=float(st_p[0].item()),
                        boom_pos=float(bm_p[0].item()),
                        bucket_pos=float(bk_p[0].item()),
                        steer_vel=float(st_v[0].item()),
                        boom_vel=float(bm_v[0].item()),
                        bucket_vel=float(bk_v[0].item()),
                        wheel_vel_mean=float(w_mean[0].item()),
                        wheel_vel_diff=float(w_diff[0].item()),
                        elapsed_s=float(scoop_step_i) * step_dt,
                    )

                    rock_pos_t = _t(gravel.data.body_pos_w) - env_origin.view(1, 1, 3)
                    rock_vel_t = _t(gravel.data.body_lin_vel_w)
                    bkt_pos_t = _t(loader.data.body_pos_w)[:, bucket_body_id] - env_origin.unsqueeze(0)
                    bkt_quat_t = _t(loader.data.body_quat_w)[:, bucket_body_id]

                    cont_t, _cnt_t, mass_t, lip_t = compute_bucket_containment_torch(
                        rock_pos_t, bkt_pos_t, bkt_quat_t, eff_masses_t
                    )
                    wclr_t, _ = compute_bay_wall_clearance_torch(bkt_pos_t, bkt_quat_t)

                    rock_pos_np = rock_pos_t[0].detach().cpu().numpy()
                    rock_vel_np = rock_vel_t[0].detach().cpu().numpy()
                    cont_np = cont_t[0].detach().cpu().numpy().astype(bool)
                    stable_mask, _scnt, stable_mass_kg = compute_hopper_delivered_rocks(
                        rock_pos_np, rock_vel_np, eff_masses_np, exclude_mask=cont_np
                    )
                    stable_ids = frozenset(int(i) for i in np.nonzero(stable_mask)[0].tolist())
                    hopper_clr = compute_hopper_chassis_clearance_m(rx, ry, rear_yaw, front_yaw)

                    x_lo, x_hi = V7_MULTISCOOP_YARD_X_BOUNDS
                    y_lo, y_hi = V7_MULTISCOOP_YARD_Y_BOUNDS
                    safety = {
                        "loader_flipped": bool(upright_z < V7_MULTISCOOP_MIN_UPRIGHT_Z),
                        "loader_oob": bool(rx < x_lo or rx > x_hi or ry < y_lo or ry > y_hi or rz < -0.5 or rz > 4.5),
                        "hopper_collision": bool(hopper_clr <= 0.0),
                        "non_finite": False,
                    }
                    snap = V7VCycleSnapshot(
                        root_x_m=rx,
                        root_y_m=ry,
                        root_speed_m_s=speed_xy,
                        rear_heading_rad=rear_yaw,
                        front_heading_rad=front_yaw,
                        steering_rad=float(st_p[0].item()),
                        boom_rad=float(bm_p[0].item()),
                        bucket_rad=float(bk_p[0].item()),
                        wheel_vel_mean=float(w_mean[0].item()),
                        contained_mass_kg=float(mass_t[0].item()),
                        bay_wall_clearance_m=float(wclr_t[0].item()),
                        hopper_chassis_clearance_m=hopper_clr,
                        scoop_odom_max_dx_m=float(odom.max_dx_m),
                        stable_hopper_ids=stable_ids,
                        stable_hopper_mass_kg=stable_mass_kg,
                        safety_flags=safety,
                    )

                    scoop_phys_cmd: V7PhysicalCommand | None = None
                    if planner.stage == V7VCycleStage.EXECUTE_SCOOP:
                        # Capture onboard cab-roof RGB (strictly flush on fresh reset!).
                        if first_cam_after_reset:
                            for _ in range(int(args.reset_flush_frames)):
                                sim.render()
                            first_cam_after_reset = False
                        else:
                            sim.render()
                        policy_cam.update(dt=0.0, force_recompute=True)
                        raw_rgb = _t(policy_cam.data.output["rgb"])[0, ..., :3].detach().cpu().numpy()
                        if raw_rgb.dtype != np.uint8:
                            sc_f = 255.0 if float(np.nanmax(raw_rgb)) <= 1.5 else 1.0
                            raw_rgb = np.clip(raw_rgb * sc_f, 0.0, 255.0).astype(np.uint8)
                        cab_rgb = np.ascontiguousarray(raw_rgb)

                        if hm_teacher is not None:
                            use_wall_safe = False
                            raw_act_np = hm_teacher.act_normalized(
                                rock_pos_local=rock_pos_np,
                                rock_masses_kg=eff_masses_np,
                                contained_mask=cont_np,
                                contained_mass_kg=float(snap.contained_mass_kg),
                                root_x=rx,
                                root_y=ry,
                                front_yaw=front_yaw,
                                lip_x=float(lip_t[0, 0].item()),
                                lip_y=float(lip_t[0, 1].item()),
                                boom_rad=snap.boom_rad,
                                bucket_rad=snap.bucket_rad,
                                bay_wall_clearance_m=snap.bay_wall_clearance_m,
                            )
                        else:
                            # Build LIVE 2D heightmap privileged observation for W2/W4 RL teacher!
                            h_norm, d_norm, summary_8d, _ = compute_pile_heightmap_torch(
                                rock_pos_local=rock_pos_t,
                                particle_masses=base_masses_t,
                                lip_pos_local=lip_t,
                                exclude_mask=cont_t,
                                cell_centers_xy=cell_centers_xy,
                            )
                            hold_frac_t = torch.tensor(
                                [min(1.0, float(planner._scoop_hold_steps) / 5.0)], device=device
                            )
                            rem_frac_t = torch.tensor(
                                [max(0.0, 1.0 - float(scoop_step_i) / 220.0)], device=device
                            )
                            priv_obs = build_v7_privileged_obs(
                                root_pos_local=root_pos_local_t,
                                root_quat_wxyz=root_quat_t,
                                root_lin_vel_b=lin_b,
                                root_ang_vel_b=ang_b,
                                front_quat_wxyz=front_quat_t,
                                lip_pos_local=lip_t,
                                steer_pos=st_p,
                                boom_pos=bm_p,
                                bucket_pos=bk_p,
                                steer_vel=st_v,
                                boom_vel=bm_v,
                                bucket_vel=bk_v,
                                wheel_vel_mean=w_mean,
                                wheel_vel_diff=w_diff,
                                contained_mass_kg=mass_t,
                                hold_frac=hold_frac_t,
                                rem_time_frac=rem_frac_t,
                                prev_actions=prev_rl_action_t,
                                height_norm=h_norm,
                                density_norm=d_norm,
                                summary_8d=summary_8d,
                            )

                            use_wall_safe = (mode_name == "twin_peak_residual") or (planner.cycle_index >= 2)
                            actor = twin_actor if use_wall_safe else default_actor
                            assert actor is not None
                            td = TensorDict({"policy": priv_obs}, batch_size=[1])
                            raw_act_t = torch.clamp(actor(td, stochastic_output=False), -1.0, 1.0)
                            raw_act_np = raw_act_t[0].detach().cpu().numpy().astype(np.float32)

                        # Filter through W4 smooth hydraulic proportional-valve + Z-bar guard,
                        # and RECORD the smooth action so the vision student learns smooth scooping natively!
                        smooth_act_np = hyd_filter.filter_normalized_action(
                            raw_act_np,
                            boom_pos=snap.boom_rad,
                            bucket_pos=snap.bucket_rad,
                            steer_pos=snap.steering_rad,
                            wheel_vel=snap.wheel_vel_mean,
                        )
                        prev_rl_action_t[0] = torch.from_numpy(smooth_act_np).to(device)

                        states_buf.append(state_18)
                        actions_buf.append(smooth_act_np)
                        jpegs_buf.append(encode_rgb_jpeg(cab_rgb, quality=int(args.jpeg_quality)))

                        if snap.contained_mass_kg > cycle_max_mass:
                            cycle_max_mass = snap.contained_mass_kg
                            cycle_cut_lip_y = float(lip_t[0, 1].item())
                        cycle_min_wall_clr = min(cycle_min_wall_clr, snap.bay_wall_clearance_m)
                        cycle_peak_steer = max(cycle_peak_steer, abs(snap.steering_rad))

                        scoop_phys_cmd = V7PhysicalCommand(
                            wheel_vel_rad_s=norm_to_phys(float(smooth_act_np[0]), V7_WHEEL_RANGE),
                            steer_rad=norm_to_phys(float(smooth_act_np[1]), V7_STEER_RANGE),
                            boom_rad=norm_to_phys(float(smooth_act_np[2]), V7_BOOM_RANGE),
                            bucket_rad=norm_to_phys(float(smooth_act_np[3]), V7_BUCKET_RANGE),
                            dump_valve_fast=False,
                        )
                        scoop_step_i += 1

                    cur_cycle = planner.cycle_index
                    cmd = planner.step(snap, scoop_cmd=scoop_phys_cmd)
                    if planner.just_finished_scoop:
                        attempts_total += 1
                        min_req = float(args.min_cycle1_mass_kg) if cur_cycle == 1 else float(args.min_residual_mass_kg)
                        scooped_kg = float(snap.contained_mass_kg)
                        wall_ok = cycle_min_wall_clr >= float(args.min_wall_clearance_m)
                        if len(states_buf) >= 20 and scooped_kg >= min_req and wall_ok:
                            ep_idx = len(episodes_meta)
                            rel_file = f"episodes/ep_{ep_idx:04d}_{mode_name}_c{cur_cycle}_s{bank_seed}.npz"
                            np.savez_compressed(
                                out_dir / rel_file,
                                state=np.stack(states_buf, axis=0).astype(np.float32),
                                action=np.stack(actions_buf, axis=0).astype(np.float32),
                                rgb_jpeg=np.array(jpegs_buf, dtype=object),
                            )
                            used_t_name = twin_path.name if (use_wall_safe and twin_path is not None) else teacher_path.name
                            used_t_sha = twin_sha if use_wall_safe else teacher_sha
                            episodes_meta.append(
                                {
                                    "episode_index": ep_idx,
                                    "file": rel_file,
                                    "pile_bank_seed": bank_seed,
                                    "pile_mode": mode_name,
                                    "cycle_index": int(cur_cycle),
                                    "physics_regime": reg_name,
                                    "rock_mass_scale": round(float(m_scale), 3),
                                    "smooth_hydraulics": True,
                                    "spawn_x": round(cycle_spawn[0], 4),
                                    "spawn_y": round(cycle_spawn[1], 4),
                                    "spawn_yaw": round(cycle_spawn[2], 4),
                                    "frames": len(states_buf),
                                    "succeeded": True,
                                    "wall_safe": bool(cycle_min_wall_clr >= 0.0),
                                    "final_mass_kg": round(scooped_kg, 2),
                                    "max_mass_kg": round(cycle_max_mass, 2),
                                    "peak_abs_steer_deg": round(math.degrees(cycle_peak_steer), 2),
                                    "cut_lip_y_m": round(cycle_cut_lip_y, 3),
                                    "min_wall_clearance_m": round(cycle_min_wall_clr, 3),
                                    "teacher_name": used_t_name,
                                    "teacher_sha256": used_t_sha,
                                }
                            )
                            print(
                                f"  [KEPT ep{ep_idx:03d}] s={bank_seed} {mode_name:18s} c{cur_cycle} "
                                f"mass={scooped_kg:5.1f}kg cut_y={cycle_cut_lip_y:+.2f}m "
                                f"clr={cycle_min_wall_clr:+.2f}m T={len(states_buf)}",
                                flush=True,
                            )
                        else:
                            rejected_total += 1
                            print(
                                f"  [DROP] s={bank_seed} {mode_name:18s} c{cur_cycle} "
                                f"mass={scooped_kg:5.1f}kg (<{min_req:.0f}) clr={cycle_min_wall_clr:+.2f}m",
                                flush=True,
                            )

                        if args.fast_cycle_reset:
                            if cur_cycle >= int(args.cycles):
                                break
                            # Offline collection speedup: transfer ONLY the physically scooped bucket
                            # rocks (cont_t == True) cleanly into the receiving hopper, respawn loader
                            # on the realistic apron return pose distribution, settle remaining bay
                            # rocks 1.5 s to static repose, and immediately start Cycle K+1!
                            cur_rock_poses = _t(gravel.data.body_pose_w).clone()
                            cur_rock_vels = _t(gravel.data.body_lin_vel_w).clone()
                            scooped_indices = torch.nonzero(cont_t[0], as_tuple=False).squeeze(-1)
                            n_sc = int(scooped_indices.numel())
                            if n_sc > 0:
                                idx_range = torch.arange(
                                    fast_hopper_placed,
                                    fast_hopper_placed + n_sc,
                                    device=device,
                                    dtype=torch.long,
                                )
                                fast_hopper_placed += n_sc
                                cols, rows = 12, 10
                                layer = idx_range // (cols * rows)
                                rem_i = idx_range % (cols * rows)
                                r_i = rem_i // cols
                                c_i = rem_i % cols
                                hx = 0.15 + c_i.to(torch.float32) * 0.26
                                hy = -9.05 + r_i.to(torch.float32) * 0.27
                                hz = 0.20 + layer.to(torch.float32) * 0.24
                                cur_rock_poses[0, scooped_indices, 0] = hx + env_origin[0]
                                cur_rock_poses[0, scooped_indices, 1] = hy + env_origin[1]
                                cur_rock_poses[0, scooped_indices, 2] = hz + env_origin[2]
                            gravel.write_body_pose_to_sim_index(body_poses=cur_rock_poses, env_ids=env_ids)
                            gravel.write_body_com_velocity_to_sim_index(body_velocities=zero_rock_vel, env_ids=env_ids)

                            # Respawn loader on exact apron return pose distribution for Cycle K+1.
                            nsx = float(rng.uniform(-3.38, -2.85))
                            nsy = float(rng.uniform(-0.34, 0.34))
                            nsyaw = float(rng.uniform(-0.065, 0.065))
                            nsp = park_pose.clone()
                            nsp[0, 0] = nsx + env_origin[0]
                            nsp[0, 1] = nsy + env_origin[1]
                            nsp[0, 2] = 0.82 + env_origin[2]
                            nsp[0, 3] = 0.0
                            nsp[0, 4] = 0.0
                            nsp[0, 5] = math.sin(0.5 * nsyaw)
                            nsp[0, 6] = math.cos(0.5 * nsyaw)
                            loader.write_root_pose_to_sim_index(root_pose=nsp, env_ids=env_ids)
                            loader.write_root_velocity_to_sim_index(root_velocity=zero_rvel, env_ids=env_ids)
                            loader.write_joint_position_to_sim_index(position=sp_jpos, env_ids=env_ids)
                            loader.write_joint_velocity_to_sim_index(velocity=zero_jvel, env_ids=env_ids)
                            prev_phys_cmd = V7PhysicalCommand(0.0, 0.0, -0.10, 0.45)
                            for _ in range(15 * decimation):
                                _apply_targets(prev_phys_cmd)
                                scene.write_data_to_sim()
                                sim.step(render=False)
                                scene.update(dt=dt)
                            # Advance planner directly to Cycle K+1 EXECUTE_SCOOP!
                            planner.cycle_index = cur_cycle + 1
                            planner._enter_stage(
                                V7VCycleStage.EXECUTE_SCOOP,
                                note=f"fast_reset_for_cycle_{cur_cycle + 1}",
                            )
                            continue

                    if cmd is None:
                        break
                    _step_interp(prev_phys_cmd, cmd)
                    prev_phys_cmd = cmd

    total_frames = sum(int(ep["frames"]) for ep in episodes_meta)
    by_cycle = {}
    for c in range(1, int(args.cycles) + 1):
        sub = [ep for ep in episodes_meta if ep["cycle_index"] == c]
        by_cycle[f"cycle_{c}"] = {
            "episodes": len(sub),
            "mean_final_mass_kg": round(float(np.mean([e["final_mass_kg"] for e in sub])), 1) if sub else 0.0,
            "mean_abs_cut_y_m": round(float(np.mean([abs(e["cut_lip_y_m"]) for e in sub])), 2) if sub else 0.0,
        }

    manifest = {
        "schema": V7_DEMO_SCHEMA,
        "vision_contract_sha256": contract["sha256"],
        "vision_contract": contract,
        "privileged_features": False,
        "smooth_hydraulics": True,
        "quarry_bucket": bool(args.quarry_bucket),
        "fast_cycle_reset": bool(args.fast_cycle_reset),
        "physics_dr": bool(args.physics_dr),
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "image_height": IMAGE_HEIGHT,
        "image_width": IMAGE_WIDTH,
        "control_hz": CONTROL_HZ,
        "particles": int(args.particles),
        "pile_bank_seeds": [int(s) for s in args.pile_bank_seeds],
        "cycles_per_pile": int(args.cycles),
        "attempts_total": attempts_total,
        "rejected_total": rejected_total,
        "episodes_total": len(episodes_meta),
        "frames_total": total_frames,
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "by_cycle_summary": by_cycle,
        "episodes": episodes_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(
        f"[v7_w4_collect DONE] kept={len(episodes_meta)}/{attempts_total} frames={total_frames} "
        f"by_cycle={by_cycle} wall={manifest['wall_seconds']:.1f}s",
        flush=True,
    )
    simulation_app.close()


if __name__ == "__main__":
    main()
