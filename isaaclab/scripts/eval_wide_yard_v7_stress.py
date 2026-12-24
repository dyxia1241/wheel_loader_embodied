#!/usr/bin/env python3
"""Closed-loop V7 W4 5-dimension stress & hydraulic smoothness evaluator.

Evaluates any served V7 ACT / BC policy (zero privileged inputs over CPU Unix socket)
across one USD/physics stress profile OR a batch of runtime-only (hydraulics/latency/odom)
stress profiles on the exact pre-locked held-out pile bank (`seed=10000`, all 6 modes).

Includes live PhysX/USD verification probes (hard assertions so silent no-ops are impossible)
and full RockFlightMonitor telemetry on every episode.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import socket
import sys
import time
from typing import Any

from isaaclab.app import AppLauncher


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--profiles", type=str, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes-per-mode", type=int, default=2)
    parser.add_argument("--modes", nargs="*", default=None)
    parser.add_argument("--pile-seed", type=int, default=10000)
    parser.add_argument("--reset-flush-frames", type=int, default=16)
    parser.add_argument("--shutdown-server", action="store_true", default=True)
    parser.add_argument("--keep-server", dest="shutdown_server", action="store_false")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    args.enable_cameras = True
    return args


def _t(x: Any):
    return x.torch if hasattr(x, "torch") else x


def _to_numpy(arr: Any):
    import numpy as np

    if hasattr(arr, "torch"):
        arr = arr.torch
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy().astype(np.float64)
    if hasattr(arr, "numpy"):
        return np.asarray(arr.numpy(), dtype=np.float64)
    return np.asarray(arr, dtype=np.float64)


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


def _probe_live_v7_scene(scene, gravel, loader, policy_cam, profile, expected_mean_mass_kg: float) -> dict[str, Any]:
    import numpy as np

    info: dict[str, Any] = {}
    try:
        m_np = _to_numpy(gravel.data.body_mass).reshape(-1)
        info["rock_mass_kg_mean"] = round(float(np.mean(m_np)), 4)
    except Exception as exc:
        info["mass_probe_error"] = str(exc)

    try:
        rv = getattr(gravel, "root_view", None)
        if rv is not None and hasattr(rv, "get_material_properties"):
            mat_np = _to_numpy(rv.get_material_properties()).reshape(-1, 3)
            info["gravel_static_friction_mean"] = round(float(np.mean(mat_np[:, 0])), 4)
            info["gravel_dynamic_friction_mean"] = round(float(np.mean(mat_np[:, 1])), 4)
    except Exception as exc:
        info["friction_probe_error"] = str(exc)

    try:
        cam_pos = _to_numpy(policy_cam.data.pos_w)[0]
        root_pos = _to_numpy(loader.data.root_pos_w)[0]
        info["camera_rel_loader_pos_m"] = [round(float(v), 4) for v in (cam_pos - root_pos)]
    except Exception as exc:
        info["camera_probe_error"] = str(exc)

    try:
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        for key_name, prim_path in (
            ("dome_light_intensity", "/World/DomeLight"),
            ("key_light_intensity", "/World/KeyLight"),
        ):
            prim = stage.GetPrimAtPath(prim_path)
            if prim and prim.IsValid():
                attr = prim.GetAttribute("inputs:intensity")
                if attr and attr.IsValid():
                    info[key_name] = round(float(attr.Get()), 2)
    except Exception as exc:
        info["light_probe_error"] = str(exc)

    if profile.dome_intensity is not None and "dome_light_intensity" in info:
        if abs(info["dome_light_intensity"] - profile.dome_intensity) > 10.0:
            raise RuntimeError(
                f"Dome light perturbation no-op: expected {profile.dome_intensity}, got {info['dome_light_intensity']}"
            )
    if profile.key_intensity is not None and "key_light_intensity" in info:
        if abs(info["key_light_intensity"] - profile.key_intensity) > 20.0:
            raise RuntimeError(
                f"Key light perturbation no-op: expected {profile.key_intensity}, got {info['key_light_intensity']}"
            )
    if "rock_mass_kg_mean" in info and abs(info["rock_mass_kg_mean"] - expected_mean_mass_kg) > 0.12:
        raise RuntimeError(
            f"Rock mass perturbation no-op: expected ~{expected_mean_mass_kg:.3f} kg, got {info['rock_mass_kg_mean']}"
        )
    if (
        profile.gravel_static_friction is not None
        and "gravel_static_friction_mean" in info
        and abs(info["gravel_static_friction_mean"] - profile.gravel_static_friction) > 0.05
    ):
        raise RuntimeError(
            f"Static friction perturbation no-op: expected {profile.gravel_static_friction}, got {info['gravel_static_friction_mean']}"
        )
    return info


def main() -> None:
    args = _parse_args()
    isaaclab_dir = Path(__file__).resolve().parents[1]
    if str(isaaclab_dir) not in sys.path:
        sys.path.insert(0, str(isaaclab_dir))

    from lerobot_bridge.act_ipc import request as ipc_request
    from wheel_loader_task.wide_yard_v7_stress_suite import (
        V7DelayPipeline,
        V7NoisyOdomPerturber,
        apply_v7_stress_profile_to_scene_cfg,
        get_v7_stress_profile,
        v7_stress_suite_sha256,
    )
    from wide_yard_v7_act import build_v7_vision_contract

    profiles = [get_v7_stress_profile(name) for name in args.profiles]
    usd_profiles = [p for p in profiles if p.requires_usd_scene_rebuild]
    if usd_profiles and len(profiles) > 1:
        raise ValueError(
            f"USD scene profiles must run one per Isaac Sim process; got {[p.name for p in profiles]}."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Connect to CPU V7 ACT server before starting Isaac Sim so errors fail fast.
    sock_addr = str(args.socket.resolve())
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    deadline = time.perf_counter() + 60.0
    while True:
        try:
            conn.connect(sock_addr)
            break
        except (FileNotFoundError, ConnectionRefusedError):
            if time.perf_counter() > deadline:
                raise RuntimeError(f"Timed out waiting for V7 ACT server socket {sock_addr}")
            time.sleep(0.25)
    conn.settimeout(300.0)
    hello = ipc_request(conn, {"command": "hello"})
    expected_contract = build_v7_vision_contract()
    if hello.get("vision_contract_sha256") != expected_contract["sha256"]:
        raise ValueError("Vision contract SHA256 mismatch.")
    arm_label = str(hello.get("arm_label", "unknown"))
    print(
        f"[v7_stress] connected arm={arm_label} ckpt={hello['checkpoint_sha256'][:12]} "
        f"profiles={[p.name for p in profiles]}",
        flush=True,
    )

    launcher = AppLauncher(args)
    simulation_app = launcher.app

    import numpy as np
    import torch

    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext

    from wheel_loader_task.wide_yard_v7_layout import (
        ALL_PILE_MODES,
        BAY_BACK_X_M,
        BAY_FRONT_X_M,
        BAY_INNER_HALF_WIDTH_M,
        generate_pile_positions,
    )
    from wheel_loader_task.wide_yard_v7_obs import (
        compute_bay_wall_clearance_torch,
        compute_bucket_containment_torch,
        particle_masses_tensor,
        quat_rotate_inverse_torch,
        quat_to_yaw_torch,
        quat_up_z_torch,
    )
    from wheel_loader_task.wide_yard_v7_scene_cfg import make_v7_sim_cfg
    from wheel_loader_task.wide_yard_v7_smooth_control import (
        RockFlightMonitor,
        V7HydraulicActionFilter,
        V7_BOOM_RANGE,
        V7_BUCKET_RANGE,
        V7_SMOOTH_HYDRAULIC_CFG,
        V7_STEER_RANGE,
        V7_UNFILTERED_HYDRAULIC_CFG,
        V7_WHEEL_RANGE,
        norm_to_phys,
    )
    from wheel_loader_task.wide_yard_v7_vision_contract import V7EntryLocalOdomTracker
    from wheel_loader_task.wide_yard_v7_vision_scene_cfg import build_wide_yard_v7_vision_scene_cfg

    eval_modes = tuple(args.modes) if args.modes else ALL_PILE_MODES
    base_profile = profiles[0]
    particles = int(base_profile.particles)

    dt = 1.0 / 120.0
    decimation = 12  # 10 Hz control
    step_dt = dt * decimation
    sim_cfg = make_v7_sim_cfg(dt=dt, render_interval=decimation, device="cuda:0", high_particle_budget=True)
    sim = SimulationContext(sim_cfg)

    scene_cfg = build_wide_yard_v7_vision_scene_cfg(
        num_envs=1,
        particle_count=particles,
        pile_mode=eval_modes[0],
        seed=int(args.pile_seed),
        env_spacing=34.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )
    applied_meta: dict[str, Any] = {}
    if usd_profiles:
        applied_meta = apply_v7_stress_profile_to_scene_cfg(scene_cfg, usd_profiles[0])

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

    device = sim.device
    num_rocks = int(gravel.num_bodies)
    base_masses_t = particle_masses_tensor(num_rocks, device)
    mass_scale = float(base_profile.rock_mass_scale) if usd_profiles else 1.0
    eff_masses_t = base_masses_t * mass_scale

    # Apply runtime PhysX mass / inertia / friction override if USD baked MassAPI ignored spawn config.
    if usd_profiles:
        p0 = usd_profiles[0]
        rv = getattr(gravel, "root_view", None)
        if abs(mass_scale - 1.0) > 1e-6:
            cur_m = _t(gravel.data.body_mass)
            new_m = cur_m * mass_scale
            gravel.set_masses_index(masses=new_m)
            if rv is not None and hasattr(rv, "get_inertias") and hasattr(rv, "set_inertias"):
                import warp as wp

                cur_i_np = _to_numpy(rv.get_inertias()).astype(np.float32)
                new_i_np = np.ascontiguousarray(cur_i_np * float(mass_scale), dtype=np.float32)
                idx_wp = wp.array(np.arange(new_i_np.shape[0], dtype=np.int32), device="cpu")
                rv.set_inertias(wp.array(new_i_np, device="cpu"), indices=idx_wp)
            print(f"[v7_stress] applied PhysX rock mass & inertia scale x{mass_scale:.2f}", flush=True)
        if (
            (p0.gravel_static_friction is not None or p0.gravel_dynamic_friction is not None)
            and rv is not None
            and hasattr(rv, "get_material_properties")
            and hasattr(rv, "set_material_properties")
        ):
            import warp as wp

            cur_mat_np = _to_numpy(rv.get_material_properties())
            new_mat = cur_mat_np.astype(np.float32, copy=True)
            if p0.gravel_static_friction is not None:
                new_mat[..., 0] = float(p0.gravel_static_friction)
            if p0.gravel_dynamic_friction is not None:
                new_mat[..., 1] = float(p0.gravel_dynamic_friction)
            indices = wp.array(np.arange(new_mat.shape[0], dtype=np.int32), device="cpu")
            rv.set_material_properties(wp.array(new_mat, device="cpu"), indices)
            print(
                f"[v7_stress] applied PhysX friction static={p0.gravel_static_friction} dyn={p0.gravel_dynamic_friction}",
                flush=True,
            )

    env_ids = torch.tensor([0], dtype=torch.long, device=device)
    env_origin = _t(scene.env_origins)[0]

    def _apply_targets(wheel: float, steer: float, boom: float, bucket: float) -> None:
        turn = max(-1.0, min(1.0, steer / 0.48))
        gain = 0.35
        w_arr = [float(wheel)] * 4
        for c in left_cols:
            w_arr[c] = max(-3.6, min(3.6, w_arr[c] * (1.0 - gain * turn)))
        for c in right_cols:
            w_arr[c] = max(-3.6, min(3.6, w_arr[c] * (1.0 + gain * turn)))
        loader.set_joint_velocity_target_index(
            target=torch.tensor([w_arr], dtype=torch.float32, device=device),
            joint_ids=wheel_joint_ids,
        )
        loader.set_joint_position_target_index(
            target=torch.tensor([[steer, boom, bucket]], dtype=torch.float32, device=device),
            joint_ids=pos_joint_ids,
        )

    # Settle the 6-mode held-out pile bank ONCE for this Isaac Sim process (exact W2/W3 parity!).
    bank_poses: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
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
        zero_rock_vel = torch.zeros((1, num_rocks, 6), dtype=torch.float32, device=device)

        for mode_name in eval_modes:
            slot_idx = ALL_PILE_MODES.index(mode_name)
            pile_seed = int(args.pile_seed) * 1009 + slot_idx * 37
            pts = generate_pile_positions(num_rocks, mode=mode_name, seed=pile_seed)
            pos_t = torch.tensor(pts, dtype=torch.float32, device=device)
            quat_t = _shoemake_quats_xyzw(num_rocks, seed_offset=slot_idx * 13, device=device)
            rp = torch.zeros((1, num_rocks, 7), dtype=torch.float32, device=device)
            rp[0, :, :3] = pos_t + env_origin.unsqueeze(0)
            rp[0, :, 3:] = quat_t

            loader.write_root_pose_to_sim_index(root_pose=park_pose, env_ids=env_ids)
            loader.write_root_velocity_to_sim_index(root_velocity=zero_rvel, env_ids=env_ids)
            loader.write_joint_position_to_sim_index(position=park_jpos, env_ids=env_ids)
            loader.write_joint_velocity_to_sim_index(velocity=zero_jvel, env_ids=env_ids)
            gravel.write_body_pose_to_sim_index(body_poses=rp, env_ids=env_ids)
            gravel.write_body_com_velocity_to_sim_index(body_velocities=zero_rock_vel, env_ids=env_ids)

            for _ in range(25 * decimation):
                _apply_targets(0.0, 0.0, 0.05, 0.45)
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(dt=dt)

            settled = _t(gravel.data.body_pose_w).clone()
            settled[..., :3] -= env_origin.view(1, 1, 3)
            settled[..., 2].clamp_(min=0.04, max=2.80)
            bank_poses[mode_name] = settled

    heldout_spawns = [
        (-3.10, 0.00, 0.00),
        (-3.30, 0.35, -0.05),
        (-2.90, -0.35, 0.05),
        (-3.20, 0.20, 0.04),
    ]

    try:
        with torch.inference_mode():
            for prof in profiles:
                t_prof = time.perf_counter()
                hyd_cfg = V7_SMOOTH_HYDRAULIC_CFG if prof.smooth_hydraulics else V7_UNFILTERED_HYDRAULIC_CFG

                # Update live probe once on first reset for this profile.
                live_probe: dict[str, Any] = {}
                episodes: list[dict[str, Any]] = []
                per_mode: dict[str, dict[str, Any]] = {}
                rgb_luma_samples: list[float] = []
                max_odom_err_dx = 0.0
                max_odom_err_dy = 0.0

                for mode_name in eval_modes:
                    mode_recs: list[dict[str, Any]] = []
                    for ep_i in range(int(args.episodes_per_mode)):
                        ipc_request(conn, {"command": "reset"})
                        sx, sy, syaw = heldout_spawns[ep_i % len(heldout_spawns)]

                        rp = bank_poses[mode_name].clone()
                        # Apply optional pile spatial shift safely clamped inside bay walls!
                        dx_s, dy_s = prof.pile_xy_shift_m
                        if abs(dx_s) > 1e-6 or abs(dy_s) > 1e-6:
                            min_x = float(rp[..., 0].min().item())
                            max_x = float(rp[..., 0].max().item())
                            min_y = float(rp[..., 1].min().item())
                            max_y = float(rp[..., 1].max().item())
                            dx_c = max((BAY_FRONT_X_M + 0.12) - min_x, min((BAY_BACK_X_M - 0.16) - max_x, dx_s))
                            dy_c = max(
                                (-BAY_INNER_HALF_WIDTH_M + 0.16) - min_y,
                                min((BAY_INNER_HALF_WIDTH_M - 0.16) - max_y, dy_s),
                            )
                            rp[..., 0] += dx_c
                            rp[..., 1] += dy_c
                        rp[..., :3] += env_origin.view(1, 1, 3)

                        spawn_pose = _t(loader.data.default_root_pose).clone()
                        spawn_pose[0, 0] = sx + env_origin[0]
                        spawn_pose[0, 1] = sy + env_origin[1]
                        spawn_pose[0, 2] = 0.82 + env_origin[2]
                        spawn_pose[0, 3] = 0.0
                        spawn_pose[0, 4] = 0.0
                        spawn_pose[0, 5] = math.sin(0.5 * syaw)
                        spawn_pose[0, 6] = math.cos(0.5 * syaw)
                        spawn_jpos = _t(loader.data.default_joint_pos).clone()
                        spawn_jpos[0, steering_joint_ids[0]] = 0.0
                        spawn_jpos[0, boom_joint_ids[0]] = -0.10
                        spawn_jpos[0, bucket_joint_ids[0]] = 0.45

                        loader.write_root_pose_to_sim_index(root_pose=spawn_pose, env_ids=env_ids)
                        loader.write_root_velocity_to_sim_index(root_velocity=zero_rvel, env_ids=env_ids)
                        loader.write_joint_position_to_sim_index(position=spawn_jpos, env_ids=env_ids)
                        loader.write_joint_velocity_to_sim_index(velocity=zero_jvel, env_ids=env_ids)
                        gravel.write_body_pose_to_sim_index(body_poses=rp, env_ids=env_ids)
                        gravel.write_body_com_velocity_to_sim_index(body_velocities=zero_rock_vel, env_ids=env_ids)
                        _apply_targets(0.0, 0.0, -0.10, 0.45)
                        scene.write_data_to_sim()
                        scene.update(dt=0.0)

                        if not live_probe:
                            policy_cam.update(dt=0.0, force_recompute=True)
                            live_probe = _probe_live_v7_scene(
                                scene, gravel, loader, policy_cam, prof, float(eff_masses_t.mean().item())
                            )

                        odom = V7EntryLocalOdomTracker()
                        odom_pert = V7NoisyOdomPerturber(prof)
                        odom_pert.reset(rng_seed=int(args.pile_seed) + ALL_PILE_MODES.index(mode_name) * 100 + ep_i)
                        delay_pipe = V7DelayPipeline(prof.obs_delay_steps, prof.action_delay_steps)
                        hyd_filter = V7HydraulicActionFilter(hyd_cfg)
                        hyd_filter.reset(wheel_vel=0.0, steer_pos=0.0, boom_pos=-0.10, bucket_pos=0.45)
                        flight_mon = RockFlightMonitor()

                        prev_phys = (0.0, 0.0, -0.10, 0.45)
                        hold_steps = 0
                        succeeded = False
                        unsafe = False
                        final_mass_kg = 0.0
                        final_rocks = 0
                        max_mass_kg = 0.0
                        max_rocks = 0
                        peak_abs_steer = 0.0
                        cut_lip_y = 0.0
                        min_wall_clr = 5.0
                        ep_steps = 0

                        for step_i in range(220):
                            root_local = _t(loader.data.root_pos_w)[0] - env_origin
                            root_quat = _t(loader.data.root_quat_w)[0:1]
                            lin_b = quat_rotate_inverse_torch(root_quat, _t(loader.data.root_lin_vel_w)[0:1])[0]
                            ang_b = quat_rotate_inverse_torch(root_quat, _t(loader.data.root_ang_vel_w)[0:1])[0]
                            yaw = float(quat_to_yaw_torch(root_quat)[0].item())

                            jpos = _t(loader.data.joint_pos)[0]
                            jvel = _t(loader.data.joint_vel)[0]
                            st_p = float(jpos[steering_joint_ids[0]].item())
                            bm_p = float(jpos[boom_joint_ids[0]].item())
                            bk_p = float(jpos[bucket_joint_ids[0]].item())
                            w_v = _t(loader.data.joint_vel)[0:1, wheel_joint_ids]
                            l_v = float(w_v[:, left_cols].mean().item())
                            r_v = float(w_v[:, right_cols].mean().item())

                            rx, ry = float(root_local[0].item()), float(root_local[1].item())
                            if step_i == 0:
                                odom.reset((rx, ry), yaw)
                            clean_state = odom.build_state_18(
                                root_xy=(rx, ry),
                                root_yaw_rad=yaw,
                                lin_vel_b_xy=(float(lin_b[0].item()), float(lin_b[1].item())),
                                ang_vel_bz=float(ang_b[2].item()),
                                steer_pos=st_p,
                                boom_pos=bm_p,
                                bucket_pos=bk_p,
                                steer_vel=float(jvel[steering_joint_ids[0]].item()),
                                boom_vel=float(jvel[boom_joint_ids[0]].item()),
                                bucket_vel=float(jvel[bucket_joint_ids[0]].item()),
                                wheel_vel_mean=0.5 * (l_v + r_v),
                                wheel_vel_diff=r_v - l_v,
                                elapsed_s=step_i * step_dt,
                            )
                            obs_state = odom_pert.perturb_state_18(clean_state)

                            if step_i == 0:
                                for _ in range(int(args.reset_flush_frames)):
                                    sim.render()
                            else:
                                sim.render()
                            policy_cam.update(dt=0.0, force_recompute=True)
                            raw_rgb = _t(policy_cam.data.output["rgb"])[0, ..., :3].detach().cpu().numpy()
                            if raw_rgb.dtype != np.uint8:
                                scale = 255.0 if float(np.nanmax(raw_rgb)) <= 1.5 else 1.0
                                raw_rgb = np.clip(raw_rgb * scale, 0.0, 255.0).astype(np.uint8)
                            cab_rgb = np.ascontiguousarray(raw_rgb)
                            if step_i == 0:
                                rgb_luma_samples.append(float(cab_rgb.mean()))
                                hold_act = np.array([0.0, 0.0, -0.78, 0.80], dtype=np.float32)
                                delay_pipe.reset(obs_state, cab_rgb, hold_act)

                            delayed_state, delayed_rgb = delay_pipe.step_obs(obs_state, cab_rgb)
                            reply = ipc_request(conn, {"command": "act", "state": delayed_state, "rgb": delayed_rgb})
                            pol_act = np.asarray(reply["action"], dtype=np.float32)
                            exec_act = delay_pipe.step_action(pol_act)
                            filt_act = hyd_filter.filter_normalized_action(
                                exec_act, boom_pos=bm_p, bucket_pos=bk_p, steer_pos=st_p, wheel_vel=0.5 * (l_v + r_v)
                            )
                            curr_phys = (
                                norm_to_phys(float(filt_act[0]), V7_WHEEL_RANGE),
                                norm_to_phys(float(filt_act[1]), V7_STEER_RANGE),
                                norm_to_phys(float(filt_act[2]), V7_BOOM_RANGE),
                                norm_to_phys(float(filt_act[3]), V7_BUCKET_RANGE),
                            )

                            # Step 120 Hz physics (smoothly interpolated if smooth_hydraulics=True!).
                            for sub in range(decimation):
                                if prof.smooth_hydraulics:
                                    a = float(sub + 1) / float(decimation)
                                    t_cmd = tuple(prev_phys[k] + a * (curr_phys[k] - prev_phys[k]) for k in range(4))
                                else:
                                    t_cmd = curr_phys
                                _apply_targets(*t_cmd)
                                scene.write_data_to_sim()
                                sim.step(render=False)
                                scene.update(dt=dt)
                            prev_phys = curr_phys
                            ep_steps = step_i + 1

                            # Evaluate physical state & rock flight.
                            rock_pos_t = _t(gravel.data.body_pos_w) - env_origin.view(1, 1, 3)
                            rock_vel_t = _t(gravel.data.body_lin_vel_w)
                            bkt_pos_t = _t(loader.data.body_pos_w)[:, bucket_body_id] - env_origin.unsqueeze(0)
                            bkt_quat_t = _t(loader.data.body_quat_w)[:, bucket_body_id]
                            cont_t, cnt_t, mass_t, lip_t = compute_bucket_containment_torch(
                                rock_pos_t, bkt_pos_t, bkt_quat_t, eff_masses_t
                            )
                            wclr_t, _ = compute_bay_wall_clearance_torch(bkt_pos_t, bkt_quat_t)

                            flight_mon.update(
                                rock_pos_t[0].detach().cpu().numpy(),
                                rock_vel_t[0].detach().cpu().numpy(),
                                cont_t[0].detach().cpu().numpy().astype(bool),
                                bucket_pos_local=bkt_pos_t[0].detach().cpu().numpy(),
                            )

                            cur_mass = float(mass_t[0].item())
                            cur_rocks = int(cnt_t[0].item())
                            cur_wclr = float(wclr_t[0].item())
                            jpos_post = _t(loader.data.joint_pos)[0]
                            bm_post = float(jpos_post[boom_joint_ids[0]].item())
                            bk_post = float(jpos_post[bucket_joint_ids[0]].item())
                            st_post = float(jpos_post[steering_joint_ids[0]].item())
                            rpos_post = _t(loader.data.root_pos_w)[0] - env_origin
                            up_z = float(quat_up_z_torch(_t(loader.data.root_quat_w)[0:1])[0].item())

                            if cur_mass > max_mass_kg:
                                max_mass_kg = cur_mass
                                cut_lip_y = float(lip_t[0, 1].item())
                            max_rocks = max(max_rocks, cur_rocks)
                            peak_abs_steer = max(peak_abs_steer, abs(st_post))
                            min_wall_clr = min(min_wall_clr, cur_wclr)
                            final_mass_kg = cur_mass
                            final_rocks = cur_rocks

                            # Pre-locked W2/W3 acceptance gate (rock mass >= 320 kg OR volume-equivalent
                            # reported separately so light-rock density scaling is 100% transparent!).
                            # Note: for smooth hydraulics, Z-bar guard keeps bucket <= -0.60 at boom=0.42
                            # which cleanly satisfies the exact -0.58 rad W2/W3 lock threshold!
                            hold_ready = (
                                cur_mass >= 320.0
                                and bm_post >= 0.26
                                and bk_post <= -0.58
                                and float(rpos_post[0].item()) <= 3.00
                                and cur_wclr > -0.04
                            )
                            hold_steps = (hold_steps + 1) if hold_ready else 0
                            if hold_steps >= 6:
                                succeeded = True
                                break
                            if (
                                up_z < 0.78
                                or float(rpos_post[0].item()) < -9.0
                                or float(rpos_post[0].item()) > 12.2
                                or abs(float(rpos_post[1].item())) > 7.8
                            ):
                                unsafe = True
                                break

                        max_odom_err_dx = max(max_odom_err_dx, odom_pert.max_abs_dx_err_m)
                        max_odom_err_dy = max(max_odom_err_dy, odom_pert.max_abs_dy_err_m)
                        rf = flight_mon.summary()
                        rec = {
                            "mode": mode_name,
                            "episode_idx": ep_i,
                            "succeeded": succeeded,
                            "volume_equiv_succeeded": bool(
                                succeeded
                                or (
                                    final_rocks >= 208
                                    and bm_post >= 0.26
                                    and bk_post <= -0.58
                                    and float(rpos_post[0].item()) <= 3.00
                                    and not unsafe
                                )
                            ),
                            "unsafe": unsafe,
                            "final_mass_kg": round(final_mass_kg, 2),
                            "final_rocks": int(final_rocks),
                            "max_mass_kg": round(max_mass_kg, 2),
                            "max_rocks": int(max_rocks),
                            "peak_abs_steer_deg": round(math.degrees(peak_abs_steer), 2),
                            "cut_lip_y_m": round(cut_lip_y, 3),
                            "min_wall_clearance_m": round(min_wall_clr, 3),
                            "wall_safe": bool(min_wall_clr >= 0.0),
                            "steps": ep_steps,
                            "rock_flight": rf,
                        }
                        mode_recs.append(rec)
                        episodes.append(rec)

                    per_mode[mode_name] = {
                        "episodes": len(mode_recs),
                        "success_rate": round(float(np.mean([r["succeeded"] for r in mode_recs])), 4),
                        "mean_final_mass_kg": round(float(np.mean([r["final_mass_kg"] for r in mode_recs])), 2),
                        "mean_final_rocks": round(float(np.mean([r["final_rocks"] for r in mode_recs])), 1),
                        "wall_safe_rate": round(float(np.mean([r["wall_safe"] for r in mode_recs])), 4),
                        "mean_high_flung_steps": round(
                            float(np.mean([r["rock_flight"]["high_flung_rock_steps"] for r in mode_recs])), 1
                        ),
                        "mean_airborne_steps": round(
                            float(np.mean([r["rock_flight"]["airborne_rock_steps"] for r in mode_recs])), 1
                        ),
                    }

                adaptive_eps = [
                    r for r in episodes if r["mode"] in ("left_eccentric", "right_eccentric", "twin_peak_residual")
                ]
                prof_report = {
                    "schema": "wheel_loader_wide_yard_v7_stress_profile_eval_v1",
                    "suite_sha256": v7_stress_suite_sha256(),
                    "arm_label": arm_label,
                    "checkpoint_sha256": hello["checkpoint_sha256"],
                    "privileged_features_used": False,
                    "profile": asdict(prof),
                    "applied_cfg_meta": applied_meta,
                    "live_probe": live_probe,
                    "rgb_step0_luma_mean": round(float(np.mean(rgb_luma_samples)), 2) if rgb_luma_samples else None,
                    "odom_max_abs_err_m": [round(max_odom_err_dx, 3), round(max_odom_err_dy, 3)],
                    "total_episodes": len(episodes),
                    "overall_success_rate": round(float(np.mean([r["succeeded"] for r in episodes])), 4),
                    "volume_equiv_success_rate": round(
                        float(np.mean([r["volume_equiv_succeeded"] for r in episodes])), 4
                    ),
                    "adaptive_3mode_success_rate": round(
                        float(np.mean([r["succeeded"] for r in adaptive_eps])), 4
                    ) if adaptive_eps else 0.0,
                    "overall_wall_safe_rate": round(float(np.mean([r["wall_safe"] for r in episodes])), 4),
                    "overall_mean_final_mass_kg": round(
                        float(np.mean([r["final_mass_kg"] for r in episodes])), 2
                    ),
                    "overall_mean_final_rocks": round(
                        float(np.mean([r["final_rocks"] for r in episodes])), 1
                    ),
                    "mean_airborne_rock_steps": round(
                        float(np.mean([r["rock_flight"]["airborne_rock_steps"] for r in episodes])), 1
                    ),
                    "mean_high_flung_rock_steps": round(
                        float(np.mean([r["rock_flight"]["high_flung_rock_steps"] for r in episodes])), 1
                    ),
                    "mean_unique_high_flung_rocks": round(
                        float(np.mean([r["rock_flight"]["unique_high_flung_rocks"] for r in episodes])), 1
                    ),
                    "max_free_rock_speed_m_s": round(
                        float(max(r["rock_flight"]["max_free_rock_speed_m_s"] for r in episodes)), 3
                    ),
                    "max_free_rock_z_m": round(
                        float(max(r["rock_flight"]["max_free_rock_z_m"] for r in episodes)), 3
                    ),
                    "wall_seconds": round(time.perf_counter() - t_prof, 2),
                    "per_mode": per_mode,
                    "episodes": episodes,
                }
                out_path = args.output_dir / f"{prof.name}.json"
                tmp_path = args.output_dir / f".{prof.name}.json.tmp"
                payload_txt = json.dumps(prof_report, indent=2, allow_nan=False) + "\n"
                with tmp_path.open("w", encoding="utf-8") as fh:
                    fh.write(payload_txt)
                    fh.flush()
                    import os as _os
                    _os.fsync(fh.fileno())
                tmp_path.replace(out_path)
                print(
                    f"[v7_stress DONE {prof.name:28s}] succ={prof_report['overall_success_rate']*100:5.1f}% "
                    f"(vol_eq={prof_report['volume_equiv_success_rate']*100:5.1f}%, adapt3={prof_report['adaptive_3mode_success_rate']*100:5.1f}%) "
                    f"mass={prof_report['overall_mean_final_mass_kg']:5.1f}kg "
                    f"wall_safe={prof_report['overall_wall_safe_rate']*100:5.1f}% "
                    f"flung={prof_report['mean_high_flung_rock_steps']:5.1f} "
                    f"max_vz_spd={prof_report['max_free_rock_speed_m_s']:.2f}m/s "
                    f"wall={prof_report['wall_seconds']:.1f}s",
                    flush=True,
                )
    finally:
        if args.shutdown_server:
            try:
                ipc_request(conn, {"command": "shutdown"})
            except Exception:
                pass
        conn.close()

    simulation_app.close()


if __name__ == "__main__":
    main()
