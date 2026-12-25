#!/usr/bin/env python3
"""Closed-loop V7 W4 Multi-Scoop Short V-Cycle Haul & Dump Evaluator + Video Recorder.

Standalone evaluator (zero V6 edits) running full continuous multi-cycle quarry clearing:
  1. Pure-vision zero-privileged 4-DoF scooping in the 8.40 m wide bay (with smooth
     120 Hz interpolated hydraulic ramps + Z-bar spill guard to eliminate flying rocks).
  2. Short V-cycle reverse-turn -> R=6m smooth haul with Z-bar self-leveling boom pre-lift
     -> centered dump 55 cm above the 1.35 m receiving hopper rim -> clean backout &
     unique-rock-ID delivery verification -> return to clean apron staging pose (-3.10, 0, 0).
  3. Subsequent scoops directly face the REAL physically deformed residual pile!

Supports:
  - Served zero-privileged V7 Pure-Vision ACT / Blind ACT / Single-Step BC (`--socket`)
  - Non-adaptive Straight Baseline (`--policy straight_baseline`)
  - Hydraulic smoothing A/B (`--smooth-hydraulics` vs `--unfiltered-hydraulics`)
  - 1,600-rock pre-locked benchmark & 2,000-rock zero-shot multi-scoop clearing!
"""

from __future__ import annotations

import argparse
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
    parser.add_argument(
        "--socket",
        type=Path,
        default=None,
        help="Unix socket path for served V7 ACT/BC policy (/tmp/wheel_loader_v7_act_*.sock).",
    )
    parser.add_argument(
        "--policy",
        type=str,
        default=None,
        help="Set 'straight_baseline' for fixed-heading baseline, or omit when using --socket.",
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--particles", type=int, default=1600)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--modes", nargs="*", default=None)
    parser.add_argument("--pile-seed", type=int, default=10000)
    parser.add_argument("--episode-budget-s", type=float, default=280.0)
    parser.add_argument("--local-scoop-budget-s", type=float, default=22.0)
    parser.add_argument("--smooth-hydraulics", action="store_true", default=True)
    parser.add_argument("--unfiltered-hydraulics", dest="smooth_hydraulics", action="store_false")
    parser.add_argument("--quarry-bucket", action="store_true", default=True)
    parser.add_argument("--legacy-bucket", dest="quarry_bucket", action="store_false")
    parser.add_argument("--reset-flush-frames", type=int, default=16)
    parser.add_argument("--render-dir", type=Path, default=None)
    parser.add_argument("--render-fps", type=int, default=10)
    parser.add_argument("--render-stride", type=int, default=1, help="Capture every Nth 10 Hz step (1 = true 1.0x real-time).")
    parser.add_argument("--shutdown-server", action="store_true", default=True)
    parser.add_argument("--keep-server", dest="shutdown_server", action="store_false")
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


def _make_overview_camera():
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/MultiScoopOverviewCam",
        update_period=0.0,
        height=720,
        width=1280,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=18.0,
            focus_distance=20.0,
            horizontal_aperture=24.0,
            clipping_range=(0.1, 1000.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(0.0, 0.0, 0.0, 1.0),
            convention="world",
        ),
    )


def _capture_camera_rgb(cam, sim, *, eye=None, target=None, flush_frames: int = 0):
    import numpy as np
    import torch

    if eye is not None and target is not None:
        eye_t = torch.tensor([eye], device=sim.device, dtype=torch.float32)
        target_t = torch.tensor([target], device=sim.device, dtype=torch.float32)
        cam.set_world_poses_from_view(eye_t, target_t)
    for _ in range(max(1, int(flush_frames))):
        sim.render()
    cam.update(dt=0.0, force_recompute=True)
    out = cam.data.output["rgb"]
    tensor = _t(out)
    rgb = tensor[0, ..., :3].detach().cpu().numpy()
    if rgb.dtype != np.uint8:
        scale = 255.0 if float(np.nanmax(rgb)) <= 1.5 else 1.0
        rgb = np.clip(rgb * scale, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(rgb)


def _compose_multiscoop_frame(
    overview_rgb,
    cab_rgb,
    *,
    policy_label: str,
    mode_name: str,
    cycle_idx: int,
    target_cycles: int,
    stage_name: str,
    elapsed_s: float,
    bucket_mass_kg: float,
    hopper_mass_kg: float,
    total_pile_mass_kg: float,
    steer_deg: float,
):
    import numpy as np
    from PIL import Image, ImageDraw

    canvas = Image.fromarray(overview_rgb).copy()
    pip = Image.fromarray(cab_rgb).resize((320, 240), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(canvas)

    px0, py0 = 1280 - 320 - 16, 16
    draw.rectangle([px0 - 4, py0 - 4, px0 + 320 + 4, py0 + 240 + 26], fill=(15, 23, 42))
    canvas.paste(pip, (px0, py0))
    draw.text((px0 + 8, py0 + 244), "Cab-Roof RGB (240x320 Zero-Priv Input)", fill=(226, 232, 240))

    # Top-left stage badge
    stage_color = (34, 197, 94) if stage_name == "execute_scoop" else (56, 189, 248)
    draw.rectangle([16, 16, 420, 74], fill=(15, 23, 42))
    draw.rectangle([16, 16, 24, 74], fill=stage_color)
    draw.text((34, 22), f"Cycle {cycle_idx}/{target_cycles}  |  Stage: {stage_name.upper()}", fill=(248, 250, 252))
    clear_pct = 100.0 * hopper_mass_kg / max(total_pile_mass_kg, 1.0)
    draw.text(
        (34, 46),
        f"Hopper Delivered: {hopper_mass_kg:6.0f} kg ({clear_pct:4.1f}%)  |  Bucket: {bucket_mass_kg:4.0f} kg",
        fill=(250, 204, 21),
    )

    # Bottom caption strip
    draw.rectangle([0, 682, 1280, 720], fill=(15, 23, 42))
    draw.text(
        (16, 694),
        f"V7 W4 Multi-Scoop V-Cycle ({policy_label}) | Pile: {mode_name} | "
        f"t={elapsed_s:5.1f}s | Steer={steer_deg:+5.1f} deg | Smooth Hydraulics + Z-Bar",
        fill=(248, 250, 252),
    )
    return np.asarray(canvas, dtype=np.uint8)


class _StraightLineV7ScoopPolicy:
    """Non-adaptive straight-line scooping controller (steer=0) for fair multi-scoop baseline."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.phase = "approach"
        self.phase_step = 0

    def act_normalized(self, *, lip_x: float, root_x: float, bucket_rad: float, odom_max_dx: float):
        import numpy as np
        from wheel_loader_task.wide_yard_v7_smooth_control import (
            V7_BOOM_RANGE,
            V7_BUCKET_RANGE,
            V7_STEER_RANGE,
            V7_WHEEL_RANGE,
            phys_to_norm,
        )

        self.phase_step += 1
        if self.phase == "approach":
            wheel, steer, boom, bucket = 3.0, 0.0, -0.14, 0.50
            if lip_x >= 9.65 or self.phase_step >= 78:
                self.phase = "curl"
                self.phase_step = 0
        elif self.phase == "curl":
            wheel, steer, boom, bucket = 0.6, 0.0, -0.05, -0.78
            if bucket_rad <= -0.64 or self.phase_step >= 28:
                self.phase = "lift_retract"
                self.phase_step = 0
        elif self.phase == "lift_retract":
            wheel, steer, boom, bucket = -2.2, 0.0, 0.38, -0.76
            if root_x <= 2.35 or self.phase_step >= 55:
                self.phase = "hold"
                self.phase_step = 0
        else:
            wheel, steer, boom, bucket = 0.0, 0.0, 0.38, -0.76

        return np.array(
            [
                phys_to_norm(wheel, V7_WHEEL_RANGE),
                phys_to_norm(steer, V7_STEER_RANGE),
                phys_to_norm(boom, V7_BOOM_RANGE),
                phys_to_norm(bucket, V7_BUCKET_RANGE),
            ],
            dtype=np.float32,
        )


def main() -> None:
    args = _parse_args()
    if (args.socket is None) == (args.policy is None):
        raise ValueError("Specify exactly one of --socket or --policy straight_baseline.")
    if args.policy is not None and args.policy != "straight_baseline":
        raise ValueError(f"Unsupported --policy value: {args.policy!r} (expected 'straight_baseline').")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    if args.render_dir is not None:
        args.render_dir.mkdir(parents=True, exist_ok=True)

    isaaclab_dir = Path(__file__).resolve().parents[1]
    if str(isaaclab_dir) not in sys.path:
        sys.path.insert(0, str(isaaclab_dir))

    from lerobot_bridge.act_ipc import request as ipc_request
    from wide_yard_v7_act import build_v7_vision_contract

    conn: socket.socket | None = None
    hello: dict[str, Any] = {}
    if args.socket is not None:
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
            raise ValueError("Vision contract SHA256 mismatch against served policy.")
        policy_label = str(hello.get("arm_label", "pure_vision_act"))
        print(
            f"[v7_multiscoop] connected arm={policy_label} mode={hello['mode']} "
            f"ckpt={hello['checkpoint_sha256'][:12]}",
            flush=True,
        )
    else:
        policy_label = "straight_baseline"
        print("[v7_multiscoop] running straight_baseline", flush=True)

    launcher = AppLauncher(args)
    simulation_app = launcher.app

    import numpy as np
    from PIL import Image
    import torch

    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext

    from wheel_loader_task.wide_yard_v7_layout import (
        ALL_PILE_MODES,
        generate_pile_positions,
    )
    from wheel_loader_task.wide_yard_v7_multiscoop_contract import (
        V7MultiScoopContract,
        V7_MULTISCOOP_MIN_UPRIGHT_Z,
        V7_MULTISCOOP_YARD_X_BOUNDS,
        V7_MULTISCOOP_YARD_Y_BOUNDS,
        compute_hopper_chassis_clearance_m,
        compute_hopper_delivered_rocks,
        evaluate_v7_multiscoop_episode,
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
    from wheel_loader_task.wide_yard_v7_vcycle_planner import (
        V7PhysicalCommand,
        V7VCyclePlannerConfig,
        V7VCycleSnapshot,
        V7VCycleStage,
        WideYardV7VCyclePlanner,
    )
    from wheel_loader_task.wide_yard_v7_vision_contract import V7EntryLocalOdomTracker
    from wheel_loader_task.wide_yard_v7_vision_scene_cfg import build_wide_yard_v7_vision_scene_cfg

    eval_modes = tuple(args.modes) if args.modes else ALL_PILE_MODES
    hyd_cfg = V7_SMOOTH_HYDRAULIC_CFG if args.smooth_hydraulics else V7_UNFILTERED_HYDRAULIC_CFG
    contract = V7MultiScoopContract(
        target_cycles=int(args.cycles),
        episode_budget_s=float(args.episode_budget_s),
        local_scoop_budget_s=float(args.local_scoop_budget_s),
        held_out_seed=int(args.pile_seed),
    )

    dt = 1.0 / 120.0
    decimation = 12  # 10 Hz control
    step_dt = dt * decimation
    sim_cfg = make_v7_sim_cfg(dt=dt, render_interval=decimation, device="cuda:0", high_particle_budget=True)
    sim = SimulationContext(sim_cfg)

    scene_cfg = build_wide_yard_v7_vision_scene_cfg(
        num_envs=1,
        particle_count=int(args.particles),
        pile_mode=eval_modes[0],
        seed=int(args.pile_seed),
        env_spacing=34.0,
        replicate_physics=True,
        clone_in_fabric=True,
        use_quarry_spill_guard_bucket=bool(args.quarry_bucket),
    )
    # Apply calm quarry hydraulic actuator velocity limits on the isolated V7 W4 scene copy.
    scene_cfg.loader.actuators["boom"].joint_velocity_limit = (
        0.28 if args.smooth_hydraulics else 0.40
    )
    scene_cfg.loader.actuators["bucket"].joint_velocity_limit = (
        0.60 if args.smooth_hydraulics else 0.85
    )
    if args.render_dir is not None:
        scene_cfg.overview_camera = _make_overview_camera()

    scene = InteractiveScene(scene_cfg)
    sim.reset()

    loader = scene["loader"]
    gravel = scene["gravel"]
    policy_cam = scene["policy_camera"]
    overview_cam = scene["overview_camera"] if args.render_dir is not None else None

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
    particle_masses_t = particle_masses_tensor(num_rocks, device)
    particle_masses_np = particle_masses_t.detach().cpu().numpy()
    total_pile_mass_kg = float(particle_masses_np.sum())
    env_ids = torch.tensor([0], dtype=torch.long, device=device)
    env_origin = _t(scene.env_origins)[0]

    def _apply_phys_cmd_targets(cmd: V7PhysicalCommand) -> None:
        steer = float(cmd.steer_rad)
        turn = max(-1.0, min(1.0, steer / 0.48))
        gain = 0.35
        w_arr = [float(cmd.wheel_vel_rad_s)] * 4
        for c in left_cols:
            w_arr[c] = max(-3.6, min(3.6, w_arr[c] * (1.0 - gain * turn)))
        for c in right_cols:
            w_arr[c] = max(-3.6, min(3.6, w_arr[c] * (1.0 + gain * turn)))
        w_t = torch.tensor([w_arr], dtype=torch.float32, device=device)
        p_t = torch.tensor([[steer, float(cmd.boom_rad), float(cmd.bucket_rad)]], dtype=torch.float32, device=device)
        loader.set_joint_velocity_target_index(target=w_t, joint_ids=wheel_joint_ids)
        loader.set_joint_position_target_index(target=p_t, joint_ids=pos_joint_ids)

    def _step_physics_interpolated(
        prev_cmd: V7PhysicalCommand,
        curr_cmd: V7PhysicalCommand,
        *,
        interpolate: bool,
    ) -> None:
        for sub in range(decimation):
            if interpolate:
                alpha = float(sub + 1) / float(decimation)
                sub_cmd = V7PhysicalCommand(
                    wheel_vel_rad_s=prev_cmd.wheel_vel_rad_s + alpha * (curr_cmd.wheel_vel_rad_s - prev_cmd.wheel_vel_rad_s),
                    steer_rad=prev_cmd.steer_rad + alpha * (curr_cmd.steer_rad - prev_cmd.steer_rad),
                    boom_rad=prev_cmd.boom_rad + alpha * (curr_cmd.boom_rad - prev_cmd.boom_rad),
                    bucket_rad=prev_cmd.bucket_rad + alpha * (curr_cmd.bucket_rad - prev_cmd.bucket_rad),
                    dump_valve_fast=curr_cmd.dump_valve_fast,
                )
            else:
                sub_cmd = curr_cmd
            _apply_phys_cmd_targets(sub_cmd)
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(dt=dt)

    def _reset_scene_for_mode(mode_name: str, mode_slot_idx: int) -> None:
        # Match W2/W3 exact settled pile bank seed formula (`seed * 1009 + slot * 37`).
        pile_seed = int(args.pile_seed) * 1009 + mode_slot_idx * 37
        pts = generate_pile_positions(num_rocks, mode=mode_name, seed=pile_seed)
        pos_t = torch.tensor(pts, dtype=torch.float32, device=device)
        quat_t = _shoemake_quats_xyzw(num_rocks, seed_offset=mode_slot_idx * 13, device=device)
        rock_poses = torch.zeros((1, num_rocks, 7), dtype=torch.float32, device=device)
        rock_poses[0, :, :3] = pos_t + env_origin.unsqueeze(0)
        rock_poses[0, :, 3:] = quat_t
        zero_rock_vel = torch.zeros((1, num_rocks, 6), dtype=torch.float32, device=device)

        # Park loader away from bay during 2.5 s initial settle (exact W2/W3 parity!).
        park_pose = _t(loader.data.default_root_pose).clone()
        park_pose[0, 0] = -4.20 + env_origin[0]
        park_pose[0, 1] = 0.0 + env_origin[1]
        park_pose[0, 2] = 0.82 + env_origin[2]
        park_pose[0, 3:] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device)
        zero_root_vel = torch.zeros((1, 6), dtype=torch.float32, device=device)
        park_jpos = _t(loader.data.default_joint_pos).clone()
        park_jpos[0, steering_joint_ids[0]] = 0.0
        park_jpos[0, boom_joint_ids[0]] = 0.05
        park_jpos[0, bucket_joint_ids[0]] = 0.45
        zero_jvel = torch.zeros_like(park_jpos)

        loader.write_root_pose_to_sim_index(root_pose=park_pose, env_ids=env_ids)
        loader.write_root_velocity_to_sim_index(root_velocity=zero_root_vel, env_ids=env_ids)
        loader.write_joint_position_to_sim_index(position=park_jpos, env_ids=env_ids)
        loader.write_joint_velocity_to_sim_index(velocity=zero_jvel, env_ids=env_ids)
        gravel.write_body_pose_to_sim_index(body_poses=rock_poses, env_ids=env_ids)
        gravel.write_body_com_velocity_to_sim_index(body_velocities=zero_rock_vel, env_ids=env_ids)

        hold_cmd = V7PhysicalCommand(0.0, 0.0, 0.05, 0.45)
        for _ in range(25 * decimation):
            _apply_phys_cmd_targets(hold_cmd)
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(dt=dt)

        # Place loader cleanly at pre-locked apron spawn (-3.10, 0.0, 0.0), zero velocities.
        spawn_pose = park_pose.clone()
        spawn_pose[0, 0] = -3.10 + env_origin[0]
        spawn_pose[0, 1] = 0.0 + env_origin[1]
        spawn_pose[0, 2] = 0.82 + env_origin[2]
        spawn_jpos = park_jpos.clone()
        spawn_jpos[0, steering_joint_ids[0]] = 0.0
        spawn_jpos[0, boom_joint_ids[0]] = -0.10
        spawn_jpos[0, bucket_joint_ids[0]] = 0.45
        loader.write_root_pose_to_sim_index(root_pose=spawn_pose, env_ids=env_ids)
        loader.write_root_velocity_to_sim_index(root_velocity=zero_root_vel, env_ids=env_ids)
        loader.write_joint_position_to_sim_index(position=spawn_jpos, env_ids=env_ids)
        loader.write_joint_velocity_to_sim_index(velocity=zero_jvel, env_ids=env_ids)
        gravel.write_body_com_velocity_to_sim_index(body_velocities=zero_rock_vel, env_ids=env_ids)
        _apply_phys_cmd_targets(V7PhysicalCommand(0.0, 0.0, -0.10, 0.45))
        scene.write_data_to_sim()
        scene.update(dt=0.0)

    def _read_state_bundle(odom: V7EntryLocalOdomTracker, scoop_step_i: int, reset_odom: bool):
        root_pos_local_t = _t(loader.data.root_pos_w)[0] - env_origin
        root_quat_t = _t(loader.data.root_quat_w)[0:1]
        front_quat_t = _t(loader.data.body_quat_w)[0:1, front_body_id]
        root_lin_w = _t(loader.data.root_lin_vel_w)[0:1]
        root_ang_w = _t(loader.data.root_ang_vel_w)[0:1]
        lin_b = quat_rotate_inverse_torch(root_quat_t, root_lin_w)[0]
        ang_b = quat_rotate_inverse_torch(root_quat_t, root_ang_w)[0]
        rear_yaw = float(quat_to_yaw_torch(root_quat_t)[0].item())
        front_yaw = float(quat_to_yaw_torch(front_quat_t)[0].item())
        upright_z = float(quat_up_z_torch(root_quat_t)[0].item())

        jpos = _t(loader.data.joint_pos)[0]
        jvel = _t(loader.data.joint_vel)[0]
        steer_pos = float(jpos[steering_joint_ids[0]].item())
        boom_pos = float(jpos[boom_joint_ids[0]].item())
        bucket_pos = float(jpos[bucket_joint_ids[0]].item())
        steer_vel = float(jvel[steering_joint_ids[0]].item())
        boom_vel = float(jvel[boom_joint_ids[0]].item())
        bucket_vel = float(jvel[bucket_joint_ids[0]].item())
        w_vels = _t(loader.data.joint_vel)[0:1, wheel_joint_ids]
        l_vel = float(w_vels[:, left_cols].mean().item())
        r_vel = float(w_vels[:, right_cols].mean().item())
        w_mean = 0.5 * (l_vel + r_vel)
        w_diff = r_vel - l_vel

        rx = float(root_pos_local_t[0].item())
        ry = float(root_pos_local_t[1].item())
        rz = float(root_pos_local_t[2].item())
        speed_xy = float(math.hypot(float(root_lin_w[0, 0].item()), float(root_lin_w[0, 1].item())))

        if reset_odom:
            odom.reset((rx, ry), rear_yaw)
        state_18 = odom.build_state_18(
            root_xy=(rx, ry),
            root_yaw_rad=rear_yaw,
            lin_vel_b_xy=(float(lin_b[0].item()), float(lin_b[1].item())),
            ang_vel_bz=float(ang_b[2].item()),
            steer_pos=steer_pos,
            boom_pos=boom_pos,
            bucket_pos=bucket_pos,
            steer_vel=steer_vel,
            boom_vel=boom_vel,
            bucket_vel=bucket_vel,
            wheel_vel_mean=w_mean,
            wheel_vel_diff=w_diff,
            elapsed_s=float(scoop_step_i) * step_dt,
        )

        # Physical telemetry (bucket containment, bay wall clearance, hopper delivery, rock velocities).
        rock_pos_t = _t(gravel.data.body_pos_w) - env_origin.view(1, 1, 3)
        rock_vel_t = _t(gravel.data.body_lin_vel_w)
        bkt_pos_t = _t(loader.data.body_pos_w)[:, bucket_body_id] - env_origin.unsqueeze(0)
        bkt_quat_t = _t(loader.data.body_quat_w)[:, bucket_body_id]

        contained_t, _cnt_t, mass_t, lip_t = compute_bucket_containment_torch(
            rock_pos_local=rock_pos_t,
            bucket_pos_local=bkt_pos_t,
            bucket_quat_wxyz=bkt_quat_t,
            particle_masses=particle_masses_t,
        )
        wall_clr_t, _in_bay_t = compute_bay_wall_clearance_torch(
            bucket_pos_local=bkt_pos_t,
            bucket_quat_wxyz=bkt_quat_t,
        )

        rock_pos_np = rock_pos_t[0].detach().cpu().numpy()
        rock_vel_np = rock_vel_t[0].detach().cpu().numpy()
        contained_np = contained_t[0].detach().cpu().numpy().astype(bool)
        stable_mask, _s_cnt, stable_mass_kg = compute_hopper_delivered_rocks(
            rock_pos_np, rock_vel_np, particle_masses_np, exclude_mask=contained_np
        )
        stable_ids = frozenset(int(i) for i in np.nonzero(stable_mask)[0].tolist())
        hopper_clr = compute_hopper_chassis_clearance_m(rx, ry, rear_yaw, front_yaw)

        x_lo, x_hi = V7_MULTISCOOP_YARD_X_BOUNDS
        y_lo, y_hi = V7_MULTISCOOP_YARD_Y_BOUNDS
        non_finite = not (
            math.isfinite(rx)
            and math.isfinite(ry)
            and math.isfinite(rz)
            and bool(np.isfinite(state_18).all())
        )
        safety = {
            "loader_flipped": bool(upright_z < V7_MULTISCOOP_MIN_UPRIGHT_Z),
            "loader_oob": bool(rx < x_lo or rx > x_hi or ry < y_lo or ry > y_hi or rz < -0.5 or rz > 4.5),
            "hopper_collision": bool(hopper_clr <= 0.0),
            "non_finite": bool(non_finite),
        }
        snap = V7VCycleSnapshot(
            root_x_m=rx,
            root_y_m=ry,
            root_speed_m_s=speed_xy,
            rear_heading_rad=rear_yaw,
            front_heading_rad=front_yaw,
            steering_rad=steer_pos,
            boom_rad=boom_pos,
            bucket_rad=bucket_pos,
            wheel_vel_mean=w_mean,
            contained_mass_kg=float(mass_t[0].item()),
            bay_wall_clearance_m=float(wall_clr_t[0].item()),
            hopper_chassis_clearance_m=hopper_clr,
            scoop_odom_max_dx_m=float(odom.max_dx_m),
            stable_hopper_ids=stable_ids,
            stable_hopper_mass_kg=stable_mass_kg,
            safety_flags=safety,
        )
        extra = {
            "state_18": state_18,
            "lip_pos": lip_t[0].detach().cpu().numpy(),
            "bucket_pos": bkt_pos_t[0].detach().cpu().numpy(),
            "rock_pos": rock_pos_np,
            "rock_vel": rock_vel_np,
            "contained_mask": contained_np,
        }
        return snap, extra

    scenario_reports: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    try:
        with torch.inference_mode():
            for mode_name in eval_modes:
                t_ep = time.perf_counter()
                mode_slot_idx = ALL_PILE_MODES.index(mode_name)
                _reset_scene_for_mode(mode_name, mode_slot_idx)

                planner_cfg = V7VCyclePlannerConfig(
                    target_cycles=int(args.cycles),
                    episode_budget_s=float(args.episode_budget_s),
                    local_scoop_budget_s=float(args.local_scoop_budget_s),
                    dump_bucket_open_rad=1.82 if args.quarry_bucket else 1.30,
                    dump_bucket_shake_rad=1.55 if args.quarry_bucket else 1.05,
                    dump_pour_boom_rad=0.64 if args.quarry_bucket else 0.52,
                    bucket_bounds=(-0.88, 1.86) if args.quarry_bucket else (-0.88, 1.30),
                )
                planner = WideYardV7VCyclePlanner(cfg=planner_cfg, contract=contract)
                odom = V7EntryLocalOdomTracker()
                hyd_filter = V7HydraulicActionFilter(hyd_cfg)
                flight_mon = RockFlightMonitor()
                baseline_pol = _StraightLineV7ScoopPolicy() if args.policy == "straight_baseline" else None

                prev_phys_cmd = V7PhysicalCommand(0.0, 0.0, -0.10, 0.45)
                scoop_step_i = 0
                cycle_best_mass = 0.0
                cycle_cut_lip_y = 0.0
                first_frame_after_reset = True

                writer = None
                mp4_path = None
                if overview_cam is not None and args.render_dir is not None:
                    import imageio.v2 as imageio

                    tag = "smooth" if args.smooth_hydraulics else "unfiltered"
                    mp4_path = args.render_dir / f"v7_w4_{policy_label}_{tag}_{mode_name}_{args.cycles}cyc.mp4"
                    writer = imageio.get_writer(str(mp4_path), fps=int(args.render_fps), codec="libx264", quality=8)

                max_total_steps = int(round(float(args.episode_budget_s) / step_dt)) + 5
                try:
                    for step_idx in range(max_total_steps):
                        if planner.is_done:
                            break

                        entering_scoop = planner.just_entered_scoop
                        if entering_scoop:
                            scoop_step_i = 0
                            cycle_best_mass = 0.0
                            cycle_cut_lip_y = 0.0
                            first_frame_after_reset = True
                            flight_mon.reset()
                            if conn is not None:
                                ipc_request(conn, {"command": "reset"})
                            if baseline_pol is not None:
                                baseline_pol.reset()

                        snap, extra = _read_state_bundle(odom, scoop_step_i, reset_odom=entering_scoop)
                        if entering_scoop:
                            hyd_filter.reset(
                                wheel_vel=snap.wheel_vel_mean,
                                steer_pos=snap.steering_rad,
                                boom_pos=snap.boom_rad,
                                bucket_pos=snap.bucket_rad,
                            )

                        # Capture onboard RGB during scoop (and during rendered steps for PiP).
                        need_cab_rgb = (planner.stage == V7VCycleStage.EXECUTE_SCOOP and conn is not None) or (
                            writer is not None and (step_idx % max(1, int(args.render_stride)) == 0)
                        )
                        cab_rgb = None
                        if need_cab_rgb:
                            flush_n = int(args.reset_flush_frames) if first_frame_after_reset else 0
                            cab_rgb = _capture_camera_rgb(policy_cam, sim, flush_frames=flush_n)
                            first_frame_after_reset = False

                        # Stream overview + cab-roof PiP frame directly to disk (O(1) RAM!).
                        if writer is not None and overview_cam is not None and (
                            step_idx % max(1, int(args.render_stride)) == 0
                        ):
                            ov_rgb = _capture_camera_rgb(
                                overview_cam,
                                sim,
                                eye=(-12.5, -14.0, 14.5),
                                target=(3.2, -2.2, 0.8),
                                flush_frames=1,
                            )
                            assert cab_rgb is not None
                            comp = _compose_multiscoop_frame(
                                ov_rgb,
                                cab_rgb,
                                policy_label=policy_label,
                                mode_name=mode_name,
                                cycle_idx=planner.cycle_index,
                                target_cycles=int(args.cycles),
                                stage_name=planner.stage.value,
                                elapsed_s=planner.elapsed_s,
                                bucket_mass_kg=snap.contained_mass_kg,
                                hopper_mass_kg=snap.stable_hopper_mass_kg,
                                total_pile_mass_kg=total_pile_mass_kg,
                                steer_deg=math.degrees(snap.steering_rad),
                            )
                            writer.append_data(comp)
                            if step_idx == 0 and args.render_dir is not None:
                                Image.fromarray(comp).save(
                                    args.render_dir / f"v7_w4_{policy_label}_{mode_name}_start.png"
                                )

                        # Compute scoop policy command ONLY when planner is in EXECUTE_SCOOP.
                        scoop_phys_cmd: V7PhysicalCommand | None = None
                        if planner.stage == V7VCycleStage.EXECUTE_SCOOP:
                            flight_mon.update(
                                extra["rock_pos"],
                                extra["rock_vel"],
                                extra["contained_mask"],
                                bucket_pos_local=extra["bucket_pos"],
                            )
                            if snap.contained_mass_kg > cycle_best_mass:
                                cycle_best_mass = float(snap.contained_mass_kg)
                                cycle_cut_lip_y = float(extra["lip_pos"][1])

                            if conn is not None:
                                assert cab_rgb is not None
                                reply = ipc_request(
                                    conn,
                                    {"command": "act", "state": extra["state_18"], "rgb": cab_rgb},
                                )
                                raw_act = np.asarray(reply["action"], dtype=np.float32)
                            else:
                                assert baseline_pol is not None
                                raw_act = baseline_pol.act_normalized(
                                    lip_x=float(extra["lip_pos"][0]),
                                    root_x=snap.root_x_m,
                                    bucket_rad=snap.bucket_rad,
                                    odom_max_dx=snap.scoop_odom_max_dx_m,
                                )

                            filt_act = hyd_filter.filter_normalized_action(
                                raw_act,
                                boom_pos=snap.boom_rad,
                                bucket_pos=snap.bucket_rad,
                                steer_pos=snap.steering_rad,
                                wheel_vel=snap.wheel_vel_mean,
                            )
                            scoop_phys_cmd = V7PhysicalCommand(
                                wheel_vel_rad_s=norm_to_phys(float(filt_act[0]), V7_WHEEL_RANGE),
                                steer_rad=norm_to_phys(float(filt_act[1]), V7_STEER_RANGE),
                                boom_rad=norm_to_phys(float(filt_act[2]), V7_BOOM_RANGE),
                                bucket_rad=norm_to_phys(float(filt_act[3]), V7_BUCKET_RANGE),
                                dump_valve_fast=False,
                            )
                            scoop_step_i += 1

                        prev_stage = planner.stage
                        cmd = planner.step(snap, scoop_cmd=scoop_phys_cmd)
                        if planner.just_finished_scoop:
                            planner.attach_scoop_telemetry(
                                cut_lip_y_m=cycle_cut_lip_y,
                                rock_flight_summary=flight_mon.summary(),
                            )
                        if planner.stage != prev_stage:
                            print(
                                f"  [{mode_name} c{planner.cycle_index}] t={planner.elapsed_s:5.1f}s "
                                f"{prev_stage.value} -> {planner.stage.value} "
                                f"(pos=({snap.root_x_m:+.2f},{snap.root_y_m:+.2f}) "
                                f"bkt={snap.contained_mass_kg:.0f}kg hop={snap.stable_hopper_mass_kg:.0f}kg "
                                f"hclr={snap.hopper_chassis_clearance_m:.2f}m)",
                                flush=True,
                            )

                        if cmd is None:
                            if writer is not None and overview_cam is not None and args.render_dir is not None:
                                ov_rgb = _capture_camera_rgb(
                                    overview_cam, sim, eye=(-12.5, -14.0, 14.5), target=(3.2, -2.2, 0.8), flush_frames=1
                                )
                                cab_end = _capture_camera_rgb(policy_cam, sim, flush_frames=0)
                                comp_end = _compose_multiscoop_frame(
                                    ov_rgb,
                                    cab_end,
                                    policy_label=policy_label,
                                    mode_name=mode_name,
                                    cycle_idx=planner.cycle_index,
                                    target_cycles=int(args.cycles),
                                    stage_name=planner.stage.value,
                                    elapsed_s=planner.elapsed_s,
                                    bucket_mass_kg=snap.contained_mass_kg,
                                    hopper_mass_kg=snap.stable_hopper_mass_kg,
                                    total_pile_mass_kg=total_pile_mass_kg,
                                    steer_deg=math.degrees(snap.steering_rad),
                                )
                                writer.append_data(comp_end)
                                Image.fromarray(comp_end).save(
                                    args.render_dir / f"v7_w4_{policy_label}_{mode_name}_final.png"
                                )
                            break

                        _step_physics_interpolated(
                            prev_phys_cmd,
                            cmd,
                            interpolate=bool(args.smooth_hydraulics or planner.stage != V7VCycleStage.EXECUTE_SCOOP),
                        )
                        prev_phys_cmd = cmd
                finally:
                    if writer is not None:
                        writer.close()

                verdict = evaluate_v7_multiscoop_episode(
                    cycle_records=planner.cycle_records,
                    safety_flags=planner.safety_flags,
                    elapsed_s=planner.elapsed_s,
                    total_pile_mass_kg=total_pile_mass_kg,
                    contract=contract,
                )
                ep_report = {
                    "mode": mode_name,
                    "particles": int(args.particles),
                    "target_cycles": int(args.cycles),
                    "smooth_hydraulics": bool(args.smooth_hydraulics),
                    "quarry_bucket": bool(args.quarry_bucket),
                    "stage": planner.stage.value,
                    "failure_reason": planner.failure_reason,
                    "safety_flags": dict(planner.safety_flags),
                    "evaluation": verdict,
                    "cycle_records": [
                        {k: v for k, v in rec.items() if k != "new_delivered_ids"}
                        for rec in planner.cycle_records
                    ],
                    "stage_history": planner.stage_history,
                    "wall_seconds": round(time.perf_counter() - t_ep, 2),
                    "video_path": str(mp4_path) if mp4_path is not None else None,
                }
                scenario_reports.append(ep_report)
                ep_spill_kg = sum(float(r.get("transit_spilled_mass_kg", 0.0)) for r in planner.cycle_records)
                ep_resq = sum(int(r.get("haul_resquare_count", 0)) for r in planner.cycle_records)
                print(
                    f"[SCENARIO DONE {mode_name:18s}] passed={verdict['passed']} "
                    f"cycles={verdict['completed_cycles']}/{args.cycles} "
                    f"delivered={verdict['total_delivered_mass_kg']:.1f}kg "
                    f"({verdict['clearing_ratio']*100:.1f}%) "
                    f"transit_spill={ep_spill_kg:.1f}kg resquare={ep_resq} "
                    f"wall_clr={verdict['min_bay_wall_clearance_m']:+.2f}m "
                    f"high_flung={verdict['total_high_flung_rock_steps']} "
                    f"sim_t={verdict['elapsed_s']:.1f}s wall={ep_report['wall_seconds']:.1f}s "
                    f"reasons={verdict['reasons']}",
                    flush=True,
                )
    finally:
        if conn is not None:
            if args.shutdown_server:
                try:
                    ipc_request(conn, {"command": "shutdown"})
                except Exception:
                    pass
            conn.close()

    n_scen = max(1, len(scenario_reports))
    n_passed = sum(1 for r in scenario_reports if r["evaluation"]["passed"])
    total_cycles_completed = sum(int(r["evaluation"]["completed_cycles"]) for r in scenario_reports)
    total_cycles_target = int(args.cycles) * len(scenario_reports)
    all_cycle_recs = [c for r in scenario_reports for c in r.get("cycle_records", [])]
    mean_transit_spill = (
        round(float(np.mean([float(c.get("transit_spilled_mass_kg", 0.0)) for c in all_cycle_recs])), 2)
        if all_cycle_recs
        else 0.0
    )
    total_resquare = sum(int(c.get("haul_resquare_count", 0)) for c in all_cycle_recs)
    summary = {
        "schema": "wheel_loader_wide_yard_v7_multiscoop_suite_v1",
        "policy_label": policy_label,
        "checkpoint_sha256": hello.get("checkpoint_sha256"),
        "privileged_features_used": False,
        "contract_sha256": contract.sha256(),
        "contract": contract.to_dict(),
        "smooth_hydraulics": bool(args.smooth_hydraulics),
        "quarry_bucket": bool(args.quarry_bucket),
        "hydraulic_config": hyd_cfg.to_dict(),
        "particles": int(args.particles),
        "pile_seed": int(args.pile_seed),
        "scenarios_total": len(scenario_reports),
        "scenarios_passed": n_passed,
        "scenario_pass_rate": round(n_passed / n_scen, 4),
        "cycles_completed": total_cycles_completed,
        "cycles_target": total_cycles_target,
        "mean_delivered_mass_kg": round(
            float(np.mean([r["evaluation"]["total_delivered_mass_kg"] for r in scenario_reports])), 2
        ),
        "mean_clearing_ratio": round(
            float(np.mean([r["evaluation"]["clearing_ratio"] for r in scenario_reports])), 4
        ),
        "mean_cycle_transit_spilled_mass_kg": mean_transit_spill,
        "total_haul_resquare_events": int(total_resquare),
        "mean_high_flung_rock_steps": round(
            float(np.mean([r["evaluation"]["total_high_flung_rock_steps"] for r in scenario_reports])), 2
        ),
        "all_wall_safe_rate": round(
            float(np.mean([r["evaluation"]["all_cycles_wall_safe"] for r in scenario_reports])), 4
        ),
        "wall_seconds": round(time.perf_counter() - t_all, 2),
        "scenarios": scenario_reports,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = args.output_json.parent / f".{args.output_json.name}.tmp"
    payload = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    with tmp_json.open("w", encoding="utf-8") as fh:
        fh.write(payload)
        fh.flush()
        import os as _os
        _os.fsync(fh.fileno())
    tmp_json.replace(args.output_json)
    print(
        f"[V7 MULTISCOOP SUITE DONE] policy={policy_label} smooth={args.smooth_hydraulics} "
        f"passed={n_passed}/{len(scenario_reports)} cycles={total_cycles_completed}/{total_cycles_target} "
        f"mean_deliv={summary['mean_delivered_mass_kg']:.1f}kg ({summary['mean_clearing_ratio']*100:.1f}%) "
        f"mean_high_flung={summary['mean_high_flung_rock_steps']:.1f} -> {args.output_json}",
        flush=True,
    )

    simulation_app.close()


if __name__ == "__main__":
    main()
