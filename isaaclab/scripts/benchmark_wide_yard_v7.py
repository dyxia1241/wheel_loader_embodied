#!/usr/bin/env python3
"""W1 Step 1 benchmark: RTX 3090 throughput, VRAM, and physical scoop stability
for the V7 8.40 m Wide Quarry Bay with 400 / 600 / 800 fine gravel rocks.

Run one configuration per fresh subprocess so GPU VRAM measurements are exact
and free of allocator carryover.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--mode",
    choices=("throughput", "scoop-smoke"),
    required=True,
)
parser.add_argument("--particles", type=int, default=600)
parser.add_argument("--num-envs", type=int, default=16)
parser.add_argument(
    "--pile-mode",
    choices=(
        "center_mound",
        "left_eccentric",
        "right_eccentric",
        "tall_steep",
        "flat_spread",
        "twin_peak_residual",
    ),
    default="center_mound",
)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--measure-steps", type=int, default=100)
parser.add_argument("--output-json", type=Path, required=True)
parser.add_argument("--preview-dir", type=Path, default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

# Enable cameras strictly only when preview rendering is requested.
if args.mode == "scoop-smoke" and args.preview_dir is not None:
    args.enable_cameras = True
args.headless = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import numpy as np
import torch
from PIL import Image

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import CameraCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils.math import quat_apply_inverse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from wheel_loader_task.wide_yard_v7_assets import GRAVEL_VARIANTS  # noqa: E402
from wheel_loader_task.wide_yard_v7_layout import (  # noqa: E402
    BAY_BACK_X_M,
    BAY_FRONT_X_M,
    BAY_INNER_HALF_WIDTH_M,
    compute_pile_heightmap_np,
)
from wheel_loader_task.wide_yard_v7_scene_cfg import (  # noqa: E402
    build_wide_yard_v7_scene_cfg,
    make_v7_sim_cfg,
)


def _nvidia_smi_used_mib() -> int:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def _make_preview_camera() -> CameraCfg:
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/PreviewCamera",
        update_period=0.0,
        height=720,
        width=1280,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=16.0,
            horizontal_aperture=24.0,
            clipping_range=(0.1, 1000.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(0.0, 0.0, 0.0, 1.0),
            convention="world",
        ),
    )


def _capture_rgb(camera, eye: tuple[float, float, float], target: tuple[float, float, float], sim) -> np.ndarray:
    eye_t = torch.tensor([eye], device=sim.device, dtype=torch.float32)
    target_t = torch.tensor([target], device=sim.device, dtype=torch.float32)
    camera.set_world_poses_from_view(eye_t, target_t)
    for _ in range(3):
        sim.render()
    camera.update(dt=0.0, force_recompute=True)
    out = camera.data.output["rgb"]
    tensor = out.torch if hasattr(out, "torch") else out
    rgb = tensor[0, ..., :3].detach().cpu().numpy()
    if rgb.dtype != np.uint8:
        if float(np.nanmax(rgb)) <= 1.0:
            rgb = rgb * 255.0
        rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(rgb)


def _particle_masses(count: int) -> np.ndarray:
    masses = np.empty(count, dtype=np.float32)
    for idx in range(count):
        mod = idx % 25
        v_idx = 0 if mod < 10 else (1 if mod < 19 else 2)
        masses[idx] = GRAVEL_VARIANTS[v_idx].mass_kg
    return masses


def _count_in_bucket(loader, gravel) -> tuple[int, float]:
    """Count rocks strictly inside the verified V6 physical bucket interior box."""
    bucket_idx = loader.find_bodies("bucket_link")[0][0]
    b_pos = loader.data.body_pos_w[0, bucket_idx]  # (3,)
    b_quat = loader.data.body_quat_w[0, bucket_idx]  # (4,) wxyz
    r_pos = gravel.data.object_pos_w[0]  # (N, 3)
    rel = r_pos - b_pos.unsqueeze(0)
    quat_rep = b_quat.unsqueeze(0).expand(rel.shape[0], -1)
    local = quat_apply_inverse(quat_rep, rel)
    inside = (
        (local[:, 0] >= 0.20)
        & (local[:, 0] <= 2.15)
        & (torch.abs(local[:, 1]) <= 1.32)
        & (local[:, 2] >= -0.32)
        & (local[:, 2] <= 0.68)
    )
    mask_np = inside.detach().cpu().numpy()
    masses = _particle_masses(mask_np.shape[0])
    return int(mask_np.sum()), float(masses[mask_np].sum())


def _apply_loader_action(
    loader,
    wheel_ids,
    steer_id,
    boom_id,
    bucket_id,
    *,
    wheel_vel: float,
    steer_rad: float,
    boom_rad: float,
    bucket_rad: float,
) -> None:
    num_envs = loader.num_instances
    dev = loader.device
    w_cmd = torch.full((num_envs, len(wheel_ids)), wheel_vel, device=dev)
    s_cmd = torch.full((num_envs, 1), steer_rad, device=dev)
    bm_cmd = torch.full((num_envs, 1), boom_rad, device=dev)
    bk_cmd = torch.full((num_envs, 1), bucket_rad, device=dev)
    loader.set_joint_velocity_target(w_cmd, joint_ids=wheel_ids)
    loader.set_joint_position_target(s_cmd, joint_ids=[steer_id])
    loader.set_joint_position_target(bm_cmd, joint_ids=[boom_id])
    loader.set_joint_position_target(bk_cmd, joint_ids=[bucket_id])


def run_benchmark() -> dict:
    decimation = 12  # 10 Hz policy rate on 120 Hz physics (matches V6 RL contract)
    dt = 1.0 / 120.0
    policy_dt = dt * decimation
    num_envs = 1 if args.mode == "scoop-smoke" else int(args.num_envs)
    render_enabled = args.mode == "scoop-smoke" and args.preview_dir is not None

    t_init0 = time.perf_counter()
    sim_cfg = make_v7_sim_cfg(
        dt=dt,
        render_interval=100000 if not render_enabled else decimation,
        device="cuda:0",
        high_particle_budget=(num_envs * args.particles >= 4000),
    )
    sim = SimulationContext(sim_cfg)

    scene_cfg = build_wide_yard_v7_scene_cfg(
        num_envs=num_envs,
        particle_count=args.particles,
        pile_mode=args.pile_mode,
        seed=args.seed,
        replicate_physics=(num_envs > 1),
        clone_in_fabric=(num_envs > 1),
    )
    if render_enabled:
        scene_cfg.preview_camera = _make_preview_camera()

    scene = InteractiveScene(scene_cfg)
    sim.reset()
    scene.reset()
    init_wall_s = time.perf_counter() - t_init0

    loader = scene["loader"]
    gravel = scene["gravel"]
    wheel_ids = loader.find_joints(".*_wheel_joint")[0]
    steer_id = loader.find_joints("articulation_joint")[0][0]
    boom_id = loader.find_joints("boom_lift_joint")[0][0]
    bucket_id = loader.find_joints("bucket_tilt_joint")[0][0]

    def step_policy(wheel_vel: float, steer_rad: float, boom_rad: float, bucket_rad: float) -> None:
        _apply_loader_action(
            loader,
            wheel_ids,
            steer_id,
            boom_id,
            bucket_id,
            wheel_vel=wheel_vel,
            steer_rad=steer_rad,
            boom_rad=boom_rad,
            bucket_rad=bucket_rad,
        )
        for _ in range(decimation):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(dt=dt)

    # Phase 1: 2.5 s natural pile settle (25 policy steps) so tall 1600-2000 rock banks settle calmly.
    settle_steps = 25
    with torch.inference_mode():
        for _ in range(settle_steps):
            step_policy(0.0, 0.0, 0.05, 0.45)

    pos_w = gravel.data.object_pos_w - scene.env_origins.unsqueeze(1)  # (E, N, 3)
    vel_w = gravel.data.object_lin_vel_w
    speed = torch.linalg.norm(vel_w, dim=-1)
    settle_nan = int(torch.isnan(pos_w).any().item() or torch.isnan(vel_w).any().item())
    settle_tunnel = int((pos_w[..., 2] < -0.05).sum().item())
    settle_max_speed = float(speed.max().item())
    settle_p95_speed = float(torch.quantile(speed.flatten(), 0.95).item())
    env0_pos_np = pos_w[0].detach().cpu().numpy()
    hgrid, cgrid = compute_pile_heightmap_np(env0_pos_np)

    result: dict = {
        "mode": args.mode,
        "particles": args.particles,
        "num_envs": num_envs,
        "total_rigid_rocks": num_envs * args.particles,
        "pile_mode": args.pile_mode,
        "init_wall_s": round(init_wall_s, 2),
        "settle": {
            "nan_detected": bool(settle_nan),
            "tunnel_below_floor_count": settle_tunnel,
            "max_speed_m_s": round(settle_max_speed, 4),
            "p95_speed_m_s": round(settle_p95_speed, 4),
            "pile_peak_z_m": round(float(hgrid.max()), 3),
            "pile_y_span_m": [
                round(float(env0_pos_np[:, 1].min()), 3),
                round(float(env0_pos_np[:, 1].max()), 3),
            ],
            "occupied_heightmap_cells": int((cgrid > 0).sum()),
        },
    }

    if args.mode == "scoop-smoke":
        if render_enabled:
            args.preview_dir.mkdir(parents=True, exist_ok=True)
            cam = scene["preview_camera"]
            overview = _capture_rgb(cam, (-5.8, -9.8, 7.6), (7.2, 0.0, 0.9), sim)
            Image.fromarray(overview).save(
                args.preview_dir / f"v7_w1_{args.pile_mode}_{args.particles}_settled_overview.png"
            )
            closeup = _capture_rgb(cam, (3.2, -5.0, 3.2), (9.0, 0.0, 0.65), sim)
            Image.fromarray(closeup).save(
                args.preview_dir / f"v7_w1_{args.pile_mode}_{args.particles}_pile_closeup.png"
            )

        # Phase 2: Open-loop physical scoop smoke test (lower -> drive in -> curl -> lift & retract).
        # Target steer angle biases toward pile centroid y so even eccentric piles get probed.
        pile_cy = float(env0_pos_np[:, 1].mean())
        target_steer = float(np.clip(pile_cy * 0.14, -0.35, 0.35))
        peak_speed = 0.0
        max_tunnel = 0
        peak_in_bucket = 0
        peak_mass_kg = 0.0

        with torch.inference_mode():
            # Approach & lower blade to ground level (3.2 s)
            for _ in range(32):
                step_policy(2.8, target_steer * 0.5, -0.14, 0.52)
            # Penetrate into gravel pile (3.5 s)
            for _ in range(35):
                step_policy(2.4, 0.0, -0.15, 0.42)
                c, m = _count_in_bucket(loader, gravel)
                peak_in_bucket = max(peak_in_bucket, c)
                peak_mass_kg = max(peak_mass_kg, m)
                pos_now = gravel.data.object_pos_w - scene.env_origins.unsqueeze(1)
                peak_speed = max(peak_speed, float(torch.linalg.norm(gravel.data.object_lin_vel_w, dim=-1).max().item()))
                max_tunnel = max(max_tunnel, int((pos_now[..., 2] < -0.05).sum().item()))
            # Curl & crowd gently to fill bucket (2.0 s)
            for _ in range(20):
                step_policy(0.7, 0.0, -0.08, -0.68)
            # Lift & back out cleanly (2.5 s)
            for _ in range(25):
                step_policy(-1.8, 0.0, 0.42, -0.78)
            # Hold lifted in air (1.0 s) to confirm zero seam leakage through bucket floor
            for _ in range(10):
                step_policy(0.0, 0.0, 0.42, -0.78)

        final_count, final_mass_kg = _count_in_bucket(loader, gravel)
        pos_end = gravel.data.object_pos_w - scene.env_origins.unsqueeze(1)
        vel_end = gravel.data.object_lin_vel_w
        end_nan = bool(torch.isnan(pos_end).any().item() or torch.isnan(vel_end).any().item())
        end_tunnel = int((pos_end[..., 2] < -0.05).sum().item())
        oob_mask = (
            (pos_end[0, :, 0] < -8.0)
            | (pos_end[0, :, 0] > BAY_BACK_X_M + 2.0)
            | (torch.abs(pos_end[0, :, 1]) > BAY_INNER_HALF_WIDTH_M + 3.0)
            | (pos_end[0, :, 2] > 5.0)
        )

        if render_enabled:
            cam = scene["preview_camera"]
            lifted = _capture_rgb(cam, (-1.8, -6.5, 4.2), (4.8, 0.0, 1.3), sim)
            Image.fromarray(lifted).save(
                args.preview_dir / f"v7_w1_{args.pile_mode}_{args.particles}_scooped_lifted.png"
            )
            bucket_front = _capture_rgb(cam, (8.6, -4.8, 3.2), (4.2, 0.0, 1.45), sim)
            Image.fromarray(bucket_front).save(
                args.preview_dir / f"v7_w1_{args.pile_mode}_{args.particles}_bucket_front.png"
            )

        result["scoop_smoke"] = {
            "peak_in_bucket_count": peak_in_bucket,
            "peak_in_bucket_mass_kg": round(peak_mass_kg, 2),
            "retained_lifted_count": final_count,
            "retained_lifted_mass_kg": round(final_mass_kg, 2),
            "nan_detected": end_nan,
            "max_tunnel_below_floor_count": max(max_tunnel, end_tunnel),
            "out_of_bounds_count": int(oob_mask.sum().item()),
            "peak_rock_speed_m_s": round(peak_speed, 3),
            "gpu_vram_used_mib": _nvidia_smi_used_mib(),
        }
    else:
        # Phase 2 (throughput mode): measure active driving + digging steps across all num_envs!
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        max_vram_mib = _nvidia_smi_used_mib()
        nan_any = False
        tunnel_max = 0
        with torch.inference_mode():
            for step_idx in range(args.measure_steps):
                # Drive into pile for first 60 steps, curl + lift for last 40 steps
                # so PhysX GPU contact solver is stressed under real digging load!
                if step_idx < 60:
                    step_policy(2.5, 0.0, -0.14, 0.45)
                elif step_idx < 80:
                    step_policy(0.6, 0.0, -0.05, -0.65)
                else:
                    step_policy(-1.5, 0.0, 0.38, -0.75)
                if step_idx in (30, 60, args.measure_steps - 1):
                    max_vram_mib = max(max_vram_mib, _nvidia_smi_used_mib())
                    pos_now = gravel.data.object_pos_w - scene.env_origins.unsqueeze(1)
                    if torch.isnan(pos_now).any().item():
                        nan_any = True
                    tunnel_max = max(tunnel_max, int((pos_now[..., 2] < -0.05).sum().item()))

        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        total_policy_steps = num_envs * args.measure_steps
        policy_fps = total_policy_steps / wall_s
        realtime_factor = (total_policy_steps * policy_dt) / wall_s
        # Reference PPO run estimate: 300 iters x 24 rollout steps x num_envs = 7,200 * num_envs steps;
        # scale to a fixed 1.5M policy-step RL budget for apples-to-apples wall-clock comparison!
        est_1_5m_steps_min = (1_500_000.0 / policy_fps) / 60.0

        result["throughput"] = {
            "measure_policy_steps_per_env": args.measure_steps,
            "total_policy_steps": total_policy_steps,
            "wall_time_s": round(wall_s, 3),
            "policy_steps_per_s": round(policy_fps, 1),
            "sim_realtime_factor": round(realtime_factor, 2),
            "est_1p5m_rl_steps_min": round(est_1_5m_steps_min, 1),
            "gpu_vram_peak_mib": max_vram_mib,
            "nan_detected": nan_any,
            "max_tunnel_below_floor_count": tunnel_max,
        }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("BENCHMARK_RESULT", json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    try:
        run_benchmark()
    finally:
        simulation_app.close()
