#!/usr/bin/env python3
"""Run a fixed-loader, twelve-particle bucket curl retention canary headlessly."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--settle-steps", type=int, default=120)
parser.add_argument("--sweep-steps", type=int, default=840)
parser.add_argument("--hold-steps", type=int, default=120)
parser.add_argument("--minimum-retained", type=int, default=8)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=False)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import psutil
import torch

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene
from isaaclab.utils.math import quat_apply, quat_apply_inverse


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from wheel_loader_task.wheel_loader_granular_multicycle_env_cfg import (  # noqa: E402
    WheelLoaderGranularMultiCycleEnvCfg,
)
from wheel_loader_task.wheel_loader_granular_multicycle_scene_cfg import (  # noqa: E402
    GranularBucketRetentionSceneCfg,
)


SIM_DT = 1.0 / 120.0
PARTICLE_COUNT = 12
START_BUCKET_RAD = 0.35
END_BUCKET_RAD = -0.82
FIXED_BOOM_RAD = 0.08
BUCKET_VELOCITY_LIMIT_RAD_S = 0.16


def local_particle_positions(device: torch.device | str) -> torch.Tensor:
    """Return one supported particle layer safely inside the physical bucket."""

    return torch.tensor(
        [
            (x, y, -0.20)
            for x in (0.45, 0.85, 1.25)
            for y in (-0.72, -0.24, 0.24, 0.72)
        ],
        dtype=torch.float32,
        device=device,
    )


def local_bounds(local: torch.Tensor) -> dict[str, list[float]]:
    return {
        name: [
            round(float(local[:, axis].min().item()), 4),
            round(float(local[:, axis].max().item()), 4),
        ]
        for axis, name in enumerate(("x", "y", "z"))
    }


def main() -> None:
    if not 60 <= args.settle_steps <= 360:
        raise ValueError("--settle-steps must lie in [60, 360].")
    if not 600 <= args.sweep_steps <= 1200:
        raise ValueError("--sweep-steps must lie in [600, 1200].")
    if not 60 <= args.hold_steps <= 360:
        raise ValueError("--hold-steps must lie in [60, 360].")
    if not 1 <= args.minimum_retained <= PARTICLE_COUNT:
        raise ValueError("--minimum-retained must lie in [1, 12].")

    process = psutil.Process()
    peak_rss = process.memory_info().rss
    started = time.perf_counter()
    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(
            dt=SIM_DT,
            render_interval=100000,
            device=args.device,
        )
    )
    scene = InteractiveScene(
        GranularBucketRetentionSceneCfg(
            num_envs=1,
            env_spacing=24.0,
            replicate_physics=True,
            clone_in_fabric=True,
        )
    )
    sim.reset()

    loader = scene["loader"]
    particles = scene["payload_cubes"]
    if particles.num_bodies != PARTICLE_COUNT:
        raise RuntimeError("Bucket canary must contain exactly twelve particles.")

    wheel_ids, _ = loader.find_joints([".*_wheel_joint"])
    steering_ids, _ = loader.find_joints(["articulation_joint"])
    boom_ids, _ = loader.find_joints(["boom_lift_joint"])
    bucket_ids, _ = loader.find_joints(["bucket_tilt_joint"])
    bucket_body_ids, _ = loader.find_bodies(["bucket_link"])
    position_ids = steering_ids + boom_ids + bucket_ids
    if not (
        len(wheel_ids) == 4
        and len(steering_ids) == 1
        and len(boom_ids) == 1
        and len(bucket_ids) == 1
        and len(bucket_body_ids) == 1
    ):
        raise RuntimeError("Unexpected loader joint/body topology in bucket canary.")

    root_pose = loader.data.default_root_pose.torch.clone()
    root_pose[:, :3] += scene.env_origins
    zero_root_velocity = torch.zeros_like(loader.data.default_root_vel.torch)
    joint_position = loader.data.default_joint_pos.torch.clone()
    joint_position[:, steering_ids[0]] = 0.0
    joint_position[:, boom_ids[0]] = FIXED_BOOM_RAD
    joint_position[:, bucket_ids[0]] = START_BUCKET_RAD
    loader.write_root_pose_to_sim_index(root_pose=root_pose)
    loader.write_root_velocity_to_sim_index(root_velocity=zero_root_velocity)
    loader.write_joint_position_to_sim_index(position=joint_position)
    loader.write_joint_velocity_to_sim_index(
        velocity=torch.zeros_like(loader.data.default_joint_vel.torch)
    )
    loader.write_joint_velocity_limit_to_sim_index(
        limits=torch.full(
            (1, 1),
            BUCKET_VELOCITY_LIMIT_RAD_S,
            device=loader.device,
        ),
        joint_ids=bucket_ids,
    )
    scene.reset()

    position_target = joint_position[:, position_ids].clone()
    wheel_target = torch.zeros((1, len(wheel_ids)), device=loader.device)
    root_reference = root_pose.clone()
    max_boom_error = 0.0
    max_root_drift = 0.0

    def step(bucket_target: float, steps: int) -> None:
        nonlocal max_boom_error, max_root_drift, peak_rss
        for _ in range(steps):
            position_target[:, 0] = 0.0
            position_target[:, 1] = FIXED_BOOM_RAD
            position_target[:, 2] = bucket_target
            loader.set_joint_position_target_index(
                target=position_target,
                joint_ids=position_ids,
            )
            loader.set_joint_velocity_target_index(
                target=wheel_target,
                joint_ids=wheel_ids,
            )
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(SIM_DT)
            boom_error = torch.abs(
                loader.data.joint_pos.torch[:, boom_ids[0]] - FIXED_BOOM_RAD
            ).max()
            root_drift_now = torch.linalg.vector_norm(
                loader.data.root_pos_w.torch[:, :2] - root_reference[:, :2], dim=-1
            ).max()
            max_boom_error = max(max_boom_error, float(boom_error.item()))
            max_root_drift = max(max_root_drift, float(root_drift_now.item()))
            peak_rss = max(peak_rss, process.memory_info().rss)

    # Let the commanded articulation settle before inserting the test payload.
    step(START_BUCKET_RAD, 30)
    root_reference = loader.data.root_pos_w.torch.clone()
    max_boom_error = 0.0
    max_root_drift = 0.0
    bucket_position = loader.data.body_pos_w.torch[:, bucket_body_ids[0]]
    bucket_quaternion = loader.data.body_quat_w.torch[:, bucket_body_ids[0]]
    particle_local = local_particle_positions(loader.device)
    particle_world = bucket_position[0] + quat_apply(
        bucket_quaternion[0].expand(PARTICLE_COUNT, -1),
        particle_local,
    )
    particle_pose = particles.data.body_pose_w.torch.clone()
    particle_pose[0, :, :3] = particle_world
    particle_pose[0, :, 3:] = bucket_quaternion[0].expand(PARTICLE_COUNT, -1)
    particles.write_body_pose_to_sim_index(body_poses=particle_pose)
    particles.write_body_com_velocity_to_sim_index(
        body_velocities=torch.zeros_like(particles.data.body_vel_w.torch)
    )

    task_cfg = WheelLoaderGranularMultiCycleEnvCfg()

    def support_mask(local: torch.Tensor) -> torch.Tensor:
        return (
            (local[:, 0] >= task_cfg.bucket_local_x_range[0])
            & (local[:, 0] <= task_cfg.bucket_local_x_range[1])
            & (torch.abs(local[:, 1]) <= task_cfg.bucket_local_abs_y_max)
            & (local[:, 2] >= task_cfg.bucket_local_z_range[0])
            & (local[:, 2] <= task_cfg.bucket_local_z_range[1])
        )

    def supported_state() -> tuple[torch.Tensor, torch.Tensor]:
        bucket_position_now = loader.data.body_pos_w.torch[0, bucket_body_ids[0]]
        bucket_quaternion_now = loader.data.body_quat_w.torch[0, bucket_body_ids[0]]
        local = quat_apply_inverse(
            bucket_quaternion_now.expand(PARTICLE_COUNT, -1),
            particles.data.body_pos_w.torch[0] - bucket_position_now,
        )
        return support_mask(local), local

    injected_local = particle_local
    injected_supported = support_mask(injected_local)
    step(START_BUCKET_RAD, args.settle_steps)
    initial_supported, initial_local = supported_state()
    always_supported = initial_supported.clone()
    minimum_supported = int(initial_supported.sum().item())
    angle_trace = [
        {
            "commanded_bucket_rad": START_BUCKET_RAD,
            "measured_bucket_rad": round(
                float(loader.data.joint_pos.torch[0, bucket_ids[0]].item()), 5
            ),
            "supported_particles": int(initial_supported.sum().item()),
        }
    ]
    sample_indices = {
        max(1, round(args.sweep_steps * fraction / 8.0))
        for fraction in range(1, 9)
    }
    for index in range(args.sweep_steps):
        fraction = float(index + 1) / float(args.sweep_steps)
        target = START_BUCKET_RAD + fraction * (END_BUCKET_RAD - START_BUCKET_RAD)
        step(target, 1)
        supported, _ = supported_state()
        always_supported &= supported
        minimum_supported = min(minimum_supported, int(supported.sum().item()))
        if index + 1 in sample_indices:
            angle_trace.append(
                {
                    "commanded_bucket_rad": round(target, 5),
                    "measured_bucket_rad": round(
                        float(
                            loader.data.joint_pos.torch[0, bucket_ids[0]].item()
                        ),
                        5,
                    ),
                    "supported_particles": int(supported.sum().item()),
                }
            )
    for _ in range(args.hold_steps):
        step(END_BUCKET_RAD, 1)
        supported, _ = supported_state()
        always_supported &= supported
        minimum_supported = min(minimum_supported, int(supported.sum().item()))
    final_supported, final_local = supported_state()

    injected_count = int(injected_supported.sum().item())
    initial_count = int(initial_supported.sum().item())
    final_count = int(final_supported.sum().item())
    always_supported_count = int(always_supported.sum().item())
    measured_boom = float(loader.data.joint_pos.torch[0, boom_ids[0]].item())
    measured_bucket = float(loader.data.joint_pos.torch[0, bucket_ids[0]].item())
    root_drift = torch.linalg.vector_norm(
        loader.data.root_pos_w.torch[0, :2] - root_reference[0, :2]
    )
    finite = bool(
        torch.isfinite(loader.data.root_pose_w.torch).all().item()
        and torch.isfinite(particles.data.body_pose_w.torch).all().item()
    )
    passed = bool(
        finite
        and injected_count == PARTICLE_COUNT
        and initial_count >= args.minimum_retained
        and minimum_supported >= args.minimum_retained
        and final_count >= args.minimum_retained
        and always_supported_count >= args.minimum_retained
        and float(root_drift.item()) <= 0.02
        and max_root_drift <= 0.02
        and max_boom_error <= 0.04
        and abs(measured_bucket - END_BUCKET_RAD) <= 0.03
    )
    report = {
        "schema": "wheel_loader_bucket_retention_canary_v1",
        "status": "passed" if passed else "failed",
        "headless": bool(args.headless),
        "cameras_enabled": False,
        "num_envs": 1,
        "particle_count": PARTICLE_COUNT,
        "minimum_retained": args.minimum_retained,
        "injected_supported_particles": injected_count,
        "initial_supported_particles": initial_count,
        "minimum_supported_particles": minimum_supported,
        "final_supported_particles": final_count,
        "always_supported_particles": always_supported_count,
        "retained_fraction": round(final_count / PARTICLE_COUNT, 4),
        "injected_local_bounds": local_bounds(injected_local),
        "initial_local_bounds": local_bounds(initial_local),
        "final_local_bounds": local_bounds(final_local),
        "angle_trace": angle_trace,
        "commanded_bucket_range_rad": [START_BUCKET_RAD, END_BUCKET_RAD],
        "measured_final_bucket_rad": round(measured_bucket, 5),
        "fixed_boom_rad": FIXED_BOOM_RAD,
        "measured_final_boom_rad": round(measured_boom, 5),
        "max_boom_error_rad": round(max_boom_error, 6),
        "root_xy_drift_m": round(float(root_drift.item()), 6),
        "max_root_xy_drift_m": round(max_root_drift, 6),
        "settle_steps": args.settle_steps,
        "sweep_steps": args.sweep_steps,
        "hold_steps": args.hold_steps,
        "simulated_seconds": round(
            (30 + args.settle_steps + args.sweep_steps + args.hold_steps) * SIM_DT,
            4,
        ),
        "finite_state": finite,
        "peak_process_rss_gib": round(peak_rss / 1024**3, 3),
        "wall_seconds": round(time.perf_counter() - started, 3),
        "training_started": False,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(args.report.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.report)
    print("BUCKET_RETENTION_CANARY " + json.dumps(report), flush=True)
    if not passed:
        raise RuntimeError("Bucket retention canary did not meet its physical gate.")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
