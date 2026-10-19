#!/usr/bin/env python3
"""Run a deterministic mobile scoop/lift demo, optionally recording an MP4."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=None, help="Optional MP4 output path.")
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--duration", type=float, default=10.5)
parser.add_argument("--require-success", action="store_true")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=False)
args_cli = parser.parse_args()
if args_cli.output is not None:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import imageio_ffmpeg
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import CameraCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from wheel_loader_task.wheel_loader_mobile_scene_cfg import (  # noqa: E402
    MobileCubeScoopSceneCfg,
    PILE_CUBE_COUNT,
    PILE_CUBE_SIDE_M,
)


SIM_DT = 1.0 / 120.0
CONTROL_KEYFRAMES = (
    # time_s, wheel_velocity_rad_s, boom_angle_rad, bucket_angle_rad
    (0.00, 0.00, -0.17, 0.58),
    (0.60, 0.00, -0.17, 0.58),
    (0.90, 1.00, -0.17, 0.58),
    (2.80, 1.00, -0.17, 0.58),
    # Keep driving into the pile before and throughout the low curl phase.
    (3.20, 0.45, -0.17, 0.55),
    (5.60, 0.40, -0.17, -0.40),
    # Lift only after the bucket has closed around the captured blocks.
    (5.90, 0.10, -0.10, -0.40),
    (8.70, 0.00, 0.42, -0.40),
    (9.40, -0.22, 0.42, -0.40),
    (10.00, 0.00, 0.42, -0.40),
    (10.50, 0.00, 0.42, -0.40),
)


def smoothstep(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def scripted_targets(time_s: float) -> tuple[float, float, float]:
    for start, end in zip(CONTROL_KEYFRAMES, CONTROL_KEYFRAMES[1:]):
        if time_s <= end[0]:
            alpha = smoothstep((time_s - start[0]) / (end[0] - start[0]))
            return tuple(start[index] + alpha * (end[index] - start[index]) for index in range(1, 4))
    return CONTROL_KEYFRAMES[-1][1:]


def camera_config() -> CameraCfg:
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/DemoCamera",
        update_period=0.0,
        height=args_cli.height,
        width=args_cli.width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=31.0,
            focus_distance=13.0,
            horizontal_aperture=22.5,
            clipping_range=(0.1, 1000.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            convention="world",
        ),
    )


def reset_scene(scene: InteractiveScene) -> None:
    loader = scene["loader"]
    root_pose = loader.data.default_root_pose.torch.clone()
    root_pose[:, :3] += scene.env_origins
    loader.write_root_pose_to_sim_index(root_pose=root_pose)
    loader.write_root_velocity_to_sim_index(root_velocity=loader.data.default_root_vel.torch.clone())
    loader.write_joint_position_to_sim_index(position=loader.data.default_joint_pos.torch.clone())
    loader.write_joint_velocity_to_sim_index(velocity=loader.data.default_joint_vel.torch.clone())

    cubes = scene["payload_cubes"]
    cube_poses = cubes.data.default_body_pose.torch.clone()
    cube_poses[..., :3] += scene.env_origins.unsqueeze(1)
    cubes.write_body_pose_to_sim_index(body_poses=cube_poses)
    cubes.write_body_com_velocity_to_sim_index(
        body_velocities=cubes.data.default_body_vel.torch.clone()
    )
    scene.reset()


def rgb_frame(camera) -> np.ndarray:
    output = camera.data.output["rgb"]
    tensor = output.torch if hasattr(output, "torch") else output
    rgb = tensor[0, ..., :3].detach().cpu().numpy()
    if rgb.dtype != np.uint8:
        if float(np.nanmax(rgb)) <= 1.0:
            rgb = rgb * 255.0
        rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(rgb)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def containment_state(scene: InteractiveScene, bucket_body_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    loader = scene["loader"]
    cubes = scene["payload_cubes"]
    bucket_pos = loader.data.body_pos_w.torch[:, bucket_body_id]
    bucket_quat = loader.data.body_quat_w.torch[:, bucket_body_id]
    cube_pos = cubes.data.body_pos_w.torch
    count = cube_pos.shape[1]
    delta = cube_pos - bucket_pos.unsqueeze(1)
    local = quat_apply_inverse(
        bucket_quat.unsqueeze(1).expand(-1, count, -1).reshape(-1, 4),
        delta.reshape(-1, 3),
    ).reshape(1, count, 3)
    contained = (
        (local[..., 0] >= -0.12)
        & (local[..., 0] <= 1.65)
        & (torch.abs(local[..., 1]) <= 0.92)
        & (local[..., 2] >= -0.62)
        & (local[..., 2] <= 0.52)
    )
    return contained, local


def main() -> None:
    if not 3.0 <= args_cli.duration <= 12.0:
        raise ValueError("--duration must be between 3 and 12 seconds.")
    if args_cli.output is not None:
        if args_cli.output.suffix.lower() != ".mp4":
            raise ValueError("--output must use the .mp4 suffix")
        if not 320 <= args_cli.width <= 1280 or not 240 <= args_cli.height <= 720:
            raise ValueError("Resolution is limited to 320x240 through 1280x720.")
        if args_cli.width % 2 or args_cli.height % 2:
            raise ValueError("MP4 width and height must be even.")
        if not 1 <= args_cli.fps <= 30 or round(1.0 / (SIM_DT * args_cli.fps)) != 4:
            raise ValueError("This demo currently records at exactly 30 FPS.")

    sim_cfg = sim_utils.SimulationCfg(dt=SIM_DT, render_interval=4, device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    scene_cfg = MobileCubeScoopSceneCfg(
        num_envs=1,
        env_spacing=18.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )
    if args_cli.output is not None:
        scene_cfg.camera = camera_config()
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    reset_scene(scene)

    loader = scene["loader"]
    if loader.is_fixed_base:
        raise RuntimeError("Mobile demo loaded a fixed-base asset.")
    wheel_ids, _ = loader.find_joints([".*_wheel_joint"])
    steering_ids, _ = loader.find_joints(["articulation_joint"])
    boom_ids, _ = loader.find_joints(["boom_lift_joint"])
    bucket_ids, _ = loader.find_joints(["bucket_tilt_joint"])
    bucket_body_id = loader.find_bodies(["bucket_link"])[0][0]
    position_ids = steering_ids + boom_ids + bucket_ids
    position_targets = loader.data.default_joint_pos.torch[:, position_ids].clone()
    wheel_targets = torch.zeros((1, len(wheel_ids)), device=loader.device)

    camera = None
    encoder = None
    encoded_frames = 0
    if args_cli.output is not None:
        camera = scene["camera"]
        camera.set_world_poses_from_view(
            eyes=torch.tensor([[15.2, -12.8, 8.8]], device=loader.device),
            targets=torch.tensor([[3.2, 0.0, 1.35]], device=loader.device),
        )
        for _ in range(3):
            sim.render()
            scene.update(0.0)
        args_cli.output.parent.mkdir(parents=True, exist_ok=True)
        if args_cli.output.exists():
            args_cli.output.unlink()
        encoder = imageio_ffmpeg.write_frames(
            str(args_cli.output),
            (args_cli.width, args_cli.height),
            fps=args_cli.fps,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            quality=7,
            macro_block_size=1,
            output_params=["-movflags", "+faststart", "-preset", "medium"],
            ffmpeg_log_level="warning",
        )
        encoder.send(None)

    total_steps = round(args_cli.duration / SIM_DT)
    capture_stride = 4
    max_contained_count = 0
    max_lifted_contained_count = 0
    initial_root_x = float(loader.data.root_pos_w.torch[0, 0].item())
    phase_samples: list[dict[str, float | int]] = []
    sample_steps = {
        round(time_s / SIM_DT)
        for time_s in (0.6, 0.9, 2.8, 3.2, 4.4, 5.6, 5.9, 7.4, 8.7, 10.5)
    }

    try:
        with torch.inference_mode():
            for step in range(total_steps):
                time_s = step * SIM_DT
                wheel_velocity, boom_angle, bucket_angle = scripted_targets(time_s)
                wheel_targets.fill_(wheel_velocity)
                position_targets[:, 0] = 0.0
                position_targets[:, 1] = boom_angle
                position_targets[:, 2] = bucket_angle
                loader.set_joint_velocity_target_index(target=wheel_targets, joint_ids=wheel_ids)
                loader.set_joint_position_target_index(target=position_targets, joint_ids=position_ids)

                scene.write_data_to_sim()
                capture = encoder is not None and step % capture_stride == 0
                sim.step(render=capture)
                scene.update(SIM_DT)

                contained, cube_local = containment_state(scene, bucket_body_id)
                cube_z = scene["payload_cubes"].data.body_pos_w.torch[..., 2]
                contained_count = int(contained.sum().item())
                lifted_contained_count = int((contained & (cube_z >= 0.60)).sum().item())
                max_contained_count = max(max_contained_count, contained_count)
                max_lifted_contained_count = max(max_lifted_contained_count, lifted_contained_count)

                if step in sample_steps or step == total_steps - 1:
                    bucket_world = loader.data.body_pos_w.torch[0, bucket_body_id]
                    bucket_quat = loader.data.body_quat_w.torch[0, bucket_body_id]
                    bucket_floor_world = bucket_world + quat_apply(
                        bucket_quat.unsqueeze(0),
                        torch.tensor([[0.75, 0.0, -0.44]], device=loader.device),
                    )[0]
                    bucket_lip_world = bucket_world + quat_apply(
                        bucket_quat.unsqueeze(0),
                        torch.tensor([[1.45, 0.0, -0.30]], device=loader.device),
                    )[0]
                    actual_joints = loader.data.joint_pos.torch[0]
                    candidate_mask = (
                        (cube_local[0, :, 0] >= -0.20)
                        & (cube_local[0, :, 0] <= 2.00)
                        & (torch.abs(cube_local[0, :, 1]) <= 0.95)
                    )
                    candidate_indices = torch.nonzero(candidate_mask, as_tuple=False).flatten()
                    phase_samples.append(
                        {
                            "time_s": round(time_s, 3),
                            "root_x": round(float(loader.data.root_pos_w.torch[0, 0].item()), 4),
                            "wheel_target_rad_s": round(wheel_velocity, 4),
                            "boom_target_rad": round(boom_angle, 4),
                            "bucket_target_rad": round(bucket_angle, 4),
                            "actual_boom_rad": round(float(actual_joints[boom_ids[0]].item()), 4),
                            "actual_bucket_rad": round(float(actual_joints[bucket_ids[0]].item()), 4),
                            "bucket_world": [round(float(value), 4) for value in bucket_world.cpu().tolist()],
                            "bucket_floor_world": [
                                round(float(value), 4) for value in bucket_floor_world.cpu().tolist()
                            ],
                            "bucket_lip_world": [
                                round(float(value), 4) for value in bucket_lip_world.cpu().tolist()
                            ],
                            "cube_bucket_local_bounds": {
                                axis: [
                                    round(float(cube_local[..., index].min().item()), 4),
                                    round(float(cube_local[..., index].max().item()), 4),
                                ]
                                for index, axis in enumerate(("x", "y", "z"))
                            },
                            "contained_count": contained_count,
                            "lifted_contained_count": lifted_contained_count,
                            "candidate_cubes": [
                                {
                                    "index": int(index.item()),
                                    "bucket_local": [
                                        round(float(value), 4)
                                        for value in cube_local[0, index].cpu().tolist()
                                    ],
                                    "world": [
                                        round(float(value), 4)
                                        for value in scene["payload_cubes"]
                                        .data.body_pos_w.torch[0, index]
                                        .cpu()
                                        .tolist()
                                    ],
                                }
                                for index in candidate_indices
                            ],
                        }
                    )

                if encoder is not None:
                    if capture:
                        encoder.send(rgb_frame(camera))
                        encoded_frames += 1
    finally:
        if encoder is not None:
            encoder.close()

    contained, cube_local = containment_state(scene, bucket_body_id)
    cube_positions = scene["payload_cubes"].data.body_pos_w.torch[0]
    final_cube_z = cube_positions[:, 2]
    final_contained = contained[0]
    final_lifted_contained = final_contained & (final_cube_z >= 0.60)
    final_contained_indices = torch.nonzero(final_contained, as_tuple=False).flatten().cpu().tolist()
    final_lifted_indices = torch.nonzero(final_lifted_contained, as_tuple=False).flatten().cpu().tolist()
    final_root_x = float(loader.data.root_pos_w.torch[0, 0].item())
    success = len(final_lifted_indices) >= 1

    report = {
        "schema": "wheel_loader_mobile_scoop_demo_v1",
        "status": "passed" if success else "failed",
        "success": success,
        "headless": bool(args_cli.headless),
        "device": args_cli.device,
        "num_envs": 1,
        "camera_count": 1 if args_cli.output is not None else 0,
        "loader_fixed_base": bool(loader.is_fixed_base),
        "cube_count": PILE_CUBE_COUNT,
        "cube_side_m": PILE_CUBE_SIDE_M,
        "duration_seconds": args_cli.duration,
        "simulation_steps": total_steps,
        "initial_root_x": round(initial_root_x, 5),
        "final_root_x": round(final_root_x, 5),
        "root_x_displacement": round(final_root_x - initial_root_x, 5),
        "max_contained_count": max_contained_count,
        "max_lifted_contained_count": max_lifted_contained_count,
        "final_contained_cube_indices": final_contained_indices,
        "final_lifted_cube_indices": final_lifted_indices,
        "final_cube_positions": [
            [round(float(value), 5) for value in position] for position in cube_positions.cpu().tolist()
        ],
        "final_cube_bucket_local": [
            [round(float(value), 5) for value in position] for position in cube_local[0].cpu().tolist()
        ],
        "phase_samples": phase_samples,
        "video": str(args_cli.output.resolve()) if args_cli.output is not None else None,
        "encoded_frames": encoded_frames,
        "fps": args_cli.fps if args_cli.output is not None else None,
    }
    if args_cli.output is not None:
        report.update(
            {
                "resolution": [args_cli.width, args_cli.height],
                "video_bytes": args_cli.output.stat().st_size,
                "video_sha256": sha256_file(args_cli.output),
            }
        )
    args_cli.report.parent.mkdir(parents=True, exist_ok=True)
    args_cli.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("MOBILE_SCOOP_DEMO " + json.dumps(report, ensure_ascii=False))

    if args_cli.require_success and not success:
        raise RuntimeError("Mobile scoop demo failed to retain and lift at least one cube.")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
