#!/usr/bin/env python3
"""Render a mobile wheel-loader yard headlessly with one scene camera."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--settle-steps", type=int, default=180)
parser.add_argument(
    "--whole-pile-transfer", action="store_true", help="Preview the small whole-pile transfer yard."
)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=True)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch
from PIL import Image

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import CameraCfg


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from wheel_loader_task.wheel_loader_mobile_scene_cfg import (  # noqa: E402
    MobileCubeScoopSceneCfg,
    PILE_CUBE_COUNT,
    PILE_CUBE_MASS_KG,
    PILE_CUBE_POSITIONS,
    PILE_CUBE_SIDE_M,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def camera_config() -> CameraCfg:
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/SceneCamera",
        update_period=0.0,
        height=args_cli.height,
        width=args_cli.width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=22.0 if args_cli.whole_pile_transfer else 32.0,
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


def main() -> None:
    if args_cli.output.suffix.lower() != ".png":
        raise ValueError("--output must use the .png suffix")
    if not 320 <= args_cli.width <= 1280 or not 240 <= args_cli.height <= 720:
        raise ValueError("Resolution is limited to 320x240 through 1280x720.")
    if not 1 <= args_cli.settle_steps <= 600:
        raise ValueError("--settle-steps must be between 1 and 600.")

    sim_cfg = sim_utils.SimulationCfg(
        dt=1.0 / 120.0,
        render_interval=4,
        device=args_cli.device,
    )
    sim = sim_utils.SimulationContext(sim_cfg)
    scene_type = MobileCubeScoopSceneCfg
    material_positions = PILE_CUBE_POSITIONS
    material_count = PILE_CUBE_COUNT
    material_mass = PILE_CUBE_MASS_KG
    material_side = PILE_CUBE_SIDE_M
    minimum_center_z = 0.18
    eye, target = (14.8, -12.5, 8.6), (2.8, 0.0, 1.25)
    layout = {}
    if args_cli.whole_pile_transfer:
        from wheel_loader_task.granular_multicycle_layout import (
            COMPACT_HOPPER_CENTER_XY,
            FEED_RAMP_PITCH_RAD,
            PARTICLE_MASS_KG,
            PARTICLE_SIDE_M,
            PICKUP_APRON_CENTER,
            PICKUP_APRON_PITCH_RAD,
            PICKUP_APRON_SIZE,
            PICKUP_RECOVERY_FLOOR_CENTER,
            PICKUP_RECOVERY_FLOOR_SIZE,
        )
        from wheel_loader_task.whole_pile_transfer_scene_cfg import (
            PILE_POSITIONS,
            WholePileTransferSceneCfg,
        )

        scene_type = WholePileTransferSceneCfg
        material_positions = PILE_POSITIONS
        material_count = len(PILE_POSITIONS)
        material_mass = PARTICLE_MASS_KG
        material_side = PARTICLE_SIDE_M
        minimum_center_z = 0.09
        eye, target = (12.0, -21.0, 12.5), (4.8, -3.5, 0.50)
        layout = {
            "pickup_apron_center_xy": PICKUP_APRON_CENTER[:2],
            "pickup_apron_size_xy": PICKUP_APRON_SIZE[:2],
            "pickup_apron_pitch_deg": round(math.degrees(PICKUP_APRON_PITCH_RAD), 2),
            "feed_ramp_pitch_deg": round(math.degrees(FEED_RAMP_PITCH_RAD), 2),
            "receiver_center_xy": COMPACT_HOPPER_CENTER_XY,
            "total_payload_kg": material_count * material_mass,
        }

    scene_cfg = scene_type(
        num_envs=1,
        env_spacing=18.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )
    scene_cfg.camera = camera_config()
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    reset_scene(scene)

    loader = scene["loader"]
    if loader.is_fixed_base:
        raise RuntimeError("Mobile scene loaded a fixed-base wheel-loader asset.")
    wheel_ids, _ = loader.find_joints([".*_wheel_joint"])
    wheel_targets = torch.zeros((1, len(wheel_ids)), device=loader.device)
    loader.set_joint_position_target_index(target=loader.data.default_joint_pos.torch.clone())
    loader.set_joint_velocity_target_index(target=wheel_targets, joint_ids=wheel_ids)

    camera = scene["camera"]
    camera.set_world_poses_from_view(
        eyes=torch.tensor([eye], device=loader.device),
        targets=torch.tensor([target], device=loader.device),
    )

    for _ in range(args_cli.settle_steps):
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(sim_cfg.dt)

    for _ in range(6):
        scene.write_data_to_sim()
        sim.step(render=True)
        scene.update(sim_cfg.dt)

    cube_positions = scene["payload_cubes"].data.body_pos_w.torch[0]
    if cube_positions.shape != (material_count, 3):
        raise RuntimeError(f"Unexpected cube position tensor shape: {tuple(cube_positions.shape)}")
    if not torch.isfinite(cube_positions).all():
        raise RuntimeError("Non-finite cube position detected.")
    if float(cube_positions[:, 2].min().item()) < minimum_center_z:
        raise RuntimeError("At least one payload cube fell below the expected ground support height.")
    if args_cli.whole_pile_transfer:
        front_x = PICKUP_RECOVERY_FLOOR_CENTER[0] - PICKUP_RECOVERY_FLOOR_SIZE[0] / 2
        rear_x = PICKUP_APRON_CENTER[0] + PICKUP_APRON_SIZE[0] / 2
        inside_pickup = (
            (cube_positions[:, 0] >= front_x)
            & (cube_positions[:, 0] <= rear_x)
            & (cube_positions[:, 1].abs() <= PICKUP_APRON_SIZE[1] / 2)
        )
        if not inside_pickup.all():
            raise RuntimeError("A settled whole-pile particle is outside the sloped pickup bay.")

    image = rgb_frame(camera)
    if image.shape != (args_cli.height, args_cli.width, 3):
        raise RuntimeError(f"Unexpected RGB image shape: {image.shape}")
    if float(image.std()) < 8.0:
        raise RuntimeError("Rendered image has insufficient visual variation.")

    args_cli.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="RGB").save(args_cli.output, format="PNG", optimize=True)

    settled_bounds = {
        axis: [
            round(float(cube_positions[:, index].min().item()), 4),
            round(float(cube_positions[:, index].max().item()), 4),
        ]
        for index, axis in enumerate(("x", "y", "z"))
    }
    report = {
        "schema": (
            "wheel_loader_whole_pile_scene_preview_v1"
            if args_cli.whole_pile_transfer
            else "wheel_loader_mobile_cube_scene_v1"
        ),
        "status": "passed",
        "headless": bool(args_cli.headless),
        "device": args_cli.device,
        "num_envs": 1,
        "camera_count": 1,
        "loader_fixed_base": bool(loader.is_fixed_base),
        "wheel_joint_count": len(wheel_ids),
        "cube_count": material_count,
        "cube_side_m": material_side,
        "cube_mass_kg": material_mass,
        "initial_cube_positions": [list(position) for position in material_positions],
        "settled_cube_bounds": settled_bounds,
        "settle_steps": args_cli.settle_steps,
        "resolution": [args_cli.width, args_cli.height],
        "mobile_usd_path": str(scene_cfg.loader.spawn.usd_path),
        "image": str(args_cli.output.resolve()),
        "image_bytes": args_cli.output.stat().st_size,
        "image_sha256": sha256_file(args_cli.output),
    }
    if layout:
        report["layout"] = layout
        report["expert_steps"] = 0
    args_cli.report.parent.mkdir(parents=True, exist_ok=True)
    args_cli.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("MOBILE_CUBE_SCENE_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
