#!/usr/bin/env python3
"""Validate gravity refill mechanics and render the V2 loading bay headlessly."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--settle-steps", type=int, default=420)
parser.add_argument("--refill-steps", type=int, default=360)
parser.add_argument("--remove-count", type=int, default=4)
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

from wheel_loader_task.gravity_feed_layout import (  # noqa: E402
    CHANNEL_ABS_Y_MAX,
    CUBE_COUNT,
    FEED_ZONE_X_RANGE,
    GRAVITY_FEED_CUBE_POSITIONS,
    GRAVITY_FEED_SCHEMA,
    PICKUP_ZONE_X_RANGE,
)
from wheel_loader_task.wheel_loader_gravity_feed_scene_cfg import (  # noqa: E402
    GravityFeedLoadingBaySceneCfg,
)


SIM_DT = 1.0 / 120.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def camera_config() -> CameraCfg:
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/ValidationCamera",
        update_period=0.0,
        height=args_cli.height,
        width=args_cli.width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=28.0,
            focus_distance=14.0,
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
    loader.write_root_velocity_to_sim_index(
        root_velocity=loader.data.default_root_vel.torch.clone()
    )
    loader.write_joint_position_to_sim_index(
        position=loader.data.default_joint_pos.torch.clone()
    )
    loader.write_joint_velocity_to_sim_index(
        velocity=loader.data.default_joint_vel.torch.clone()
    )

    cubes = scene["payload_cubes"]
    cube_poses = cubes.data.default_body_pose.torch.clone()
    cube_poses[..., :3] += scene.env_origins.unsqueeze(1)
    cubes.write_body_pose_to_sim_index(body_poses=cube_poses)
    cubes.write_body_com_velocity_to_sim_index(
        body_velocities=cubes.data.default_body_vel.torch.clone()
    )
    scene.reset()


def step_scene(scene: InteractiveScene, sim: sim_utils.SimulationContext, steps: int) -> None:
    for _ in range(steps):
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(SIM_DT)


def region_masks(positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    in_channel = torch.abs(positions[:, 1]) <= CHANNEL_ABS_Y_MAX
    pickup = (
        in_channel
        & (positions[:, 0] >= PICKUP_ZONE_X_RANGE[0])
        & (positions[:, 0] <= PICKUP_ZONE_X_RANGE[1])
        & (positions[:, 2] <= 0.85)
    )
    feed = (
        in_channel
        & (positions[:, 0] > FEED_ZONE_X_RANGE[0])
        & (positions[:, 0] <= FEED_ZONE_X_RANGE[1] + 0.20)
        & (positions[:, 2] <= 1.45)
    )
    return pickup, feed


def bounds(positions: torch.Tensor) -> dict[str, list[float]]:
    return {
        axis: [
            round(float(positions[:, index].min().item()), 4),
            round(float(positions[:, index].max().item()), 4),
        ]
        for index, axis in enumerate(("x", "y", "z"))
    }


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
    if not 180 <= args_cli.settle_steps <= 720:
        raise ValueError("--settle-steps must be between 180 and 720.")
    if not 180 <= args_cli.refill_steps <= 720:
        raise ValueError("--refill-steps must be between 180 and 720.")
    if not 2 <= args_cli.remove_count <= 6:
        raise ValueError("--remove-count must be between 2 and 6.")

    print("GRAVITY_FEED_STAGE simulation_context", flush=True)
    sim_cfg = sim_utils.SimulationCfg(
        dt=SIM_DT,
        render_interval=4,
        device=args_cli.device,
    )
    sim = sim_utils.SimulationContext(sim_cfg)
    print("GRAVITY_FEED_STAGE scene_config", flush=True)
    scene_cfg = GravityFeedLoadingBaySceneCfg(
        num_envs=1,
        env_spacing=20.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )
    scene_cfg.camera = camera_config()
    print("GRAVITY_FEED_STAGE scene_spawn", flush=True)
    scene = InteractiveScene(scene_cfg)
    print("GRAVITY_FEED_STAGE scene_reset", flush=True)
    sim.reset()
    reset_scene(scene)

    loader = scene["loader"]
    wheel_ids, _ = loader.find_joints([".*_wheel_joint"])
    loader.set_joint_position_target_index(
        target=loader.data.default_joint_pos.torch.clone()
    )
    loader.set_joint_velocity_target_index(
        target=torch.zeros((1, len(wheel_ids)), device=loader.device),
        joint_ids=wheel_ids,
    )

    step_scene(scene, sim, args_cli.settle_steps)
    cubes = scene["payload_cubes"]
    settled_positions = cubes.data.body_pos_w.torch[0].clone()
    if settled_positions.shape != (CUBE_COUNT, 3):
        raise RuntimeError(f"Unexpected cube positions: {tuple(settled_positions.shape)}")
    if not torch.isfinite(settled_positions).all():
        raise RuntimeError("Non-finite cube position after settling.")
    pickup_before, feed_before = region_masks(settled_positions)
    pickup_indices = torch.nonzero(pickup_before, as_tuple=False).flatten()
    print(
        "GRAVITY_FEED_SETTLED "
        + json.dumps(
            {
                "bounds": bounds(settled_positions),
                "pickup_count": int(pickup_before.sum().item()),
                "feed_count": int(feed_before.sum().item()),
                "positions": [
                    [round(float(value), 4) for value in position]
                    for position in settled_positions.detach().cpu().tolist()
                ],
            }
        ),
        flush=True,
    )
    if len(pickup_indices) < args_cli.remove_count:
        raise RuntimeError(
            f"Only {len(pickup_indices)} cubes reached the pickup pocket; "
            f"{args_cli.remove_count} are required for the refill test."
        )

    # Preserve the fully stocked scene for presentation before the refill
    # probe temporarily removes any payloads.
    camera = scene["camera"]
    camera.set_world_poses_from_view(
        eyes=torch.tensor([[15.4, -14.4, 9.2]], device=loader.device),
        targets=torch.tensor([[5.3, 0.0, 1.15]], device=loader.device),
    )
    for _ in range(6):
        scene.write_data_to_sim()
        sim.step(render=True)
        scene.update(SIM_DT)
    image = rgb_frame(camera)
    if image.shape != (args_cli.height, args_cli.width, 3) or float(image.std()) < 8.0:
        raise RuntimeError(f"Invalid rendered image: shape={image.shape}, std={image.std():.3f}")
    args_cli.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="RGB").save(args_cli.output, format="PNG", optimize=True)

    # Emulate a completed scoop by moving the front-most payloads to a parking
    # area.  The loader remains stationary, so every newly occupied pickup
    # slot is caused by the feeder geometry and gravity.
    order = torch.argsort(settled_positions[pickup_indices, 0])
    removed_indices = pickup_indices[order[: args_cli.remove_count]]
    poses = cubes.data.body_pose_w.torch.clone()
    for parking_index, cube_index in enumerate(removed_indices.tolist()):
        poses[0, cube_index, :3] = torch.tensor(
            (4.0, 7.0 + 0.55 * parking_index, 0.30), device=loader.device
        )
        poses[0, cube_index, 3:] = torch.tensor(
            (1.0, 0.0, 0.0, 0.0), device=loader.device
        )
    cubes.write_body_pose_to_sim_index(body_poses=poses)
    cubes.write_body_com_velocity_to_sim_index(
        body_velocities=torch.zeros_like(cubes.data.body_vel_w.torch)
    )

    step_scene(scene, sim, args_cli.refill_steps)
    refilled_positions = cubes.data.body_pos_w.torch[0].clone()
    pickup_after, feed_after = region_masks(refilled_positions)
    removed_mask = torch.zeros(CUBE_COUNT, dtype=torch.bool, device=loader.device)
    removed_mask[removed_indices] = True
    newly_entered = pickup_after & (~pickup_before) & (~removed_mask)
    remaining_mask = ~removed_mask
    median_x_shift = torch.median(
        settled_positions[remaining_mask, 0] - refilled_positions[remaining_mask, 0]
    )

    replacement_count = int(newly_entered.sum().item())
    pickup_after_count = int((pickup_after & remaining_mask).sum().item())
    if replacement_count < 2 or pickup_after_count < 2:
        raise RuntimeError(
            "Gravity refill gate failed: "
            f"replacement_count={replacement_count}, pickup_after={pickup_after_count}."
        )
    if float(median_x_shift.item()) < 0.08:
        raise RuntimeError(
            f"Median remaining-payload advance was only {float(median_x_shift.item()):.3f} m."
        )
    if float(refilled_positions[remaining_mask, 2].min().item()) < 0.15:
        raise RuntimeError("A remaining payload fell below the supported work surface.")
    if float(torch.abs(refilled_positions[remaining_mask, 1]).max().item()) > 1.55:
        raise RuntimeError("A remaining payload escaped through a feeder side wall.")

    report = {
        "schema": "wheel_loader_gravity_feed_scene_validation_v2",
        "layout_schema": GRAVITY_FEED_SCHEMA,
        "status": "passed",
        "headless": bool(args_cli.headless),
        "device": args_cli.device,
        "num_envs": 1,
        "camera_count": 1,
        "cube_count": CUBE_COUNT,
        "initial_cube_positions": [list(position) for position in GRAVITY_FEED_CUBE_POSITIONS],
        "settle_steps": args_cli.settle_steps,
        "refill_steps": args_cli.refill_steps,
        "settled_bounds": bounds(settled_positions),
        "refilled_bounds": bounds(refilled_positions[remaining_mask]),
        "pickup_count_before": int(pickup_before.sum().item()),
        "feed_count_before": int(feed_before.sum().item()),
        "removed_cube_indices": removed_indices.detach().cpu().tolist(),
        "replacement_count": replacement_count,
        "replacement_cube_indices": torch.nonzero(
            newly_entered, as_tuple=False
        ).flatten().detach().cpu().tolist(),
        "pickup_count_after_excluding_removed": pickup_after_count,
        "feed_count_after_excluding_removed": int((feed_after & remaining_mask).sum().item()),
        "median_remaining_advance_m": round(float(median_x_shift.item()), 5),
        "resolution": [args_cli.width, args_cli.height],
        "image": str(args_cli.output.resolve()),
        "image_bytes": args_cli.output.stat().st_size,
        "image_sha256": sha256_file(args_cli.output),
    }
    args_cli.report.parent.mkdir(parents=True, exist_ok=True)
    args_cli.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("GRAVITY_FEED_SCENE_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
