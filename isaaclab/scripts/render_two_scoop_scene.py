#!/usr/bin/env python3
"""Render clean preview frames of the V6 side-cheeked two-scoop quarry scene."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path(__file__).resolve().parents[2] / "docs" / "pics",
)
parser.add_argument("--settle-steps", type=int, default=25)
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=True)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch
from PIL import Image

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from wheel_loader_task import TWO_SCOOP_TRANSFER_TASK_ID  # noqa: E402
from wheel_loader_task.two_scoop_transfer_env_cfg import (  # noqa: E402
    TwoScoopTransferEnvCfg,
)


def _camera_cfg() -> CameraCfg:
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/PreviewCamera",
        update_period=0.0,
        height=720,
        width=1280,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=28.0,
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


def _rgb_frame(camera) -> np.ndarray:
    output = camera.data.output["rgb"]
    tensor = output.torch if hasattr(output, "torch") else output
    rgb = tensor[0, ..., :3].detach().cpu().numpy()
    if rgb.dtype != np.uint8:
        if float(np.nanmax(rgb)) <= 1.0:
            rgb = rgb * 255.0
        rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(rgb)


def main() -> None:
    cfg = TwoScoopTransferEnvCfg()
    cfg.seed = args.seed
    cfg.scene.num_envs = 1
    cfg.scene.replicate_physics = False
    cfg.scene.clone_in_fabric = False
    cfg.sim.device = args.device
    cfg.sim.render_interval = 100000
    cfg.scene.preview_camera = _camera_cfg()

    env = gym.make(TWO_SCOOP_TRANSFER_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = True
    camera = task.scene["preview_camera"]
    env.reset(seed=args.seed)

    # Settle initial pile gently with loader parked cleanly in front of the bunker.
    idle_action = torch.tensor([[0.0, 0.10, 0.72, 0.0]], device=task.device)
    with torch.inference_mode():
        for _ in range(args.settle_steps):
            env.step(idle_action)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        views = {
            "two_scoop_v6_quarry_overview.png": (
                (17.5, -15.5, 11.8),
                (3.8, -2.2, 0.75),
            ),
            "two_scoop_v6_loader_closeup.png": (
                (8.6, -7.2, 3.3),
                (0.7, 0.0, 1.35),
            ),
            "two_scoop_v6_chute_closeup.png": (
                (2.2, -5.4, 3.6),
                (8.3, 0.0, 0.75),
            ),
        }
        for filename, (eye, target) in views.items():
            camera.set_world_poses_from_view(
                eyes=torch.tensor([eye], device=task.device),
                targets=torch.tensor([target], device=task.device),
            )
            for _ in range(6):
                task.sim.render()
                task.scene.update(0.0)
            frame = _rgb_frame(camera)
            out_path = args.output_dir / filename
            Image.fromarray(frame, mode="RGB").save(out_path, format="PNG", optimize=True)
            print(f"Saved {out_path} ({frame.shape}, std={frame.std():.1f})")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
