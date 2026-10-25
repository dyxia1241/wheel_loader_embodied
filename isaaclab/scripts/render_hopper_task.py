#!/usr/bin/env python3
"""Render the completed V4 fixed-hopper task from one external camera."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--max-steps", type=int, default=1200)
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=True)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import psutil
import torch
from PIL import Image

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from wheel_loader_task import HOPPER_TASK_ID  # noqa: E402
from wheel_loader_task.wheel_loader_hopper_env_cfg import (  # noqa: E402
    WheelLoaderHopperEnvCfg,
)


def camera_config() -> CameraCfg:
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/HopperPresentationCamera",
        update_period=0.0,
        height=args_cli.height,
        width=args_cli.width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=27.0,
            focus_distance=24.0,
            horizontal_aperture=22.5,
            clipping_range=(0.1, 1000.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            convention="world",
        ),
    )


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


def main() -> None:
    if args_cli.output.suffix.lower() != ".png":
        raise ValueError("--output must use the .png suffix.")
    if (args_cli.width, args_cli.height) != (1280, 720):
        raise ValueError("The bounded presentation profile is fixed to 1280x720.")
    if not 1000 <= args_cli.max_steps <= 1200:
        raise ValueError("--max-steps must be between 1000 and 1200.")

    cfg = WheelLoaderHopperEnvCfg()
    presentation_hold_s = cfg.delivery_hold_s
    # Keep the successful physical state alive for the presentation camera.
    # The normal task auto-resets immediately after its success termination.
    cfg.delivery_hold_s = 1000.0
    cfg.seed = args_cli.seed
    cfg.scene.num_envs = 1
    # The one-camera presentation run keeps USD transforms authoritative.
    # This avoids stale dynamic geometry in RTX on the current Fabric backend.
    cfg.scene.replicate_physics = False
    cfg.scene.clone_in_fabric = False
    cfg.sim.device = args_cli.device
    cfg.scene.presentation_camera = camera_config()
    env = gym.make(HOPPER_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = True
    camera = task.scene["presentation_camera"]
    camera.set_world_poses_from_view(
        eyes=torch.tensor([[18.0, -22.0, 24.0]], device=task.device),
        targets=torch.tensor([[6.5, -6.5, 0.5]], device=task.device),
    )
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    started = time.perf_counter()

    observation, _ = env.reset(seed=args_cli.seed)
    if observation["policy"].shape != (1, cfg.state_observation_dim):
        raise RuntimeError("Unexpected V4 state observation during rendering.")
    for _ in range(4):
        task.sim.render()
        task.scene.update(0.0)

    best_frame: np.ndarray | None = None
    success = False
    steps = 0
    delivered_count = 0
    minimum_clearance = 0.0
    delivery_hold_count = 0
    delivery_hold_steps_required = max(
        1, round(presentation_hold_s / task.step_dt)
    )
    try:
        with torch.inference_mode():
            for steps in range(1, args_cli.max_steps + 1):
                action = task.state_feedback_expert_action()
                _, _, terminated, truncated, extras = env.step(action)
                metrics = extras.get("task_metrics", {})
                current_delivered = int(
                    metrics.get("delivered_count", torch.zeros_like(terminated))[0].item()
                )
                if current_delivered >= cfg.minimum_delivered_cubes:
                    delivery_hold_count += 1
                else:
                    delivery_hold_count = 0
                if current_delivered >= cfg.minimum_delivered_cubes:
                    # Force the presentation sensor to consume the latest
                    # Fabric transforms before copying the successful frame.
                    task.sim.render()
                    task.scene.update(0.0)
                    candidate = rgb_frame(camera)
                    if candidate.shape != (args_cli.height, args_cli.width, 3):
                        raise RuntimeError(
                            f"Unexpected presentation frame shape: {candidate.shape}"
                        )
                    best_frame = candidate
                peak_rss = max(peak_rss, process.memory_info().rss)
                if delivery_hold_count >= delivery_hold_steps_required:
                    success = True
                    delivered_count = current_delivered
                    minimum_clearance = float(
                        metrics.get(
                            "minimum_hopper_clearance", torch.zeros_like(terminated)
                        )[0].item()
                    )
                    break
                if bool(terminated[0].item()) or bool(truncated[0].item()):
                    delivered_count = current_delivered
                    minimum_clearance = float(
                        metrics.get(
                            "minimum_hopper_clearance", torch.zeros_like(terminated)
                        )[0].item()
                    )
                    break
    finally:
        env.close()

    if not success or best_frame is None:
        raise RuntimeError("V4 rendering did not capture a successful hopper delivery.")
    if float(best_frame.std()) < 8.0:
        raise RuntimeError(f"Rendered image is nearly uniform: std={best_frame.std():.3f}")

    args_cli.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(best_frame, mode="RGB").save(
        args_cli.output, format="PNG", optimize=True
    )
    report = {
        "schema": "wheel_loader_fixed_hopper_render_v4",
        "status": "passed",
        "task_id": HOPPER_TASK_ID,
        "headless": bool(args_cli.headless),
        "device": args_cli.device,
        "num_envs": 1,
        "camera_count": 1,
        "seed": args_cli.seed,
        "success": success,
        "success_termination_suppressed_for_capture": True,
        "steps": steps,
        "simulated_seconds": round(steps * task.step_dt, 5),
        "delivered_count": delivered_count,
        "minimum_hopper_clearance_m": round(minimum_clearance, 5),
        "resolution": [args_cli.width, args_cli.height],
        "image": str(args_cli.output.resolve()),
        "image_bytes": args_cli.output.stat().st_size,
        "image_sha256": sha256_file(args_cli.output),
        "wall_seconds": round(time.perf_counter() - started, 3),
        "peak_process_rss_gib": round(peak_rss / (1024**3), 3),
    }
    args_cli.report.parent.mkdir(parents=True, exist_ok=True)
    args_cli.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("HOPPER_RENDER_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
