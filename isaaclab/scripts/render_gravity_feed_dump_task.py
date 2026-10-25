#!/usr/bin/env python3
"""Render the completed V3 scoop-and-unload task from one external camera."""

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
parser.add_argument("--max-steps", type=int, default=900)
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

from wheel_loader_task import GRAVITY_FEED_DUMP_TASK_ID  # noqa: E402
from wheel_loader_task.wheel_loader_gravity_feed_dump_env_cfg import (  # noqa: E402
    WheelLoaderGravityFeedDumpEnvCfg,
)


def camera_config() -> CameraCfg:
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/DumpPresentationCamera",
        update_period=0.0,
        height=args_cli.height,
        width=args_cli.width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=28.0,
            focus_distance=18.0,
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
    if not 600 <= args_cli.max_steps <= 900:
        raise ValueError("--max-steps must be between 600 and 900.")

    cfg = WheelLoaderGravityFeedDumpEnvCfg()
    cfg.seed = args_cli.seed
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    cfg.scene.presentation_camera = camera_config()
    env = gym.make(GRAVITY_FEED_DUMP_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = True
    camera = task.scene["presentation_camera"]
    camera.set_world_poses_from_view(
        eyes=torch.tensor([[14.5, -18.0, 10.5]], device=task.device),
        targets=torch.tensor([[3.2, 0.0, 1.1]], device=task.device),
    )
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    started = time.perf_counter()

    observation, _ = env.reset(seed=args_cli.seed)
    if observation["policy"].shape != (1, cfg.state_observation_dim):
        raise RuntimeError("Unexpected V3 state observation during rendering.")
    for _ in range(4):
        task.sim.render()
        task.scene.update(0.0)

    best_frame: np.ndarray | None = None
    success = False
    steps = 0
    delivered_count = 0
    spill_count = 0
    try:
        with torch.inference_mode():
            for steps in range(1, args_cli.max_steps + 1):
                action = task.state_feedback_expert_action()
                _, _, terminated, truncated, extras = env.step(action)
                metrics = extras.get("task_metrics", {})
                current_delivered = int(
                    metrics.get("delivered_count", torch.zeros_like(terminated))[0].item()
                )
                if current_delivered >= cfg.minimum_delivered_cubes and not bool(
                    terminated[0].item()
                ):
                    candidate = rgb_frame(camera)
                    if candidate.shape != (args_cli.height, args_cli.width, 3):
                        raise RuntimeError(
                            f"Unexpected presentation frame shape: {candidate.shape}"
                        )
                    best_frame = candidate
                peak_rss = max(peak_rss, process.memory_info().rss)
                if bool(terminated[0].item()) or bool(truncated[0].item()):
                    success = bool(
                        metrics.get("success", torch.zeros_like(terminated))[0].item()
                    )
                    delivered_count = current_delivered
                    spill_count = int(
                        metrics.get("spill_count", torch.zeros_like(terminated))[0].item()
                    )
                    break
    finally:
        env.close()

    if not success or best_frame is None:
        raise RuntimeError("V3 rendering did not capture a successful delivered state.")
    if float(best_frame.std()) < 8.0:
        raise RuntimeError(f"Rendered image is nearly uniform: std={best_frame.std():.3f}")

    args_cli.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(best_frame, mode="RGB").save(
        args_cli.output, format="PNG", optimize=True
    )
    report = {
        "schema": "wheel_loader_gravity_feed_dump_render_v3",
        "status": "passed",
        "task_id": GRAVITY_FEED_DUMP_TASK_ID,
        "headless": bool(args_cli.headless),
        "device": args_cli.device,
        "num_envs": 1,
        "camera_count": 1,
        "seed": args_cli.seed,
        "success": success,
        "steps": steps,
        "simulated_seconds": round(steps * task.step_dt, 5),
        "delivered_count": delivered_count,
        "spill_count": spill_count,
        "resolution": [args_cli.width, args_cli.height],
        "image": str(args_cli.output.resolve()),
        "image_bytes": args_cli.output.stat().st_size,
        "image_sha256": sha256_file(args_cli.output),
        "wall_seconds": round(time.perf_counter() - started, 3),
        "peak_process_rss_gib": round(peak_rss / (1024**3), 3),
    }
    args_cli.report.parent.mkdir(parents=True, exist_ok=True)
    args_cli.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("GRAVITY_FEED_DUMP_RENDER_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
