#!/usr/bin/env python3
"""Record one successful V2 expert episode from an external camera."""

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
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--max-steps", type=int, default=300)
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=True)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import imageio_ffmpeg
import numpy as np
import psutil
import torch

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from wheel_loader_task import GRAVITY_FEED_TASK_ID  # noqa: E402
from wheel_loader_task.wheel_loader_gravity_feed_env_cfg import (  # noqa: E402
    WheelLoaderGravityFeedEnvCfg,
)


def camera_config() -> CameraCfg:
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/PresentationCamera",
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
    if args_cli.output.suffix.lower() != ".mp4":
        raise ValueError("--output must use the .mp4 suffix.")
    if (args_cli.width, args_cli.height, args_cli.fps) != (1280, 720, 30):
        raise ValueError("The bounded presentation profile is fixed to 1280x720 at 30 FPS.")
    if not 240 <= args_cli.max_steps <= 300:
        raise ValueError("--max-steps must be between 240 and 300.")

    cfg = WheelLoaderGravityFeedEnvCfg()
    cfg.seed = args_cli.seed
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    cfg.scene.presentation_camera = camera_config()
    env = gym.make(GRAVITY_FEED_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = True
    camera = task.scene["presentation_camera"]
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    started = time.perf_counter()

    observation, _ = env.reset(seed=args_cli.seed)
    if observation["policy"].shape != (1, cfg.state_observation_dim):
        raise RuntimeError("Unexpected V2 state observation during recording.")
    camera.set_world_poses_from_view(
        eyes=torch.tensor([[15.4, -14.4, 9.2]], device=task.device),
        targets=torch.tensor([[5.3, 0.0, 1.15]], device=task.device),
    )
    for _ in range(3):
        task.sim.render()
        task.scene.update(0.0)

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

    encoded_frames = 0
    success = False
    final_metrics: dict[str, torch.Tensor] = {}
    steps = 0
    try:
        with torch.inference_mode():
            for steps in range(1, args_cli.max_steps + 1):
                action = task.state_feedback_expert_action()
                _, _, terminated, truncated, extras = env.step(action)
                frame = rgb_frame(camera)
                if frame.shape != (args_cli.height, args_cli.width, 3):
                    raise RuntimeError(f"Unexpected presentation frame shape: {frame.shape}")
                encoder.send(frame)
                encoded_frames += 1
                peak_rss = max(peak_rss, process.memory_info().rss)
                if bool(terminated[0].item()) or bool(truncated[0].item()):
                    final_metrics = extras.get("task_metrics", {})
                    success = bool(
                        final_metrics.get("success", torch.zeros_like(terminated))[0].item()
                    )
                    break
    finally:
        encoder.close()
        env.close()

    if not success:
        raise RuntimeError("Recorded V2 episode did not reach task success.")
    report = {
        "schema": "wheel_loader_gravity_feed_expert_video_v2",
        "status": "passed",
        "task_id": GRAVITY_FEED_TASK_ID,
        "policy": "state_feedback_expert_gravity_feed_v2",
        "headless": bool(args_cli.headless),
        "device": args_cli.device,
        "num_envs": 1,
        "camera_count": 1,
        "seed": args_cli.seed,
        "success": success,
        "steps": steps,
        "simulated_seconds": round(steps * task.step_dt, 5),
        "encoded_frames": encoded_frames,
        "fps": args_cli.fps,
        "resolution": [args_cli.width, args_cli.height],
        "max_lifted_contained_count": int(
            final_metrics["max_lifted_contained_count"][0].item()
        ),
        "expert_retry_count": int(final_metrics["expert_retry_count"][0].item()),
        "video": str(args_cli.output.resolve()),
        "video_bytes": args_cli.output.stat().st_size,
        "video_sha256": sha256_file(args_cli.output),
        "wall_seconds": round(time.perf_counter() - started, 3),
        "peak_process_rss_gib": round(peak_rss / (1024**3), 3),
    }
    args_cli.report.parent.mkdir(parents=True, exist_ok=True)
    args_cli.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("GRAVITY_FEED_VIDEO_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
