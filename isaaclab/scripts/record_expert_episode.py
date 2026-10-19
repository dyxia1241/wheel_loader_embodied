#!/usr/bin/env python3
"""Record one successful scripted-expert episode as a headless MP4."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seed", type=int, default=4200)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--start-hold-frames", type=int, default=12)
parser.add_argument("--end-hold-frames", type=int, default=18)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--replace", action="store_true")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=True)
args_cli = parser.parse_args()

if args_cli.output.suffix.lower() != ".mp4":
    parser.error("--output must use the .mp4 suffix")
if args_cli.output.exists() and not args_cli.replace:
    parser.error("--output already exists; pass --replace to overwrite this exact video")

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import imageio_ffmpeg
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from wheel_loader_task import TASK_ID, WheelLoaderScoopEnvCfg  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def camera_config() -> CameraCfg:
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/ExpertVideoCamera",
        update_period=0.0,
        height=args_cli.height,
        width=args_cli.width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=30.0,
            focus_distance=12.0,
            horizontal_aperture=20.955,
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


def main() -> None:
    if args_cli.seed < 0:
        raise ValueError("--seed must be non-negative.")
    if not 320 <= args_cli.width <= 1280 or not 240 <= args_cli.height <= 720:
        raise ValueError("Video resolution is limited to 320x240 through 1280x720.")
    if args_cli.width % 2 or args_cli.height % 2:
        raise ValueError("MP4 width and height must be even.")
    if not 1 <= args_cli.fps <= 30:
        raise ValueError("--fps must be between 1 and 30.")
    if not 0 <= args_cli.start_hold_frames <= 60 or not 0 <= args_cli.end_hold_frames <= 60:
        raise ValueError("Video hold frames must be between 0 and 60.")

    cfg = WheelLoaderScoopEnvCfg()
    cfg.scene.num_envs = 1
    cfg.scene.camera = camera_config()
    cfg.sim.device = args_cli.device
    env = gym.make(TASK_ID, cfg=cfg)
    task = env.unwrapped
    observations, _ = env.reset(seed=args_cli.seed)
    del observations
    camera = task.scene["camera"]
    camera.set_world_poses_from_view(
        eyes=torch.tensor([[14.0, -9.0, 8.0]], device=task.device),
        targets=torch.tensor([[2.6, 0.0, 1.45]], device=task.device),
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
    completed_steps = 0
    last_frame = rgb_frame(camera)
    try:
        for _ in range(args_cli.start_hold_frames):
            encoder.send(last_frame)
            encoded_frames += 1

        with torch.inference_mode():
            for step in range(task.max_episode_length):
                action = task.scripted_expert_action()
                _, _, terminated, truncated, extras = env.step(action)
                last_frame = rgb_frame(camera)
                encoder.send(last_frame)
                encoded_frames += 1
                if bool((terminated | truncated)[0].item()):
                    success = bool(extras["task_metrics"]["success"][0].item())
                    completed_steps = step + 1
                    break

        if not success:
            raise RuntimeError(
                f"Scripted expert did not succeed within {task.max_episode_length} steps."
            )
        for _ in range(args_cli.end_hold_frames):
            encoder.send(last_frame)
            encoded_frames += 1
    finally:
        encoder.close()
        env.close()

    report = {
        "schema": "wheel_loader_expert_video_v1",
        "status": "passed",
        "task_id": TASK_ID,
        "seed": args_cli.seed,
        "success": success,
        "simulation_steps": completed_steps,
        "encoded_frames": encoded_frames,
        "fps": args_cli.fps,
        "duration_seconds": encoded_frames / args_cli.fps,
        "resolution": [args_cli.width, args_cli.height],
        "headless": bool(args_cli.headless),
        "num_envs": 1,
        "camera_count": 1,
        "video": str(args_cli.output.resolve()),
        "video_bytes": args_cli.output.stat().st_size,
        "video_sha256": sha256_file(args_cli.output),
        "encoder": str(imageio_ffmpeg.get_ffmpeg_exe()),
    }
    args_cli.report.parent.mkdir(parents=True, exist_ok=True)
    args_cli.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("EXPERT_VIDEO_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
