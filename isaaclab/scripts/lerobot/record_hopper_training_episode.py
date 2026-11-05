#!/usr/bin/env python3
"""Replay one successful formal hopper episode into a presentation MP4."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--staging-dir", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--maximum-total-gpu-mib", type=int, default=18432)
parser.add_argument("--minimum-available-ram-gib", type=float, default=6.0)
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


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from lerobot_bridge import (  # noqa: E402
    apply_hopper_episode_randomization,
    load_hopper_staged_episode,
    sha256_file,
)
from wheel_loader_task import HOPPER_TASK_ID  # noqa: E402
from wheel_loader_task.wheel_loader_hopper_env_cfg import (  # noqa: E402
    WheelLoaderHopperEnvCfg,
)


def gpu_memory() -> dict[str, int]:
    output = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
            "-i",
            "0",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    total, used, free = (int(value.strip()) for value in output.split(","))
    return {"total_mib": total, "used_mib": used, "free_mib": free}


def camera_config() -> CameraCfg:
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/TrainingEpisodeVideoCamera",
        update_period=0.0,
        height=args_cli.height,
        width=args_cli.width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=26.0,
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


def rgb_frame(camera: Any) -> np.ndarray:
    output = camera.data.output["rgb"]
    tensor = output.torch if hasattr(output, "torch") else output
    rgb = tensor[0, ..., :3].detach().cpu().numpy()
    if rgb.dtype != np.uint8:
        if float(np.nanmax(rgb)) <= 1.0:
            rgb = rgb * 255.0
        rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(rgb)


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    if args_cli.output.suffix.lower() != ".mp4":
        raise ValueError("Presentation video must use the .mp4 suffix.")
    if (args_cli.width, args_cli.height, args_cli.fps) != (1280, 720, 30):
        raise ValueError("Presentation video is fixed to 1280x720 at 30 FPS.")
    if args_cli.output.exists():
        raise FileExistsError(f"Refusing to replace existing video: {args_cli.output}")

    before = gpu_memory()
    available_ram = psutil.virtual_memory().available / 1024**3
    if before["free_mib"] < 14336:
        raise RuntimeError("Insufficient free GPU memory for bounded episode recording.")
    if available_ram < 16.0:
        raise RuntimeError("Insufficient available RAM for bounded episode recording.")

    staging_dir = args_cli.staging_dir.resolve()
    manifest, arrays = load_hopper_staged_episode(staging_dir)
    episode_spec = manifest.get("episode_randomization")
    if not isinstance(episode_spec, dict) or episode_spec.get("split") != "train":
        raise ValueError("Presentation recording requires a formal training episode.")
    if not bool(arrays["success"][-1]) or int(arrays["delivered_count"][-1]) < 2:
        raise ValueError("Presentation recording requires a successful expert episode.")

    cfg = WheelLoaderHopperEnvCfg()
    apply_hopper_episode_randomization(cfg, episode_spec)
    # Preserve the successful physical state for the final presentation frame.
    # The normal environment auto-resets as soon as its delivery hold is met.
    cfg.delivery_hold_s = 1000.0
    cfg.seed = int(manifest["seed"])
    cfg.scene.num_envs = 1
    cfg.scene.replicate_physics = False
    cfg.scene.clone_in_fabric = False
    cfg.sim.device = args_cli.device
    cfg.compute_final_obs = True
    cfg.scene.training_episode_video_camera = camera_config()
    env = gym.make(HOPPER_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = True
    camera = task.scene["training_episode_video_camera"]
    camera.set_world_poses_from_view(
        eyes=torch.tensor([[18.0, -22.0, 17.0]], device=task.device),
        targets=torch.tensor([[6.0, -6.0, 0.7]], device=task.device),
    )

    process = psutil.Process()
    peak_rss = process.memory_info().rss
    peak_total_gpu_mib = before["used_mib"]
    minimum_available_ram_gib = available_ram
    max_observation_error = 0.0
    completed_steps = 0
    encoded_frames = 0
    final_metrics: dict[str, torch.Tensor] = {}
    started = time.perf_counter()

    observation, _ = env.reset(seed=int(manifest["seed"]))
    for _ in range(5):
        task.sim.render()
        task.scene.update(0.0)

    args_cli.output.parent.mkdir(parents=True, exist_ok=True)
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

    final_frame: np.ndarray | None = None
    try:
        with torch.inference_mode():
            for sample_index in range(int(manifest["samples"])):
                current = observation["policy"][0].detach().cpu()
                expected = torch.from_numpy(arrays["privileged_state"][sample_index])
                max_observation_error = max(
                    max_observation_error,
                    float(torch.max(torch.abs(current - expected)).item()),
                )
                action = torch.from_numpy(arrays["action"][sample_index]).to(
                    task.device
                ).unsqueeze(0)
                for _ in range(int(arrays["action_repeat"][sample_index])):
                    observation, _, terminated, truncated, extras = env.step(action)
                    completed_steps += 1
                    frame = rgb_frame(camera)
                    if frame.shape != (args_cli.height, args_cli.width, 3):
                        raise RuntimeError(
                            f"Unexpected presentation frame shape: {frame.shape}"
                        )
                    encoder.send(frame)
                    encoded_frames += 1
                    final_frame = frame
                    final_metrics = extras.get("task_metrics", final_metrics)
                    if bool((terminated | truncated)[0].item()):
                        raise RuntimeError(
                            "Expert replay terminated before the staged success state."
                        )
                peak_rss = max(peak_rss, process.memory_info().rss)
                if sample_index % 30 == 0:
                    resources = gpu_memory()
                    ram = psutil.virtual_memory().available / 1024**3
                    peak_total_gpu_mib = max(
                        peak_total_gpu_mib, resources["used_mib"]
                    )
                    minimum_available_ram_gib = min(minimum_available_ram_gib, ram)
                    if peak_total_gpu_mib > args_cli.maximum_total_gpu_mib:
                        raise RuntimeError("Episode recording exceeded the GPU memory gate.")
                    if ram < args_cli.minimum_available_ram_gib:
                        raise RuntimeError("Episode recording fell below the RAM gate.")
            if final_frame is None:
                raise RuntimeError("Expert replay produced no presentation frames.")
            for _ in range(args_cli.fps):
                encoder.send(final_frame)
                encoded_frames += 1
    finally:
        encoder.close()
        env.close()

    delivered_count = int(final_metrics["delivered_count"][0].item())
    safety_violation = bool(final_metrics["hopper_safety_violation"][0].item())
    if delivered_count < int(cfg.minimum_delivered_cubes) or safety_violation:
        raise RuntimeError("Replayed expert episode did not reach task success.")
    if completed_steps != int(manifest["control_steps"]):
        raise RuntimeError("Recorded control-step count differs from staging.")
    if max_observation_error > 1.0e-3:
        raise RuntimeError(
            f"Training replay drift exceeded tolerance: {max_observation_error:.6g}."
        )

    report = {
        "schema": "wheel_loader_hopper_expert_video_v1",
        "status": "passed",
        "task_id": HOPPER_TASK_ID,
        "policy": "replayed_formal_state_feedback_expert",
        "headless": bool(args_cli.headless),
        "device": args_cli.device,
        "episode_index": int(episode_spec["episode_index"]),
        "split": episode_spec["split"],
        "seed": int(episode_spec["seed"]),
        "success": True,
        "control_steps": completed_steps,
        "simulated_seconds": round(completed_steps * task.step_dt, 6),
        "encoded_frames": encoded_frames,
        "fps": args_cli.fps,
        "duration_seconds": round(encoded_frames / args_cli.fps, 6),
        "resolution": [args_cli.width, args_cli.height],
        "delivered_count": delivered_count,
        "max_contained_count": int(final_metrics["max_contained_count"][0].item()),
        "minimum_hopper_clearance_m": round(
            float(final_metrics["minimum_hopper_clearance"][0].item()), 6
        ),
        "max_observation_error": max_observation_error,
        "video": str(args_cli.output.resolve()),
        "video_bytes": args_cli.output.stat().st_size,
        "video_sha256": sha256_file(args_cli.output),
        "resources": {
            "peak_total_gpu_mib": peak_total_gpu_mib,
            "minimum_available_ram_gib": round(minimum_available_ram_gib, 3),
            "peak_process_rss_gib": round(peak_rss / 1024**3, 3),
        },
        "wall_seconds": round(time.perf_counter() - started, 3),
        "training_started": False,
    }
    write_json(args_cli.report, report)
    print("HOPPER_EXPERT_VIDEO_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
