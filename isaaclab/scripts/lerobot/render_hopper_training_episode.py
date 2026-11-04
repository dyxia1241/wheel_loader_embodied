#!/usr/bin/env python3
"""Replay one formal training episode and render a report-ready external view."""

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
parser.add_argument("--capture-sample", type=int)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--maximum-total-gpu-mib", type=int, default=18432)
parser.add_argument("--minimum-available-ram-gib", type=float, default=6.0)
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


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from lerobot_bridge import (  # noqa: E402
    apply_hopper_episode_randomization,
    load_hopper_staged_episode,
    sha256_file,
)
from wheel_loader_task import HOPPER_TASK_ID  # noqa: E402
from wheel_loader_task.wheel_loader_hopper_env_cfg import WheelLoaderHopperEnvCfg  # noqa: E402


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
        prim_path="{ENV_REGEX_NS}/TrainingEpisodeCamera",
        update_period=0.0,
        height=args_cli.height,
        width=args_cli.width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=30.0,
            focus_distance=20.0,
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
    if args_cli.output.suffix.lower() != ".png":
        raise ValueError("Training-episode screenshot must use the .png suffix.")
    if (args_cli.width, args_cli.height) != (1280, 720):
        raise ValueError("The report rendering profile is fixed to 1280x720.")
    before = gpu_memory()
    available_ram = psutil.virtual_memory().available / 1024**3
    if before["free_mib"] < 14336:
        raise RuntimeError("Insufficient free GPU memory for bounded episode rendering.")
    if available_ram < 16.0:
        raise RuntimeError("Insufficient available RAM for bounded episode rendering.")

    staging_dir = args_cli.staging_dir.resolve()
    manifest, arrays = load_hopper_staged_episode(staging_dir)
    episode_spec = manifest.get("episode_randomization")
    if not isinstance(episode_spec, dict) or episode_spec.get("split") != "train":
        raise ValueError("Report screenshot must come from a formal training episode.")
    candidates = np.flatnonzero(
        (arrays["expert_phase"] == 11)
        & (arrays["contained_count"] >= 2)
        & (arrays["delivered_count"] == 0)
    )
    if args_cli.capture_sample is None:
        if len(candidates) == 0:
            raise ValueError("Training episode has no loaded dump-phase sample.")
        capture_sample = int(candidates[-1])
    else:
        capture_sample = int(args_cli.capture_sample)
    if capture_sample < 1 or capture_sample >= len(arrays["action"]):
        raise ValueError("Capture sample is outside the training episode.")

    cfg = WheelLoaderHopperEnvCfg()
    apply_hopper_episode_randomization(cfg, episode_spec)
    cfg.seed = int(manifest["seed"])
    cfg.scene.num_envs = 1
    cfg.scene.replicate_physics = False
    cfg.scene.clone_in_fabric = False
    cfg.sim.device = args_cli.device
    cfg.compute_final_obs = True
    cfg.scene.training_episode_camera = camera_config()
    env = gym.make(HOPPER_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = True
    camera = task.scene["training_episode_camera"]
    camera.set_world_poses_from_view(
        eyes=torch.tensor([[18.5, -21.5, 10.5]], device=task.device),
        targets=torch.tensor([[7.3, -9.0, 1.0]], device=task.device),
    )
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    peak_total_gpu_mib = before["used_mib"]
    minimum_available_ram_gib = available_ram
    max_observation_error = 0.0
    completed_steps = 0
    started = time.perf_counter()
    image: np.ndarray | None = None

    try:
        observation, _ = env.reset(seed=int(manifest["seed"]))
        with torch.inference_mode():
            for sample_index in range(capture_sample + 1):
                current = observation["policy"][0].detach().cpu()
                expected = torch.from_numpy(arrays["privileged_state"][sample_index])
                max_observation_error = max(
                    max_observation_error,
                    float(torch.max(torch.abs(current - expected)).item()),
                )
                if sample_index == capture_sample:
                    for _ in range(5):
                        task.sim.render()
                        task.scene.update(0.0)
                    image = rgb_frame(camera)
                    break
                action = torch.from_numpy(arrays["action"][sample_index]).to(
                    task.device
                ).unsqueeze(0)
                for _ in range(int(arrays["action_repeat"][sample_index])):
                    observation, _, terminated, truncated, _ = env.step(action)
                    completed_steps += 1
                    if bool((terminated | truncated)[0].item()):
                        raise RuntimeError("Training replay ended before the capture sample.")
                peak_rss = max(peak_rss, process.memory_info().rss)
                if sample_index % 30 == 0:
                    resources = gpu_memory()
                    ram = psutil.virtual_memory().available / 1024**3
                    peak_total_gpu_mib = max(peak_total_gpu_mib, resources["used_mib"])
                    minimum_available_ram_gib = min(minimum_available_ram_gib, ram)
                    if peak_total_gpu_mib > args_cli.maximum_total_gpu_mib:
                        raise RuntimeError("Episode rendering exceeded the GPU memory gate.")
                    if ram < args_cli.minimum_available_ram_gib:
                        raise RuntimeError("Episode rendering fell below the RAM gate.")
    finally:
        env.close()

    if image is None or image.shape != (args_cli.height, args_cli.width, 3):
        raise RuntimeError("Training-episode render did not produce the expected RGB frame.")
    if float(image.std()) < 8.0:
        raise RuntimeError("Training-episode screenshot has insufficient visual variation.")
    if max_observation_error > 1.0e-3:
        raise RuntimeError(
            f"Training replay drift exceeded tolerance: {max_observation_error:.6g}."
        )

    args_cli.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="RGB").save(
        args_cli.output, format="PNG", optimize=True
    )
    report = {
        "schema": "wheel_loader_hopper_training_episode_render_v1",
        "status": "passed",
        "task_id": HOPPER_TASK_ID,
        "headless": bool(args_cli.headless),
        "device": args_cli.device,
        "episode_index": int(episode_spec["episode_index"]),
        "split": episode_spec["split"],
        "seed": int(episode_spec["seed"]),
        "randomization_sha256": episode_spec["sha256"],
        "randomization_parameters": episode_spec["parameters"],
        "capture_sample": capture_sample,
        "expert_phase": int(arrays["expert_phase"][capture_sample]),
        "contained_count": int(arrays["contained_count"][capture_sample]),
        "delivered_count": int(arrays["delivered_count"][capture_sample]),
        "episode_success": bool(arrays["success"][-1]),
        "episode_final_delivered_count": int(arrays["delivered_count"].max()),
        "replayed_control_steps": completed_steps,
        "max_observation_error": max_observation_error,
        "resolution": [args_cli.width, args_cli.height],
        "image": str(args_cli.output.resolve()),
        "image_bytes": args_cli.output.stat().st_size,
        "image_sha256": sha256_file(args_cli.output),
        "resources": {
            "peak_total_gpu_mib": peak_total_gpu_mib,
            "minimum_available_ram_gib": round(minimum_available_ram_gib, 3),
            "peak_process_rss_gib": round(peak_rss / 1024**3, 3),
        },
        "wall_seconds": round(time.perf_counter() - started, 3),
        "training_started": False,
    }
    write_json(args_cli.report, report)
    print("HOPPER_TRAINING_RENDER_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
