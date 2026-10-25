#!/usr/bin/env python3
"""Validate the V2 RGB contract and preserve one expert success."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--preview-dir", type=Path, required=True)
parser.add_argument("--steps", type=int, default=300)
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


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from wheel_loader_task import GRAVITY_FEED_VISION_TASK_ID  # noqa: E402
from wheel_loader_task.gravity_feed_vision_contract import (  # noqa: E402
    GRAVITY_FEED_CAMERA_HEIGHT,
    GRAVITY_FEED_CAMERA_HZ,
    GRAVITY_FEED_CAMERA_WIDTH,
    build_gravity_feed_camera_contract,
    validate_gravity_feed_camera_contract,
)
from wheel_loader_task.wheel_loader_gravity_feed_vision_env_cfg import (  # noqa: E402
    WheelLoaderGravityFeedVisionEnvCfg,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_rgb(path: Path, rgb: torch.Tensor) -> dict[str, object]:
    image = np.ascontiguousarray(rgb.detach().cpu().numpy())
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="RGB").save(path, format="PNG", optimize=True)
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def check_observation(observation: dict, state_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    policy = observation.get("policy")
    if not isinstance(policy, dict) or set(policy) != {"rgb", "state"}:
        raise RuntimeError(f"Unexpected V2 policy keys: {getattr(policy, 'keys', lambda: [])()}")
    state = policy["state"]
    rgb = policy["rgb"]
    if tuple(state.shape) != (1, state_dim) or state.dtype != torch.float32:
        raise RuntimeError(f"Unexpected V2 state tensor: {state.shape}, {state.dtype}")
    if tuple(rgb.shape) != (1, GRAVITY_FEED_CAMERA_HEIGHT, GRAVITY_FEED_CAMERA_WIDTH, 3):
        raise RuntimeError(f"Unexpected V2 RGB shape: {rgb.shape}")
    if rgb.dtype != torch.uint8 or not torch.isfinite(state).all():
        raise RuntimeError("V2 observation failed dtype or finite-value validation.")
    return state, rgb


def main() -> None:
    if not 180 <= args_cli.steps <= 300:
        raise ValueError("--steps must be between 180 and 300.")
    cfg = WheelLoaderGravityFeedVisionEnvCfg()
    cfg.seed = args_cli.seed
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    contract = build_gravity_feed_camera_contract(
        control_hz=1.0 / (cfg.sim.dt * cfg.decimation)
    )
    contract_sha256 = validate_gravity_feed_camera_contract(contract)

    env = gym.make(GRAVITY_FEED_VISION_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = True
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    started = time.perf_counter()

    first_rgb: torch.Tensor | None = None
    last_rgb: torch.Tensor | None = None
    frame_stds: list[float] = []
    frame_means: list[float] = []
    timestamps: list[float] = []
    repeated_frames = 0
    previous_frame = -1
    success = False
    steps = 0
    final_metrics: dict[str, torch.Tensor] = {}

    try:
        observation, extras = env.reset(seed=args_cli.seed)
        _, rgb = check_observation(observation, cfg.actor_proprio_dim)
        with torch.inference_mode():
            for steps in range(args_cli.steps + 1):
                metadata = extras.get("sensor_metadata", {}).get("policy_camera", {})
                required = {
                    "frame",
                    "timestamp_s",
                    "intrinsic_matrix",
                    "position_w",
                    "quaternion_xyzw_w",
                }
                if set(metadata) != required:
                    raise RuntimeError(f"Unexpected V2 camera metadata: {set(metadata)}")
                frame = int(metadata["frame"][0].item())
                if frame == previous_frame:
                    repeated_frames += 1
                else:
                    sample = rgb[0].float()
                    frame_stds.append(float(sample.std().item()))
                    frame_means.append(float(sample.mean().item()))
                    timestamps.append(float(metadata["timestamp_s"][0].item()))
                    previous_frame = frame
                    if first_rgb is None and frame_stds[-1] >= 8.0:
                        first_rgb = rgb[0].clone()
                last_rgb = rgb[0].clone()
                peak_rss = max(peak_rss, process.memory_info().rss)
                if success or steps == args_cli.steps:
                    break

                action = task.state_feedback_expert_action()
                observation, _, terminated, truncated, extras = env.step(action)
                _, rgb = check_observation(observation, cfg.actor_proprio_dim)
                if bool(terminated[0].item()) or bool(truncated[0].item()):
                    final_metrics = extras.get("task_metrics", {})
                    success = bool(
                        final_metrics.get("success", torch.zeros_like(terminated))[0].item()
                    )
                    if not success:
                        break

        if not success:
            raise RuntimeError("V2 vision task did not preserve the expert success.")
        if first_rgb is None or last_rgb is None:
            raise RuntimeError("V2 camera did not produce valid preview frames.")
        minimum_unique_frames = math.floor(
            steps * GRAVITY_FEED_CAMERA_HZ * task.step_dt * 0.80
        )
        if len(timestamps) < minimum_unique_frames or repeated_frames < steps * 0.25:
            raise RuntimeError("V2 camera timing did not match its 15 Hz hold contract.")
        if max(frame_stds) < 8.0 or not 2.0 < float(np.mean(frame_means)) < 253.0:
            raise RuntimeError("V2 RGB content failed variation or luminance validation.")

        start_path = args_cli.preview_dir / "gravity_feed_policy_start_v2.png"
        loaded_path = args_cli.preview_dir / "gravity_feed_policy_loaded_v2.png"
        previews = {
            "start": save_rgb(start_path, first_rgb),
            "loaded": save_rgb(loaded_path, last_rgb),
        }
        span_s = max(timestamps[-1] - timestamps[0], task.step_dt)
        report = {
            "schema": "wheel_loader_gravity_feed_vision_smoke_v2",
            "status": "passed",
            "task_id": GRAVITY_FEED_VISION_TASK_ID,
            "policy": "state_feedback_expert_gravity_feed_v2",
            "headless": bool(args_cli.headless),
            "cameras_enabled": True,
            "device": args_cli.device,
            "num_envs": 1,
            "camera_count": 1,
            "seed": args_cli.seed,
            "success": success,
            "control_steps": steps,
            "simulated_seconds": round(steps * task.step_dt, 5),
            "diagnostic_state_dim": cfg.state_observation_dim,
            "actor_proprio_dim": cfg.actor_proprio_dim,
            "rgb_shape_nhwc": [GRAVITY_FEED_CAMERA_HEIGHT, GRAVITY_FEED_CAMERA_WIDTH, 3],
            "unique_camera_frames": len(timestamps),
            "repeated_control_observations": repeated_frames,
            "effective_camera_hz": round((len(timestamps) - 1) / span_s, 3),
            "frame_std_min": round(min(frame_stds), 3),
            "frame_std_max": round(max(frame_stds), 3),
            "max_lifted_contained_count": int(
                final_metrics["max_lifted_contained_count"][0].item()
            ),
            "pickup_zone_count": int(final_metrics["pickup_zone_count"][0].item()),
            "feed_zone_count": int(final_metrics["feed_zone_count"][0].item()),
            "camera_contract": contract,
            "camera_contract_sha256": contract_sha256,
            "previews": previews,
            "wall_seconds": round(time.perf_counter() - started, 3),
            "peak_process_rss_gib": round(peak_rss / (1024**3), 3),
        }
        args_cli.report.parent.mkdir(parents=True, exist_ok=True)
        args_cli.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("GRAVITY_FEED_VISION_PASS " + json.dumps(report, ensure_ascii=False))
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
