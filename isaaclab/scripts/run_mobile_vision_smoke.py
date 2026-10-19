#!/usr/bin/env python3
"""Run a bounded headless smoke of the mobile task's policy camera."""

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
requested_headless = bool(args_cli.headless)
requested_enable_cameras = bool(args_cli.enable_cameras)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import psutil
import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from wheel_loader_task import MOBILE_VISION_TASK_ID  # noqa: E402
from wheel_loader_task.vision_contract import (  # noqa: E402
    POLICY_CAMERA_HEIGHT,
    POLICY_CAMERA_HZ,
    POLICY_CAMERA_WIDTH,
    build_policy_camera_contract,
    validate_policy_camera_contract,
)
from wheel_loader_task.wheel_loader_mobile_scoop_vision_env_cfg import (  # noqa: E402
    WheelLoaderMobileScoopVisionEnvCfg,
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
        policy_keys = policy.keys() if isinstance(policy, dict) else policy
        raise RuntimeError(f"Unexpected policy observation keys: {policy_keys}")
    state = policy["state"]
    rgb = policy["rgb"]
    if tuple(state.shape) != (1, state_dim) or state.dtype != torch.float32:
        raise RuntimeError(
            f"Unexpected state observation: shape={tuple(state.shape)} dtype={state.dtype}"
        )
    if tuple(rgb.shape) != (1, POLICY_CAMERA_HEIGHT, POLICY_CAMERA_WIDTH, 3):
        raise RuntimeError(f"Unexpected RGB observation shape: {tuple(rgb.shape)}")
    if rgb.dtype != torch.uint8:
        raise RuntimeError(f"Unexpected RGB observation dtype: {rgb.dtype}")
    if not torch.isfinite(state).all():
        raise RuntimeError("Non-finite state observation detected.")
    return state, rgb


def main() -> None:
    if not 60 <= args_cli.steps <= 300:
        raise ValueError("--steps must be between 60 and 300.")

    cfg = WheelLoaderMobileScoopVisionEnvCfg()
    cfg.seed = args_cli.seed
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    contract = build_policy_camera_contract(control_hz=1.0 / (cfg.sim.dt * cfg.decimation))
    contract_sha256 = validate_policy_camera_contract(contract)

    env = gym.make(MOBILE_VISION_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = True
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    started = time.perf_counter()

    first_rgb: torch.Tensor | None = None
    last_rgb: torch.Tensor | None = None
    camera_timestamps: list[float] = []
    frame_stds: list[float] = []
    frame_means: list[float] = []
    repeated_control_observations = 0
    last_signature: tuple[int, int] | None = None
    episode_index = 0
    successes = 0
    terminations = 0
    truncations = 0
    final_metadata: dict[str, torch.Tensor] = {}

    try:
        observation, extras = env.reset(seed=args_cli.seed)
        _, rgb = check_observation(observation, cfg.state_observation_dim)

        with torch.inference_mode():
            for step in range(args_cli.steps + 1):
                metadata = extras.get("sensor_metadata", {}).get("policy_camera", {})
                required_metadata = {
                    "frame",
                    "timestamp_s",
                    "intrinsic_matrix",
                    "position_w",
                    "quaternion_xyzw_w",
                }
                if set(metadata) != required_metadata:
                    raise RuntimeError(f"Unexpected camera metadata keys: {set(metadata)}")
                final_metadata = metadata
                frame = int(metadata["frame"][0].item())
                timestamp_s = float(metadata["timestamp_s"][0].item())
                signature = (episode_index, frame)
                if signature == last_signature:
                    repeated_control_observations += 1
                else:
                    sample = rgb[0].to(dtype=torch.float32)
                    frame_std = float(sample.std().item())
                    frame_mean = float(sample.mean().item())
                    frame_stds.append(frame_std)
                    frame_means.append(frame_mean)
                    camera_timestamps.append(timestamp_s)
                    if first_rgb is None and frame_std >= 8.0:
                        first_rgb = rgb[0].clone()
                    last_signature = signature

                last_rgb = rgb[0].clone()
                peak_rss = max(peak_rss, process.memory_info().rss)
                if step == args_cli.steps:
                    break

                action = task.state_feedback_expert_action()
                observation, _, terminated, truncated, extras = env.step(action)
                _, rgb = check_observation(observation, cfg.state_observation_dim)
                if bool(terminated[0].item()) or bool(truncated[0].item()):
                    terminations += int(bool(terminated[0].item()))
                    truncations += int(bool(truncated[0].item()))
                    metrics = extras.get("task_metrics", {})
                    if bool(metrics.get("success", torch.zeros_like(terminated))[0].item()):
                        successes += 1
                    episode_index += 1

        if first_rgb is None or last_rgb is None:
            raise RuntimeError("No visually valid RGB frame was produced.")
        minimum_camera_frames = math.floor(
            args_cli.steps * POLICY_CAMERA_HZ * task.step_dt * 0.80
        )
        if len(camera_timestamps) < minimum_camera_frames:
            raise RuntimeError("Camera produced too few unique frames for its 15 Hz contract.")
        if repeated_control_observations < math.floor(args_cli.steps * 0.25):
            raise RuntimeError("Camera frames were not held between 30 Hz control observations.")
        if max(frame_stds) < 8.0 or not 2.0 < float(np.mean(frame_means)) < 253.0:
            raise RuntimeError("Policy camera image content failed the variation/luminance gate.")
        if successes < 1:
            raise RuntimeError("Camera-enabled task did not preserve one expert success.")

        intrinsics = final_metadata["intrinsic_matrix"][0]
        pose_position = final_metadata["position_w"][0]
        pose_quaternion = final_metadata["quaternion_xyzw_w"][0]
        if not torch.isfinite(intrinsics).all() or float(intrinsics[0, 0].item()) <= 0.0:
            raise RuntimeError("Policy camera intrinsic matrix is invalid.")
        if not torch.isfinite(pose_position).all() or not torch.isfinite(pose_quaternion).all():
            raise RuntimeError("Policy camera world pose is invalid.")

        first_path = args_cli.preview_dir / "policy_camera_start.png"
        last_path = args_cli.preview_dir / "policy_camera_end.png"
        previews = {
            "start": save_rgb(first_path, first_rgb),
            "end": save_rgb(last_path, last_rgb),
        }
        elapsed = time.perf_counter() - started
        span_s = max(camera_timestamps[-1] - camera_timestamps[0], task.step_dt)
        effective_camera_hz = (len(camera_timestamps) - 1) / span_s
        report = {
            "schema": "wheel_loader_mobile_vision_smoke_v1",
            "status": "passed",
            "task_id": MOBILE_VISION_TASK_ID,
            "policy": "state_feedback_expert_v1",
            "headless": requested_headless,
            "cameras_enabled": requested_enable_cameras,
            "device": args_cli.device,
            "seed": args_cli.seed,
            "num_envs": 1,
            "camera_count": 1,
            "control_steps": args_cli.steps,
            "control_dt": task.step_dt,
            "simulated_seconds": round(args_cli.steps * task.step_dt, 6),
            "state_observation_dim": cfg.state_observation_dim,
            "rgb_shape_nhwc": [POLICY_CAMERA_HEIGHT, POLICY_CAMERA_WIDTH, 3],
            "rgb_dtype": "uint8",
            "unique_camera_frames": len(camera_timestamps),
            "repeated_control_observations": repeated_control_observations,
            "effective_camera_hz": round(effective_camera_hz, 3),
            "frame_std_min": round(min(frame_stds), 3),
            "frame_std_max": round(max(frame_stds), 3),
            "frame_mean_average": round(float(np.mean(frame_means)), 3),
            "terminations": terminations,
            "truncations": truncations,
            "expert_successes": successes,
            "intrinsic_matrix": [
                [round(float(value), 6) for value in row]
                for row in intrinsics.detach().cpu().tolist()
            ],
            "final_camera_position_w": [
                round(float(value), 6) for value in pose_position.detach().cpu().tolist()
            ],
            "final_camera_quaternion_xyzw_w": [
                round(float(value), 6) for value in pose_quaternion.detach().cpu().tolist()
            ],
            "camera_contract": contract,
            "camera_contract_sha256": contract_sha256,
            "previews": previews,
            "wall_seconds": round(elapsed, 3),
            "peak_process_rss_gib": round(peak_rss / (1024**3), 3),
        }
        args_cli.report.parent.mkdir(parents=True, exist_ok=True)
        args_cli.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("MOBILE_VISION_SMOKE_PASS " + json.dumps(report, ensure_ascii=False))
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
