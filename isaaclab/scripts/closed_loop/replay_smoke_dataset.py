#!/usr/bin/env python3
"""Replay one recorded episode and compare it with the recorded transitions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Replay one wheel-loader smoke episode.")
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--episode", type=int, default=0)
parser.add_argument("--report", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=False)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import h5py
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from wheel_loader_task import TASK_ID, WheelLoaderScoopEnvCfg  # noqa: E402


def main() -> None:
    with h5py.File(args_cli.dataset, "r") as dataset:
        episode_name = f"demo_{args_cli.episode}"
        if episode_name not in dataset["data"]:
            raise KeyError(f"Dataset does not contain {episode_name}.")
        episode = dataset["data"][episode_name]
        actions = np.asarray(episode["actions"], dtype=np.float32)
        recorded_obs = np.asarray(episode["obs/policy"], dtype=np.float32)
        recorded_next_obs = np.asarray(episode["next_obs/policy"], dtype=np.float32)
        recorded_joint_pos = np.asarray(episode["states/joint_pos"], dtype=np.float32)
        recorded_object_pos = np.asarray(episode["states/object_pos"], dtype=np.float32)
        seed = int(episode.attrs["seed"])
        expected_success = bool(episode.attrs["success"])

    cfg = WheelLoaderScoopEnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    cfg.compute_final_obs = True
    env = gym.make(TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = False
    observations, _ = env.reset(seed=seed)

    max_obs_error = 0.0
    max_joint_error = 0.0
    max_object_error = 0.0
    replay_success = False

    with torch.inference_mode():
        for step, stored_action in enumerate(actions):
            current_obs = observations["policy"][0].cpu().numpy()
            current_joint_pos = task.loader.data.joint_pos.torch[0].cpu().numpy()
            current_object_pos = torch.stack(
                (task.block.data.root_pos_w.torch[0], task.sphere.data.root_pos_w.torch[0]), dim=0
            ).cpu().numpy()
            max_obs_error = max(max_obs_error, float(np.max(np.abs(current_obs - recorded_obs[step]))))
            max_joint_error = max(
                max_joint_error, float(np.max(np.abs(current_joint_pos - recorded_joint_pos[step])))
            )
            max_object_error = max(
                max_object_error, float(np.max(np.abs(current_object_pos - recorded_object_pos[step])))
            )

            action = torch.as_tensor(stored_action, device=task.device).unsqueeze(0)
            observations, _, terminated, truncated, extras = env.step(action)
            done = bool((terminated | truncated)[0].item())
            terminal_observations = extras.get("final_obs", observations)
            next_obs = terminal_observations["policy"][0] if done else observations["policy"][0]
            max_obs_error = max(
                max_obs_error,
                float(np.max(np.abs(next_obs.cpu().numpy() - recorded_next_obs[step]))),
            )
            if done:
                replay_success = bool(extras["task_metrics"]["success"][0].item())
                if step != len(actions) - 1:
                    raise RuntimeError(f"Replay ended early at step {step + 1}/{len(actions)}.")

    env.close()
    if replay_success != expected_success:
        raise RuntimeError(f"Replay success mismatch: expected {expected_success}, got {replay_success}.")
    if max_obs_error > 1.0e-3 or max_joint_error > 1.0e-3 or max_object_error > 1.0e-3:
        raise RuntimeError(
            "Replay exceeded deterministic tolerance: "
            f"obs={max_obs_error}, joints={max_joint_error}, objects={max_object_error}."
        )

    report = {
        "status": "passed",
        "task_id": TASK_ID,
        "episode": args_cli.episode,
        "seed": seed,
        "steps": len(actions),
        "success": replay_success,
        "max_observation_error": max_obs_error,
        "max_joint_position_error": max_joint_error,
        "max_object_position_error": max_object_error,
    }
    args_cli.report.parent.mkdir(parents=True, exist_ok=True)
    args_cli.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("REPLAY_SMOKE_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
