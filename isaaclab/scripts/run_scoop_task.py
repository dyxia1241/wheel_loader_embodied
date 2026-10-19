#!/usr/bin/env python3
"""Run and evaluate the registered fixed-base wheel-loader scoop task."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Evaluate the fixed wheel-loader scoop task.")
parser.add_argument("--num-envs", type=int, default=1)
parser.add_argument("--episodes", type=int, default=1)
parser.add_argument("--max-steps", type=int, default=520)
parser.add_argument("--report", type=Path, default=None)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=False)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import psutil
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from wheel_loader_task import TASK_ID, WheelLoaderScoopEnvCfg  # noqa: E402


REPORT_PATH = args_cli.report or PROJECT_ROOT / "isaaclab" / "logs" / "scoop_task_eval.json"


def main() -> None:
    if args_cli.num_envs < 1 or args_cli.num_envs > 4:
        raise ValueError("--num-envs must be between 1 and 4 for the resource-safe runner")
    if args_cli.episodes < 1:
        raise ValueError("--episodes must be positive")

    cfg = WheelLoaderScoopEnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    env = gym.make(TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = False
    _, _ = env.reset(seed=cfg.seed)

    process = psutil.Process()
    peak_rss = process.memory_info().rss
    start = time.perf_counter()
    episode_results: list[dict] = []
    running_return = torch.zeros(task.num_envs, device=task.device)
    completed = 0

    episode_steps = torch.zeros(task.num_envs, dtype=torch.long, device=task.device)

    for _ in range(args_cli.max_steps):
        action = task.scripted_expert_action()
        _, reward, terminated, truncated, extras = env.step(action)
        running_return += reward
        episode_steps += 1
        peak_rss = max(peak_rss, process.memory_info().rss)

        done = terminated | truncated
        if torch.any(done):
            metrics = extras.get("task_metrics", {})
            done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            for env_id in done_ids.tolist():
                success = bool(metrics.get("success", torch.zeros_like(terminated))[env_id].item())
                episode_results.append(
                    {
                        "success": success,
                        "steps": int(episode_steps[env_id].item()),
                        "return": round(float(running_return[env_id].item()), 6),
                        "peak_mean_object_height": round(
                            float(metrics.get("peak_mean_object_height", torch.zeros_like(reward))[env_id].item()),
                            6,
                        ),
                        "state_valid": bool(
                            metrics.get("state_valid", torch.ones_like(terminated))[env_id].item()
                        ),
                        "out_of_bounds": bool(
                            metrics.get("out_of_bounds", torch.zeros_like(terminated))[env_id].item()
                        ),
                        "contained_fraction": round(
                            float(metrics.get("contained_fraction", torch.zeros_like(reward))[env_id].item()),
                            6,
                        ),
                        "object_positions": [
                            [round(float(value), 6) for value in position]
                            for position in metrics.get(
                                "object_positions", torch.zeros((task.num_envs, 2, 3), device=task.device)
                            )[env_id].tolist()
                        ],
                        "object_bucket_local": [
                            [round(float(value), 6) for value in position]
                            for position in metrics.get(
                                "object_bucket_local", torch.zeros((task.num_envs, 2, 3), device=task.device)
                            )[env_id].tolist()
                        ],
                    }
                )
                running_return[env_id] = 0.0
                episode_steps[env_id] = 0
                completed += 1
            if completed >= args_cli.episodes * args_cli.num_envs:
                break

    elapsed = time.perf_counter() - start
    if completed < args_cli.episodes * args_cli.num_envs:
        raise RuntimeError(
            f"Evaluation stopped before enough episodes completed: {completed}/"
            f"{args_cli.episodes * args_cli.num_envs}"
        )

    success_count = sum(int(item["success"]) for item in episode_results)
    all_succeeded = success_count == len(episode_results)
    report = {
        "status": "passed" if all_succeeded else "failed",
        "task_id": TASK_ID,
        "headless": bool(args_cli.headless),
        "device": args_cli.device,
        "num_envs": args_cli.num_envs,
        "episodes": len(episode_results),
        "successes": success_count,
        "success_rate": success_count / len(episode_results),
        "wall_seconds": round(elapsed, 3),
        "peak_process_rss_gib": round(peak_rss / (1024**3), 3),
        "episode_results": episode_results,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    env.close()
    if not all_succeeded:
        raise RuntimeError(
            f"Scripted baseline failed {len(episode_results) - success_count}/"
            f"{len(episode_results)} evaluated episodes."
        )
    print("SCOOP_TASK_EVAL_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
