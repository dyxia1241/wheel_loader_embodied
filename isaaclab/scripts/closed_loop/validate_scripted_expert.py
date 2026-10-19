#!/usr/bin/env python3
"""Validate the scripted expert over an explicit, reproducible seed suite."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Validate the wheel-loader scripted expert.")
parser.add_argument("--seeds", type=int, nargs="+", required=True)
parser.add_argument("--max-steps", type=int, default=520)
parser.add_argument("--min-success-rate", type=float, default=0.90)
parser.add_argument("--report", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=False)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from closed_loop import build_task_contract, sha256_file  # noqa: E402
from wheel_loader_task import TASK_ID, WheelLoaderScoopEnvCfg  # noqa: E402


def termination_reason(success: bool, terminated: bool, truncated: bool, metrics: dict) -> str:
    if success:
        return "success"
    if truncated:
        return "timeout"
    if not bool(metrics["state_valid"][0].item()):
        return "invalid_state"
    if bool(metrics["out_of_bounds"][0].item()):
        return "out_of_bounds"
    if terminated:
        return "terminated"
    return "max_steps"


def main() -> None:
    if not 1 <= len(args_cli.seeds) <= 50:
        raise ValueError("Expert validation requires 1-50 seeds.")
    if len(set(args_cli.seeds)) != len(args_cli.seeds) or min(args_cli.seeds) < 0:
        raise ValueError("Expert validation seeds must be unique non-negative integers.")
    if not 1 <= args_cli.max_steps <= 520:
        raise ValueError("--max-steps must be between 1 and 520.")
    if not 0.0 <= args_cli.min_success_rate <= 1.0:
        raise ValueError("--min-success-rate must be in [0, 1].")

    cfg = WheelLoaderScoopEnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    robot_usd = Path(cfg.scene.loader.spawn.usd_path)
    task_contract = build_task_contract(TASK_ID, cfg, sha256_file(robot_usd))
    env = gym.make(TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = False
    episode_results = []
    start = time.perf_counter()

    with torch.inference_mode():
        for seed in args_cli.seeds:
            observations, _ = env.reset(seed=seed)
            del observations
            episode_return = 0.0
            action_deltas: list[float] = []
            previous_action = None
            last_metrics = None
            success = False
            completed_steps = args_cli.max_steps
            terminated_flag = False
            truncated_flag = False

            for step in range(args_cli.max_steps):
                action = task.scripted_expert_action()
                action_cpu = action[0].detach().cpu().numpy()
                if previous_action is not None:
                    action_deltas.append(float(np.linalg.norm(action_cpu - previous_action)))
                previous_action = action_cpu.copy()
                _, reward, terminated, truncated, extras = env.step(action)
                episode_return += float(reward[0].item())
                last_metrics = extras["task_metrics"]
                terminated_flag = bool(terminated[0].item())
                truncated_flag = bool(truncated[0].item())
                if terminated_flag or truncated_flag:
                    success = bool(last_metrics["success"][0].item())
                    completed_steps = step + 1
                    break

            if last_metrics is None:
                raise RuntimeError("Expert validation did not execute a simulator step.")
            episode_results.append(
                {
                    "seed": seed,
                    "success": success,
                    "steps": completed_steps,
                    "termination_reason": termination_reason(
                        success, terminated_flag, truncated_flag, last_metrics
                    ),
                    "return": round(episode_return, 6),
                    "state_valid": bool(last_metrics["state_valid"][0].item()),
                    "out_of_bounds": bool(last_metrics["out_of_bounds"][0].item()),
                    "contained_fraction": round(
                        float(last_metrics["contained_fraction"][0].item()), 6
                    ),
                    "peak_mean_object_height": round(
                        float(last_metrics["peak_mean_object_height"][0].item()), 6
                    ),
                    "max_action_delta_l2": round(float(max(action_deltas or [0.0])), 8),
                }
            )

    env.close()
    successes = sum(int(item["success"]) for item in episode_results)
    success_rate = successes / len(episode_results)
    report = {
        "schema": "wheel_loader_expert_validation_v1",
        "status": "passed" if success_rate >= args_cli.min_success_rate else "failed",
        "task_id": TASK_ID,
        "task_contract_sha256": task_contract["sha256"],
        "headless": bool(args_cli.headless),
        "cameras_enabled": False,
        "device": args_cli.device,
        "seeds": args_cli.seeds,
        "episodes": len(episode_results),
        "successes": successes,
        "success_rate": success_rate,
        "minimum_success_rate": args_cli.min_success_rate,
        "mean_steps": float(np.mean([item["steps"] for item in episode_results])),
        "wall_seconds": round(time.perf_counter() - start, 3),
        "episode_results": episode_results,
    }
    args_cli.report.parent.mkdir(parents=True, exist_ok=True)
    args_cli.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report["status"] != "passed":
        failed_seeds = [item["seed"] for item in episode_results if not item["success"]]
        raise RuntimeError(
            f"Scripted expert success rate {success_rate:.3f} is below "
            f"{args_cli.min_success_rate:.3f}; failed_seeds={failed_seeds}."
        )
    print("EXPERT_VALIDATION_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
