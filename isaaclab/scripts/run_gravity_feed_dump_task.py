#!/usr/bin/env python3
"""Run one bounded headless evaluation of the registered V3 unload task."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max-steps", type=int, default=900)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--allow-failure", action="store_true")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=False)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import psutil
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from wheel_loader_task import GRAVITY_FEED_DUMP_TASK_ID  # noqa: E402
from wheel_loader_task.wheel_loader_gravity_feed_dump_env import (  # noqa: E402
    EXPERT_PHASE_NAMES,
)
from wheel_loader_task.wheel_loader_gravity_feed_dump_env_cfg import (  # noqa: E402
    WheelLoaderGravityFeedDumpEnvCfg,
)


def scalar(metrics: dict[str, torch.Tensor], key: str, default: float = 0.0) -> float:
    value = metrics.get(key)
    if value is None:
        return default
    return float(value[0].item())


def main() -> None:
    if not 300 <= args_cli.max_steps <= 900:
        raise ValueError("--max-steps must be between 300 and 900.")

    cfg = WheelLoaderGravityFeedDumpEnvCfg()
    cfg.seed = args_cli.seed
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    env = gym.make(GRAVITY_FEED_DUMP_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = False
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    started = time.perf_counter()

    random.seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)
    observation, _ = env.reset(seed=args_cli.seed)
    if observation["policy"].shape != (1, cfg.state_observation_dim):
        raise RuntimeError(f"Unexpected observation shape: {observation['policy'].shape}")

    phase_trace: list[dict[str, int | float | str]] = []
    last_phase = -1
    episode_return = 0.0
    final_metrics: dict[str, torch.Tensor] = {}
    final_cube_positions_local: list[list[float]] = []
    termination_reason = "runner_limit"
    steps = 0

    try:
        with torch.inference_mode():
            for steps in range(1, args_cli.max_steps + 1):
                action = task.state_feedback_expert_action()
                phase = int(task._expert_phase[0].item())
                if phase != last_phase:
                    phase_trace.append(
                        {
                            "step": steps,
                            "time_s": round((steps - 1) * task.step_dt, 4),
                            "phase": phase,
                            "phase_name": EXPERT_PHASE_NAMES[phase],
                            "root_x": round(
                                float(
                                    task.loader.data.root_pos_w.torch[0, 0].item()
                                    - task.scene.env_origins[0, 0].item()
                                ),
                                5,
                            ),
                            "contained_count": int(task._contained_count[0].item()),
                            "delivered_count": int(task._delivered_count[0].item()),
                            "boom_position": round(
                                float(
                                    task.loader.data.joint_pos.torch[
                                        0, task.boom_joint_ids[0]
                                    ].item()
                                ),
                                5,
                            ),
                            "bucket_position": round(
                                float(
                                    task.loader.data.joint_pos.torch[
                                        0, task.bucket_joint_ids[0]
                                    ].item()
                                ),
                                5,
                            ),
                        }
                    )
                    last_phase = phase
                _, reward, terminated, truncated, extras = env.step(action)
                episode_return += float(reward[0].item())
                peak_rss = max(peak_rss, process.memory_info().rss)
                final_metrics = extras.get("task_metrics", {})
                if bool(terminated[0].item()) or bool(truncated[0].item()):
                    if bool(final_metrics.get("success", torch.zeros_like(terminated))[0].item()):
                        termination_reason = "success"
                    elif bool(
                        final_metrics.get("out_of_bounds", torch.zeros_like(terminated))[0].item()
                    ):
                        termination_reason = "out_of_bounds"
                    elif not bool(
                        final_metrics.get("state_valid", torch.ones_like(terminated))[0].item()
                    ):
                        termination_reason = "invalid_state"
                    else:
                        termination_reason = "timeout"
                    break
            final_cube_positions_local = [
                [round(float(value), 5) for value in position]
                for position in (
                    final_metrics.get(
                        "cube_positions",
                        torch.zeros((1, task.cubes.num_bodies, 3), device=task.device),
                    )[0]
                    - task.scene.env_origins[0]
                ).detach().cpu().tolist()
            ]
    finally:
        env.close()

    success = termination_reason == "success"
    report = {
        "schema": "wheel_loader_gravity_feed_dump_task_eval_v3",
        "status": "passed" if success else "failed",
        "task_id": GRAVITY_FEED_DUMP_TASK_ID,
        "policy": "state_feedback_expert_gravity_feed_dump_v3",
        "headless": bool(args_cli.headless),
        "cameras_enabled": False,
        "device": args_cli.device,
        "num_envs": 1,
        "seed": args_cli.seed,
        "success": success,
        "termination_reason": termination_reason,
        "steps": steps,
        "simulated_seconds": round(steps * task.step_dt, 5),
        "return": round(episode_return, 6),
        "observation_dim": cfg.state_observation_dim,
        "action_dim": cfg.action_space,
        "minimum_delivered_cubes": cfg.minimum_delivered_cubes,
        "max_contained_count": int(scalar(final_metrics, "max_contained_count")),
        "max_lifted_contained_count": int(
            scalar(final_metrics, "max_lifted_contained_count")
        ),
        "delivered_count": int(scalar(final_metrics, "delivered_count")),
        "max_delivered_count": int(scalar(final_metrics, "max_delivered_count")),
        "ever_entered_dump_zone_count": int(
            scalar(final_metrics, "ever_entered_dump_zone_count")
        ),
        "spill_count": int(scalar(final_metrics, "spill_count")),
        "expert_retry_count": int(scalar(final_metrics, "expert_retry_count")),
        "peak_cube_height": round(scalar(final_metrics, "peak_cube_height"), 5),
        "final_expert_phase": int(scalar(final_metrics, "expert_phase")),
        "final_root_position_local": [
            round(float(value), 5)
            for value in final_metrics.get(
                "root_position_local", torch.zeros((1, 3), device=task.device)
            )[0].detach().cpu().tolist()
        ],
        "final_cube_positions_local": final_cube_positions_local,
        "phase_trace": phase_trace,
        "wall_seconds": round(time.perf_counter() - started, 3),
        "peak_process_rss_gib": round(peak_rss / (1024**3), 3),
    }
    args_cli.report.parent.mkdir(parents=True, exist_ok=True)
    args_cli.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("GRAVITY_FEED_DUMP_TASK_RESULT " + json.dumps(report, ensure_ascii=False))
    if not success and not args_cli.allow_failure:
        raise RuntimeError(f"V3 expert did not succeed: {termination_reason}")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
