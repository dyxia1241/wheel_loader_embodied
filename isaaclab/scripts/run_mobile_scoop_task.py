#!/usr/bin/env python3
"""Evaluate the registered mobile scoop task with its state-feedback expert."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seeds", nargs="+", type=int, default=[42])
parser.add_argument("--max-steps", type=int, default=360)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--episode-spec", type=Path)
parser.add_argument("--expert-hold-steps", type=int, default=1)
parser.add_argument("--allow-failures", action="store_true")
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

from lerobot_bridge import (  # noqa: E402
    apply_episode_randomization,
    validate_episode_randomization,
)
from wheel_loader_task import MOBILE_TASK_ID  # noqa: E402
from wheel_loader_task.mobile_asset_paths import (  # noqa: E402
    asset_digest,
    loader_usd_path,
    payload_usd_path,
)
from wheel_loader_task.wheel_loader_mobile_scoop_env_cfg import (  # noqa: E402
    WheelLoaderMobileScoopEnvCfg,
)


def rounded_vectors(tensor: torch.Tensor) -> list[list[float]]:
    return [
        [round(float(value), 5) for value in vector]
        for vector in tensor.detach().cpu().tolist()
    ]


def main() -> None:
    if len(args_cli.seeds) != 1:
        raise ValueError(
            "This process accepts exactly one seed. The resource-safe shell runner "
            "launches seeds sequentially and aggregates their reports."
        )
    if not 1 <= args_cli.max_steps <= 360:
        raise ValueError("--max-steps must be between 1 and 360")
    if args_cli.expert_hold_steps not in (1, 2):
        raise ValueError("--expert-hold-steps must be 1 or 2.")

    episode_spec = None
    if args_cli.episode_spec is not None:
        episode_spec = json.loads(args_cli.episode_spec.read_text(encoding="utf-8"))
        validate_episode_randomization(episode_spec)
        if episode_spec["seed"] != args_cli.seeds[0]:
            raise ValueError("Episode specification seed does not match --seeds.")
    cfg = WheelLoaderMobileScoopEnvCfg()
    if episode_spec is not None:
        apply_episode_randomization(cfg, episode_spec)
    cfg.seed = args_cli.seeds[0]
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    env = gym.make(MOBILE_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = False
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    episode_results: list[dict] = []
    start = time.perf_counter()

    try:
        for seed in args_cli.seeds:
            print(f"MOBILE_TASK_EPISODE_START seed={seed}", flush=True)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            observation, _ = env.reset()
            if observation["policy"].shape != (1, cfg.observation_space):
                raise RuntimeError(
                    f"Unexpected observation shape: {observation['policy'].shape}"
                )
            episode_return = 0.0
            max_action_delta = 0.0
            previous_action: torch.Tensor | None = None
            final_metrics: dict[str, torch.Tensor] = {}
            termination_reason = "runner_limit"
            steps = 0
            held_action: torch.Tensor | None = None

            with torch.inference_mode():
                for steps in range(1, args_cli.max_steps + 1):
                    if held_action is None or (steps - 1) % args_cli.expert_hold_steps == 0:
                        held_action = task.state_feedback_expert_action()
                    action = held_action
                    if previous_action is not None:
                        max_action_delta = max(
                            max_action_delta,
                            float(torch.linalg.norm(action - previous_action, dim=-1).max().item()),
                        )
                    previous_action = action.clone()
                    _, reward, terminated, truncated, extras = env.step(action)
                    episode_return += float(reward[0].item())
                    peak_rss = max(peak_rss, process.memory_info().rss)
                    if bool(terminated[0].item()) or bool(truncated[0].item()):
                        final_metrics = extras.get("task_metrics", {})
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

            success = termination_reason == "success"
            zero_long = torch.zeros(1, dtype=torch.long, device=task.device)
            zero_float = torch.zeros(1, device=task.device)
            root_position = final_metrics.get(
                "root_position_local", torch.zeros((1, 3), device=task.device)
            )[0]
            cube_positions = final_metrics.get(
                "cube_positions",
                torch.zeros((1, task.cubes.num_bodies, 3), device=task.device),
            )[0]
            episode_results.append(
                {
                    "seed": seed,
                    "success": success,
                    "steps": steps,
                    "termination_reason": termination_reason,
                    "return": round(episode_return, 6),
                    "max_contained_count": int(
                        final_metrics.get("max_contained_count", zero_long)[0].item()
                    ),
                    "max_lifted_contained_count": int(
                        final_metrics.get("max_lifted_contained_count", zero_long)[0].item()
                    ),
                    "peak_cube_height": round(
                        float(final_metrics.get("peak_cube_height", zero_float)[0].item()), 6
                    ),
                    "root_position_local": [
                        round(float(value), 6) for value in root_position.tolist()
                    ],
                    "final_cube_positions": rounded_vectors(cube_positions),
                    "max_action_delta_l2": round(max_action_delta, 6),
                    "final_expert_phase": int(
                        final_metrics.get("expert_phase", zero_long)[0].item()
                    ),
                }
            )
            print(
                f"MOBILE_TASK_EPISODE_DONE seed={seed} success={success} "
                f"steps={steps} reason={termination_reason}",
                flush=True,
            )
    finally:
        env.close()

    elapsed = time.perf_counter() - start
    successes = sum(int(result["success"]) for result in episode_results)
    all_succeeded = successes == len(episode_results)
    report = {
        "schema": "wheel_loader_mobile_scoop_task_eval_v1",
        "status": "passed" if all_succeeded else "failed",
        "task_id": MOBILE_TASK_ID,
        "policy": "state_feedback_expert_v1",
        "expert_action_hold_steps": args_cli.expert_hold_steps,
        "headless": bool(args_cli.headless),
        "cameras_enabled": False,
        "device": args_cli.device,
        "num_envs": 1,
        "seeds": args_cli.seeds,
        "episode_index": (
            None if episode_spec is None else episode_spec["episode_index"]
        ),
        "randomization_sha256": (
            None if episode_spec is None else episode_spec["sha256"]
        ),
        "reset_seed_method": "python_numpy_torch_before_reset",
        "episodes": len(episode_results),
        "successes": successes,
        "success_rate": successes / len(episode_results),
        "observation_dim": cfg.observation_space,
        "action_dim": cfg.action_space,
        "control_dt": task.step_dt,
        "asset_digest": asset_digest(),
        "loader_usd": str(loader_usd_path()),
        "payload_usd": str(payload_usd_path()),
        "wall_seconds": round(elapsed, 3),
        "peak_process_rss_gib": round(peak_rss / (1024**3), 3),
        "episode_results": episode_results,
    }
    args_cli.report.parent.mkdir(parents=True, exist_ok=True)
    args_cli.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("MOBILE_SCOOP_TASK_EVAL " + json.dumps(report, ensure_ascii=False))
    if not all_succeeded and not args_cli.allow_failures:
        raise RuntimeError(
            f"State-feedback expert failed {len(episode_results) - successes}/"
            f"{len(episode_results)} episodes."
        )


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
