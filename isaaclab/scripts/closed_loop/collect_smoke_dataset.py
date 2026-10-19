#!/usr/bin/env python3
"""Collect a tiny deterministic expert dataset from the registered task."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Collect a small wheel-loader smoke dataset.")
parser.add_argument("--episodes", type=int, default=2)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=False)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from wheel_loader_task import TASK_ID, WheelLoaderScoopEnvCfg  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    if args_cli.episodes < 1 or args_cli.episodes > 4:
        raise ValueError("Smoke collection is limited to 1-4 episodes.")

    cfg = WheelLoaderScoopEnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    cfg.compute_final_obs = True
    env = gym.make(TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = False

    robot_usd = Path(cfg.scene.loader.spawn.usd_path)
    handler = HDF5DatasetFileHandler()
    handler.create(str(args_cli.output), env_name=TASK_ID)
    handler.add_env_args(
        {
            "schema": "wheel_loader_dataset_v1",
            "observation_dim": cfg.observation_space,
            "action_dim": cfg.action_space,
            "physics_dt": cfg.sim.dt,
            "control_dt": cfg.sim.dt * cfg.decimation,
            "collection_mode": "scripted_expert_smoke",
            "robot_usd_sha256": sha256_file(robot_usd),
            "cameras_enabled": False,
        }
    )

    summaries = []
    with torch.inference_mode():
        for episode_index in range(args_cli.episodes):
            episode_seed = args_cli.seed + episode_index
            observations, _ = env.reset(seed=episode_seed)
            episode = EpisodeData()
            episode.seed = episode_seed
            final_success = False

            for step in range(task.max_episode_length):
                action = task.scripted_expert_action()
                episode.add("obs/policy", observations["policy"][0].cpu())
                episode.add("actions", action[0].cpu())
                episode.add("time", torch.tensor(step * task.step_dt, dtype=torch.float32))
                episode.add("states/joint_pos", task.loader.data.joint_pos.torch[0].cpu())
                episode.add("states/joint_vel", task.loader.data.joint_vel.torch[0].cpu())
                object_pos = torch.stack(
                    (task.block.data.root_pos_w.torch[0], task.sphere.data.root_pos_w.torch[0]), dim=0
                )
                episode.add("states/object_pos", object_pos.cpu())

                next_observations, reward, terminated, truncated, extras = env.step(action)
                done = bool((terminated | truncated)[0].item())
                metrics = extras["task_metrics"]
                terminal_observations = extras.get("final_obs", next_observations)
                next_policy_obs = (
                    terminal_observations["policy"][0] if done else next_observations["policy"][0]
                )
                episode.add("next_obs/policy", next_policy_obs.cpu())
                episode.add("rewards", reward[0].cpu())
                episode.add("terminated", terminated[0].cpu())
                episode.add("truncated", truncated[0].cpu())
                episode.add("task/success", metrics["success"][0].float().cpu())
                episode.add("task/contained_fraction", metrics["contained_fraction"][0].cpu())
                episode.add("task/mean_object_height", metrics["mean_object_height"][0].cpu())
                observations = next_observations

                if done:
                    final_success = bool(metrics["success"][0].item())
                    summaries.append(
                        {
                            "episode": episode_index,
                            "seed": episode_seed,
                            "steps": step + 1,
                            "success": final_success,
                            "peak_mean_object_height": round(
                                float(metrics["peak_mean_object_height"][0].item()), 6
                            ),
                        }
                    )
                    break

            if not final_success:
                raise RuntimeError(f"Expert collection failed for episode {episode_index}.")
            episode.success = final_success
            episode.pre_export()
            handler.write_episode(episode)
            handler.flush()

    handler.close()
    env.close()
    report = {
        "status": "passed",
        "task_id": TASK_ID,
        "dataset": str(args_cli.output),
        "episodes": len(summaries),
        "total_steps": sum(item["steps"] for item in summaries),
        "dataset_bytes": args_cli.output.stat().st_size,
        "dataset_sha256": sha256_file(args_cli.output),
        "episode_summaries": summaries,
    }
    args_cli.report.parent.mkdir(parents=True, exist_ok=True)
    args_cli.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("COLLECT_SMOKE_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
