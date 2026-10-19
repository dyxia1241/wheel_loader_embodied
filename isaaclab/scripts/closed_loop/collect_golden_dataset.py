#!/usr/bin/env python3
"""Collect successful, contract-bound golden trajectories from validated seeds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Collect wheel-loader golden trajectories.")
parser.add_argument("--seeds", type=int, nargs="+", required=True)
parser.add_argument("--validation-report", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--replace", action="store_true")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=False)
args_cli = parser.parse_args()

if args_cli.output.suffix != ".hdf5":
    parser.error("--output must use the .hdf5 suffix")
if args_cli.output.exists() and not args_cli.replace:
    parser.error("--output already exists; pass --replace to overwrite this exact artifact")

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import h5py
import torch

from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from closed_loop import (  # noqa: E402
    GOLDEN_DATASET_SCHEMA,
    build_task_contract,
    load_json,
    sha256_file,
)
from wheel_loader_task import TASK_ID, WheelLoaderScoopEnvCfg  # noqa: E402


def main() -> None:
    if not 1 <= len(args_cli.seeds) <= 50:
        raise ValueError("Golden collection requires 1-50 seeds.")
    if len(set(args_cli.seeds)) != len(args_cli.seeds) or min(args_cli.seeds) < 0:
        raise ValueError("Golden collection seeds must be unique non-negative integers.")

    cfg = WheelLoaderScoopEnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    cfg.compute_final_obs = True
    robot_usd = Path(cfg.scene.loader.spawn.usd_path)
    task_contract = build_task_contract(TASK_ID, cfg, sha256_file(robot_usd))
    validation = load_json(args_cli.validation_report)
    if validation.get("schema") != "wheel_loader_expert_validation_v1":
        raise ValueError("Golden collection requires an expert validation v1 report.")
    if validation.get("status") != "passed" or validation.get("task_id") != TASK_ID:
        raise ValueError("Expert validation report did not pass for this task.")
    if validation.get("task_contract_sha256") != task_contract["sha256"]:
        raise ValueError("Expert validation report uses a different task contract.")
    validated = {
        int(item["seed"]): bool(item["success"])
        for item in validation.get("episode_results", [])
    }
    invalid = [seed for seed in args_cli.seeds if not validated.get(seed, False)]
    if invalid:
        raise ValueError(f"Seeds were not validated as successful: {invalid}.")

    if args_cli.output.exists():
        args_cli.output.unlink()
    env = gym.make(TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = False
    handler = HDF5DatasetFileHandler()
    handler.create(str(args_cli.output), env_name=TASK_ID)
    handler.add_env_args(
        {
            "schema": GOLDEN_DATASET_SCHEMA,
            "observation_dim": cfg.observation_space,
            "action_dim": cfg.action_space,
            "physics_dt": cfg.sim.dt,
            "control_dt": cfg.sim.dt * cfg.decimation,
            "collection_mode": "scripted_expert_golden",
            "robot_usd_sha256": task_contract["robot_usd_sha256"],
            "task_contract": task_contract,
            "task_contract_sha256": task_contract["sha256"],
            "source_validation_sha256": sha256_file(args_cli.validation_report),
            "quaternion_convention": "wxyz",
            "cameras_enabled": False,
        }
    )

    summaries = []
    try:
        with torch.inference_mode():
            for episode_index, episode_seed in enumerate(args_cli.seeds):
                observations, _ = env.reset(seed=episode_seed)
                episode = EpisodeData()
                episode.seed = episode_seed
                final_success = False
                final_metrics = None

                for step in range(task.max_episode_length):
                    task._compute_task_state()
                    action = task.scripted_expert_action()
                    episode.add("obs/policy", observations["policy"][0].cpu())
                    episode.add("actions", action[0].cpu())
                    episode.add("time", torch.tensor(step * task.step_dt, dtype=torch.float32))
                    episode.add("states/joint_pos", task.loader.data.joint_pos.torch[0].cpu())
                    episode.add("states/joint_vel", task.loader.data.joint_vel.torch[0].cpu())
                    episode.add(
                        "states/bucket_pos",
                        task.loader.data.body_pos_w.torch[0, task.bucket_body_id].cpu(),
                    )
                    episode.add(
                        "states/bucket_quat_wxyz",
                        task.loader.data.body_quat_w.torch[0, task.bucket_body_id].cpu(),
                    )
                    episode.add(
                        "states/object_pos",
                        torch.stack(
                            (task.block.data.root_pos_w.torch[0], task.sphere.data.root_pos_w.torch[0])
                        ).cpu(),
                    )
                    episode.add(
                        "states/object_vel",
                        torch.stack(
                            (
                                task.block.data.root_lin_vel_w.torch[0],
                                task.sphere.data.root_lin_vel_w.torch[0],
                            )
                        ).cpu(),
                    )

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
                    episode.add("task/state_valid", metrics["state_valid"][0].float().cpu())
                    episode.add("task/out_of_bounds", metrics["out_of_bounds"][0].float().cpu())
                    episode.add(
                        "task/contained_fraction", metrics["contained_fraction"][0].cpu()
                    )
                    episode.add("task/mean_object_height", metrics["mean_object_height"][0].cpu())
                    episode.add(
                        "task/peak_mean_object_height",
                        metrics["peak_mean_object_height"][0].cpu(),
                    )
                    observations = next_observations

                    if done:
                        final_success = bool(metrics["success"][0].item())
                        final_metrics = metrics
                        completed_steps = step + 1
                        break

                if not final_success or final_metrics is None:
                    raise RuntimeError(f"Validated expert failed while collecting seed {episode_seed}.")
                episode.success = True
                episode.pre_export()
                handler.write_episode(episode)
                handler.flush()
                summaries.append(
                    {
                        "episode": f"demo_{episode_index}",
                        "seed": episode_seed,
                        "steps": completed_steps,
                        "success": True,
                        "peak_mean_object_height": round(
                            float(final_metrics["peak_mean_object_height"][0].item()), 6
                        ),
                    }
                )
    finally:
        handler.close()
        env.close()

    with h5py.File(args_cli.output, "r+") as dataset:
        for summary in summaries:
            dataset["data"][summary["episode"]].attrs["termination_reason"] = "success"

    report = {
        "schema": "wheel_loader_golden_collection_v1",
        "status": "passed",
        "task_id": TASK_ID,
        "task_contract_sha256": task_contract["sha256"],
        "dataset_schema": GOLDEN_DATASET_SCHEMA,
        "dataset": str(args_cli.output.resolve()),
        "dataset_sha256": sha256_file(args_cli.output),
        "episodes": len(summaries),
        "total_steps": sum(item["steps"] for item in summaries),
        "dataset_bytes": args_cli.output.stat().st_size,
        "cameras_enabled": False,
        "episode_summaries": summaries,
    }
    args_cli.report.parent.mkdir(parents=True, exist_ok=True)
    args_cli.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("GOLDEN_COLLECTION_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
