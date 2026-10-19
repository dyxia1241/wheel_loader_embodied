#!/usr/bin/env python3
"""Replay golden episodes and enforce deterministic state tolerances."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Replay wheel-loader golden trajectories.")
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--episodes", type=int, nargs="*")
parser.add_argument("--atol", type=float, default=1.0e-3)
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

from closed_loop import (  # noqa: E402
    build_task_contract,
    sha256_file,
    validate_golden_dataset,
)
from wheel_loader_task import TASK_ID, WheelLoaderScoopEnvCfg  # noqa: E402


def maximum_error(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.max(np.abs(actual - expected)))


def quaternion_error(actual: np.ndarray, expected: np.ndarray) -> float:
    return min(maximum_error(actual, expected), maximum_error(actual, -expected))


def main() -> None:
    if not 0.0 < args_cli.atol <= 0.1:
        raise ValueError("--atol must be in (0, 0.1].")
    inventory = validate_golden_dataset(args_cli.dataset, expected_task_id=TASK_ID)
    all_indices = list(range(inventory["episodes"]))
    selected = all_indices if args_cli.episodes is None else args_cli.episodes
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("Replay episode indices must be a non-empty unique list.")
    if any(index not in all_indices for index in selected):
        raise ValueError(f"Replay episode indices must be within {all_indices}.")

    cfg = WheelLoaderScoopEnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    cfg.compute_final_obs = True
    current_contract = build_task_contract(
        TASK_ID, cfg, sha256_file(Path(cfg.scene.loader.spawn.usd_path))
    )
    if current_contract["sha256"] != inventory["task_contract_sha256"]:
        raise ValueError("Current task contract does not match the golden dataset.")

    env = gym.make(TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = False
    results = []
    global_errors = {
        "observation": 0.0,
        "joint_position": 0.0,
        "joint_velocity": 0.0,
        "bucket_position": 0.0,
        "bucket_quaternion": 0.0,
        "object_position": 0.0,
        "object_velocity": 0.0,
    }

    try:
        with h5py.File(args_cli.dataset, "r") as dataset, torch.inference_mode():
            for episode_index in selected:
                episode_name = f"demo_{episode_index}"
                episode = dataset["data"][episode_name]
                arrays = {
                    key: np.asarray(episode[key], dtype=np.float32)
                    for key in (
                        "actions",
                        "obs/policy",
                        "next_obs/policy",
                        "states/joint_pos",
                        "states/joint_vel",
                        "states/bucket_pos",
                        "states/bucket_quat_wxyz",
                        "states/object_pos",
                        "states/object_vel",
                    )
                }
                seed = int(episode.attrs["seed"])
                observations, _ = env.reset(seed=seed)
                errors = {key: 0.0 for key in global_errors}
                replay_success = False
                replay_done = False

                for step, stored_action in enumerate(arrays["actions"]):
                    task._compute_task_state()
                    current = {
                        "observation": observations["policy"][0].cpu().numpy(),
                        "joint_position": task.loader.data.joint_pos.torch[0].cpu().numpy(),
                        "joint_velocity": task.loader.data.joint_vel.torch[0].cpu().numpy(),
                        "bucket_position": task.loader.data.body_pos_w.torch[
                            0, task.bucket_body_id
                        ].cpu().numpy(),
                        "bucket_quaternion": task.loader.data.body_quat_w.torch[
                            0, task.bucket_body_id
                        ].cpu().numpy(),
                        "object_position": torch.stack(
                            (task.block.data.root_pos_w.torch[0], task.sphere.data.root_pos_w.torch[0])
                        ).cpu().numpy(),
                        "object_velocity": torch.stack(
                            (
                                task.block.data.root_lin_vel_w.torch[0],
                                task.sphere.data.root_lin_vel_w.torch[0],
                            )
                        ).cpu().numpy(),
                    }
                    expected = {
                        "observation": arrays["obs/policy"][step],
                        "joint_position": arrays["states/joint_pos"][step],
                        "joint_velocity": arrays["states/joint_vel"][step],
                        "bucket_position": arrays["states/bucket_pos"][step],
                        "bucket_quaternion": arrays["states/bucket_quat_wxyz"][step],
                        "object_position": arrays["states/object_pos"][step],
                        "object_velocity": arrays["states/object_vel"][step],
                    }
                    for key in errors:
                        value = (
                            quaternion_error(current[key], expected[key])
                            if key == "bucket_quaternion"
                            else maximum_error(current[key], expected[key])
                        )
                        errors[key] = max(errors[key], value)

                    action = torch.as_tensor(stored_action, device=task.device).unsqueeze(0)
                    observations, _, terminated, truncated, extras = env.step(action)
                    replay_done = bool((terminated | truncated)[0].item())
                    terminal_observations = extras.get("final_obs", observations)
                    next_obs = (
                        terminal_observations["policy"][0]
                        if replay_done
                        else observations["policy"][0]
                    )
                    errors["observation"] = max(
                        errors["observation"],
                        maximum_error(next_obs.cpu().numpy(), arrays["next_obs/policy"][step]),
                    )
                    if replay_done:
                        replay_success = bool(extras["task_metrics"]["success"][0].item())
                        if step != len(arrays["actions"]) - 1:
                            raise RuntimeError(
                                f"{episode_name} replay ended early at "
                                f"{step + 1}/{len(arrays['actions'])}."
                            )

                passed = replay_done and replay_success and max(errors.values()) <= args_cli.atol
                for key, value in errors.items():
                    global_errors[key] = max(global_errors[key], value)
                results.append(
                    {
                        "episode": episode_name,
                        "seed": seed,
                        "steps": len(arrays["actions"]),
                        "success": replay_success,
                        "done": replay_done,
                        "passed": passed,
                        "max_errors": errors,
                    }
                )
    finally:
        env.close()

    passed = all(item["passed"] for item in results)
    report = {
        "schema": "wheel_loader_golden_replay_v1",
        "status": "passed" if passed else "failed",
        "task_id": TASK_ID,
        "dataset": str(args_cli.dataset.resolve()),
        "dataset_sha256": inventory["dataset_sha256"],
        "task_contract_sha256": inventory["task_contract_sha256"],
        "absolute_tolerance": args_cli.atol,
        "episodes": len(results),
        "episode_results": results,
        "max_errors": global_errors,
    }
    args_cli.report.parent.mkdir(parents=True, exist_ok=True)
    args_cli.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not passed:
        raise RuntimeError(
            f"Golden replay failed deterministic tolerance {args_cli.atol}: {global_errors}."
        )
    print("GOLDEN_REPLAY_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
