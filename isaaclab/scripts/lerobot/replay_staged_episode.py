#!/usr/bin/env python3
"""Replay one staged 15 Hz action sequence in the camera-free mobile task."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--staging-dir", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=False)
args_cli = parser.parse_args()
requested_headless = bool(args_cli.headless)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import psutil
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from lerobot_bridge import (  # noqa: E402
    apply_episode_randomization,
    load_staged_episode,
    sha256_file,
    validate_episode_randomization,
)
from wheel_loader_task import MOBILE_TASK_ID  # noqa: E402
from wheel_loader_task.wheel_loader_mobile_scoop_env_cfg import (  # noqa: E402
    WheelLoaderMobileScoopEnvCfg,
)


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    staging_dir = args_cli.staging_dir.resolve()
    manifest, arrays = load_staged_episode(staging_dir)
    cfg = WheelLoaderMobileScoopEnvCfg()
    episode_spec = manifest.get("episode_randomization")
    if episode_spec is not None:
        validate_episode_randomization(episode_spec)
        if int(episode_spec["seed"]) != int(manifest["seed"]):
            raise ValueError("Randomization and staging seeds do not match.")
        apply_episode_randomization(cfg, episode_spec)
    cfg.seed = int(manifest["seed"])
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    cfg.compute_final_obs = True
    env = gym.make(MOBILE_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = False
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    started = time.perf_counter()
    max_observation_error = 0.0
    max_interval_reward_error = 0.0
    completed_steps = 0
    replay_success = False
    final_metrics: dict[str, torch.Tensor] | None = None

    try:
        observation, _ = env.reset(seed=int(manifest["seed"]))
        with torch.inference_mode():
            for sample_index, (stored_action, action_repeat) in enumerate(
                zip(arrays["action"], arrays["action_repeat"], strict=True)
            ):
                current = observation["policy"][0].detach().cpu()
                expected = torch.from_numpy(arrays["privileged_state"][sample_index])
                max_observation_error = max(
                    max_observation_error,
                    float(torch.max(torch.abs(current - expected)).item()),
                )
                action = torch.from_numpy(stored_action).to(task.device).unsqueeze(0)
                interval_reward = 0.0
                for repeat_index in range(int(action_repeat)):
                    observation, reward, terminated, truncated, extras = env.step(action)
                    completed_steps += 1
                    interval_reward += float(reward[0].item())
                    peak_rss = max(peak_rss, process.memory_info().rss)
                    done = bool((terminated | truncated)[0].item())
                    if done:
                        if sample_index != len(arrays["action"]) - 1:
                            raise RuntimeError(
                                f"Replay ended early at sample {sample_index}/{len(arrays['action'])}."
                            )
                        if repeat_index != int(action_repeat) - 1:
                            raise RuntimeError("Replay ended before the final stored action repeat.")
                        final_metrics = extras.get("task_metrics")
                        if final_metrics is None:
                            raise RuntimeError("Replay terminal transition omitted task metrics.")
                        replay_success = bool(final_metrics["success"][0].item())
                max_interval_reward_error = max(
                    max_interval_reward_error,
                    abs(interval_reward - float(arrays["reward"][sample_index])),
                )
    finally:
        env.close()

    if completed_steps != int(manifest["control_steps"]):
        raise RuntimeError("Replay control-step count differs from the staging episode.")
    if not replay_success or final_metrics is None:
        raise RuntimeError("Staged action replay did not reproduce task success.")
    if max_observation_error > 1.0e-3 or max_interval_reward_error > 1.0e-3:
        raise RuntimeError(
            "Staged replay drift exceeded tolerance: "
            f"observation={max_observation_error} reward={max_interval_reward_error}."
        )

    report = {
        "schema": "wheel_loader_lerobot_replay_v1",
        "status": "passed",
        "task_id": MOBILE_TASK_ID,
        "source_task_id": manifest["task_id"],
        "staging_dir": str(staging_dir),
        "staging_manifest_sha256": sha256_file(staging_dir / "manifest.json"),
        "dataset_contract_sha256": manifest["dataset_contract_sha256"],
        "seed": int(manifest["seed"]),
        "episode_index": (
            None if episode_spec is None else int(episode_spec["episode_index"])
        ),
        "randomization_sha256": (
            None if episode_spec is None else episode_spec["sha256"]
        ),
        "headless": requested_headless,
        "cameras_enabled": False,
        "num_envs": 1,
        "samples": len(arrays["action"]),
        "control_steps": completed_steps,
        "success": True,
        "max_observation_error": max_observation_error,
        "max_interval_reward_error": max_interval_reward_error,
        "max_lifted_contained_count": int(
            final_metrics["max_lifted_contained_count"][0].item()
        ),
        "wall_seconds": round(time.perf_counter() - started, 3),
        "peak_process_rss_gib": round(peak_rss / (1024**3), 3),
        "training_started": False,
    }
    write_json(args_cli.report, report)
    print("LEROBOT_REPLAY_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
