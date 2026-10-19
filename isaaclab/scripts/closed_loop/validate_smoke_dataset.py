#!/usr/bin/env python3
"""Validate the small HDF5 dataset without loading Isaac Sim or a GPU runtime."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np


parser = argparse.ArgumentParser(description="Validate wheel-loader dataset schema v1.")
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
args = parser.parse_args()

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from closed_loop import sha256_file  # noqa: E402


REQUIRED = {
    "obs/policy": (28,),
    "next_obs/policy": (28,),
    "actions": (2,),
    "rewards": (),
    "terminated": (),
    "truncated": (),
    "time": (),
    "states/joint_pos": (7,),
    "states/joint_vel": (7,),
    "states/object_pos": (2, 3),
    "task/success": (),
    "task/contained_fraction": (),
    "task/mean_object_height": (),
}


def main() -> None:
    summaries = []
    seeds = set()
    with h5py.File(args.dataset, "r") as dataset:
        if int(dataset.attrs.get("format_version", -1)) != 1:
            raise ValueError("Expected Isaac Lab HDF5 format_version=1.")
        if "data" not in dataset:
            raise ValueError("Missing root data group.")
        data = dataset["data"]
        env_args = json.loads(data.attrs["env_args"])
        expected_metadata = {
            "schema": "wheel_loader_dataset_v1",
            "observation_dim": 28,
            "action_dim": 2,
            "cameras_enabled": False,
        }
        for key, expected in expected_metadata.items():
            if env_args.get(key) != expected:
                raise ValueError(f"Dataset metadata mismatch for {key}: {env_args.get(key)} != {expected}.")
        if len(env_args.get("robot_usd_sha256", "")) != 64:
            raise ValueError("Dataset metadata is missing a valid robot USD SHA-256.")
        control_dt = float(env_args["control_dt"])
        if len(data) < 1 or len(data) > 4:
            raise ValueError("Smoke dataset must contain 1-4 episodes.")

        total_steps = 0
        for episode_name in sorted(data.keys()):
            episode = data[episode_name]
            length = int(episode.attrs["num_samples"])
            if length < 1 or length > 520:
                raise ValueError(f"Invalid smoke episode length {length} in {episode_name}.")
            for key, trailing_shape in REQUIRED.items():
                if key not in episode:
                    raise ValueError(f"{episode_name} is missing {key}.")
                values = np.asarray(episode[key])
                if values.shape != (length, *trailing_shape):
                    raise ValueError(
                        f"{episode_name}/{key} has shape {values.shape}; expected {(length, *trailing_shape)}."
                    )
                if not np.isfinite(values).all():
                    raise ValueError(f"{episode_name}/{key} contains non-finite values.")

            actions = np.asarray(episode["actions"])
            if np.max(np.abs(actions)) > 1.0001:
                raise ValueError(f"{episode_name} contains an action outside [-1, 1].")
            terminated = np.asarray(episode["terminated"], dtype=bool)
            truncated = np.asarray(episode["truncated"], dtype=bool)
            if not bool(terminated[-1] or truncated[-1]):
                raise ValueError(f"{episode_name} does not end with a done transition.")
            if np.any(terminated[:-1] | truncated[:-1]):
                raise ValueError(f"{episode_name} has an early done flag.")
            if not bool(episode.attrs.get("success", False)):
                raise ValueError(f"{episode_name} was not marked successful.")
            seed = int(episode.attrs["seed"])
            if seed in seeds:
                raise ValueError(f"Duplicate episode seed {seed}.")
            seeds.add(seed)
            timestamps = np.asarray(episode["time"], dtype=np.float64)
            expected_timestamps = np.arange(length, dtype=np.float64) * control_dt
            if not np.allclose(timestamps, expected_timestamps, atol=1.0e-6, rtol=0.0):
                raise ValueError(f"{episode_name} has invalid control timestamps.")
            if not bool(np.asarray(episode["task/success"])[-1]):
                raise ValueError(f"{episode_name} terminal task/success is false.")

            total_steps += length
            summaries.append(
                {
                    "episode": episode_name,
                    "seed": seed,
                    "steps": length,
                    "success": True,
                }
            )

        if int(data.attrs["total"]) != total_steps:
            raise ValueError("Root total step count does not match episode contents.")

    report = {
        "status": "passed",
        "schema": "wheel_loader_dataset_v1",
        "dataset": str(args.dataset),
        "dataset_sha256": sha256_file(args.dataset),
        "episodes": len(summaries),
        "total_steps": total_steps,
        "episode_summaries": summaries,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("VALIDATE_SMOKE_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
