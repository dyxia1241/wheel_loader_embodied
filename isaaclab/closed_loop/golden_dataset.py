"""Offline validation for reproducible wheel-loader golden trajectories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .artifacts import sha256_file
from .task_contract import verify_task_contract


GOLDEN_DATASET_SCHEMA = "wheel_loader_golden_dataset_v1"
MAX_GOLDEN_EPISODES = 50


def _required_fields(observation_dim: int, action_dim: int) -> dict[str, tuple[int, ...]]:
    return {
        "obs/policy": (observation_dim,),
        "next_obs/policy": (observation_dim,),
        "actions": (action_dim,),
        "rewards": (),
        "terminated": (),
        "truncated": (),
        "time": (),
        "states/joint_pos": (7,),
        "states/joint_vel": (7,),
        "states/bucket_pos": (3,),
        "states/bucket_quat_wxyz": (4,),
        "states/object_pos": (2, 3),
        "states/object_vel": (2, 3),
        "task/success": (),
        "task/state_valid": (),
        "task/out_of_bounds": (),
        "task/contained_fraction": (),
        "task/mean_object_height": (),
        "task/peak_mean_object_height": (),
    }


def _require_json_object(raw: Any, field: str) -> dict[str, Any]:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"{field} must contain a JSON object.")
    return value


def validate_golden_dataset(
    path: str | Path,
    *,
    expected_task_id: str | None = None,
    expected_seeds: list[int] | tuple[int, ...] | None = None,
    min_episodes: int = 1,
    max_episodes: int = MAX_GOLDEN_EPISODES,
) -> dict[str, Any]:
    """Validate schema, synchronization, success labels, and task binding offline."""
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"Golden dataset is not a regular file: {path}.")
    if min_episodes < 1 or max_episodes < min_episodes or max_episodes > MAX_GOLDEN_EPISODES:
        raise ValueError("Invalid golden dataset episode limits.")

    summaries: list[dict[str, Any]] = []
    seen_seeds: set[int] = set()
    total_steps = 0
    with h5py.File(path, "r") as dataset:
        if int(dataset.attrs.get("format_version", -1)) != 1 or "data" not in dataset:
            raise ValueError("Expected Isaac Lab HDF5 format_version=1 with a data group.")
        data = dataset["data"]
        if "env_args" not in data.attrs:
            raise ValueError("Golden dataset is missing data/env_args metadata.")
        env_args = _require_json_object(data.attrs["env_args"], "data/env_args")
        if env_args.get("schema") != GOLDEN_DATASET_SCHEMA:
            raise ValueError(f"Unsupported golden dataset schema: {env_args.get('schema')}.")
        task_id = str(env_args.get("env_name", ""))
        if not task_id or (expected_task_id is not None and task_id != expected_task_id):
            raise ValueError(f"Golden dataset task mismatch: {task_id} != {expected_task_id}.")
        if env_args.get("cameras_enabled") is not False:
            raise ValueError("Golden state dataset must declare cameras_enabled=false.")
        if env_args.get("quaternion_convention") != "wxyz":
            raise ValueError("Golden dataset must declare quaternion_convention=wxyz.")
        observation_dim = int(env_args.get("observation_dim", -1))
        action_dim = int(env_args.get("action_dim", -1))
        if observation_dim != 28 or action_dim != 2:
            raise ValueError("Golden dataset observation/action dimensions do not match the task.")
        control_dt = float(env_args.get("control_dt", 0.0))
        if not np.isfinite(control_dt) or control_dt <= 0.0:
            raise ValueError("Golden dataset has an invalid control period.")
        contract = env_args.get("task_contract")
        if not isinstance(contract, dict):
            raise ValueError("Golden dataset is missing its task contract.")
        task_contract_sha256 = verify_task_contract(contract)
        if env_args.get("task_contract_sha256") != task_contract_sha256:
            raise ValueError("Golden dataset task contract digest metadata does not match.")

        episode_names = sorted(data.keys(), key=lambda name: int(name.rsplit("_", 1)[-1]))
        if not min_episodes <= len(episode_names) <= max_episodes:
            raise ValueError(
                f"Golden dataset episode count {len(episode_names)} is outside "
                f"[{min_episodes}, {max_episodes}]."
            )
        fields = _required_fields(observation_dim, action_dim)
        for episode_name in episode_names:
            episode = data[episode_name]
            length = int(episode.attrs.get("num_samples", 0))
            if not 1 <= length <= 520:
                raise ValueError(f"Invalid episode length {length} in {episode_name}.")
            seed = int(episode.attrs.get("seed", -1))
            if seed < 0 or seed in seen_seeds:
                raise ValueError(f"Invalid or duplicate episode seed {seed}.")
            seen_seeds.add(seed)
            if not bool(episode.attrs.get("success", False)):
                raise ValueError(f"{episode_name} is not marked successful.")
            if episode.attrs.get("termination_reason", "") != "success":
                raise ValueError(f"{episode_name} does not have termination_reason=success.")

            arrays: dict[str, np.ndarray] = {}
            for key, trailing_shape in fields.items():
                if key not in episode:
                    raise ValueError(f"{episode_name} is missing {key}.")
                values = np.asarray(episode[key])
                expected_shape = (length, *trailing_shape)
                if values.shape != expected_shape:
                    raise ValueError(
                        f"{episode_name}/{key} has shape {values.shape}; expected {expected_shape}."
                    )
                if not np.isfinite(values).all():
                    raise ValueError(f"{episode_name}/{key} contains non-finite values.")
                arrays[key] = values

            if float(np.max(np.abs(arrays["actions"]))) > 1.0001:
                raise ValueError(f"{episode_name} contains an action outside [-1, 1].")
            terminated = arrays["terminated"].astype(bool)
            truncated = arrays["truncated"].astype(bool)
            done = terminated | truncated
            if not bool(done[-1]) or bool(np.any(done[:-1])):
                raise ValueError(f"{episode_name} has invalid episode boundaries.")
            timestamps = arrays["time"].astype(np.float64)
            expected_time = np.arange(length, dtype=np.float64) * control_dt
            if not np.allclose(timestamps, expected_time, atol=1.0e-6, rtol=0.0):
                raise ValueError(f"{episode_name} has invalid control timestamps.")
            if length > 1 and not np.allclose(
                arrays["next_obs/policy"][:-1], arrays["obs/policy"][1:], atol=2.0e-5, rtol=0.0
            ):
                raise ValueError(f"{episode_name} observations and actions are not time-aligned.")
            success = arrays["task/success"].astype(bool)
            if not bool(success[-1]) or bool(np.any(success[:-1])):
                raise ValueError(f"{episode_name} has invalid latched success labels.")
            if not bool(np.all(arrays["task/state_valid"].astype(bool))):
                raise ValueError(f"{episode_name} contains an invalid task state.")
            if bool(np.any(arrays["task/out_of_bounds"].astype(bool))):
                raise ValueError(f"{episode_name} contains an out-of-bounds task state.")
            contained = arrays["task/contained_fraction"]
            if float(np.min(contained)) < 0.0 or float(np.max(contained)) > 1.0:
                raise ValueError(f"{episode_name} has an invalid contained fraction.")
            quaternion_norm = np.linalg.norm(arrays["states/bucket_quat_wxyz"], axis=-1)
            if not np.allclose(quaternion_norm, 1.0, atol=1.0e-3, rtol=0.0):
                raise ValueError(f"{episode_name} contains a non-unit bucket quaternion.")

            total_steps += length
            summaries.append(
                {
                    "episode": episode_name,
                    "seed": seed,
                    "steps": length,
                    "success": True,
                    "terminal_contained_fraction": float(contained[-1]),
                    "peak_mean_object_height": float(
                        np.max(arrays["task/peak_mean_object_height"])
                    ),
                }
            )

        if int(data.attrs.get("total", -1)) != total_steps:
            raise ValueError("Root total step count does not match episode contents.")

    actual_seeds = [item["seed"] for item in summaries]
    if expected_seeds is not None and actual_seeds != list(expected_seeds):
        raise ValueError(f"Golden dataset seeds {actual_seeds} do not match {list(expected_seeds)}.")
    return {
        "schema": "wheel_loader_golden_dataset_validation_v1",
        "status": "passed",
        "dataset_schema": GOLDEN_DATASET_SCHEMA,
        "dataset": str(path),
        "dataset_sha256": sha256_file(path),
        "task_id": task_id,
        "task_contract_sha256": task_contract_sha256,
        "episodes": len(summaries),
        "total_steps": total_steps,
        "seeds": actual_seeds,
        "episode_summaries": summaries,
    }
