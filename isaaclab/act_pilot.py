"""Validation and planning helpers for the bounded first ACT pilot."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from lerobot_bridge.contract import canonical_json_sha256


ACT_PILOT_CONFIG_SCHEMA = "wheel_loader_hopper_act_pilot_config_v1"
ACT_PILOT_PLAN_SCHEMA = "wheel_loader_hopper_act_pilot_training_plan_v1"


def load_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def resolve_project_path(project_root: Path, value: str) -> Path:
    path = (project_root / value).resolve()
    if not path.is_relative_to(project_root.resolve()):
        raise ValueError(f"ACT pilot path leaves the project root: {value}.")
    return path


def validate_act_pilot_config(config: dict[str, Any]) -> None:
    if config.get("schema") != ACT_PILOT_CONFIG_SCHEMA:
        raise ValueError("Unsupported ACT pilot configuration schema.")
    if config.get("purpose") != "pipeline_overfit_only":
        raise ValueError("The first ACT pilot must remain an overfit pipeline check.")
    dataset = config.get("dataset", {})
    train = dataset.get("train_episodes")
    holdout = dataset.get("holdout_episodes")
    if not isinstance(train, list) or not isinstance(holdout, list) or not train or not holdout:
        raise ValueError("ACT pilot requires non-empty train and holdout episode lists.")
    if any(not isinstance(index, int) or index < 0 for index in train + holdout):
        raise ValueError("ACT pilot episode indices must be non-negative integers.")
    if len(set(train + holdout)) != len(train + holdout):
        raise ValueError("ACT pilot train and holdout episodes must be disjoint and unique.")
    if sorted(train + holdout) != list(range(5)):
        raise ValueError("ACT pilot must bind exactly the five validated geometry episodes.")
    if (
        dataset.get("fps") != 15
        or dataset.get("image_shape_chw") != [3, 240, 320]
        or dataset.get("state_dim") != 23
        or dataset.get("action_dim") != 4
    ):
        raise ValueError("ACT pilot dataset dimensions differ from the deployable contract.")

    policy = config.get("policy", {})
    if policy.get("type") != "act" or policy.get("device") != "cuda":
        raise ValueError("ACT pilot requires the CUDA ACT policy.")
    chunk_size = policy.get("chunk_size")
    action_steps = policy.get("n_action_steps")
    if not isinstance(chunk_size, int) or not isinstance(action_steps, int):
        raise ValueError("ACT chunk sizes must be integers.")
    if not 1 <= action_steps <= chunk_size <= 60:
        raise ValueError("ACT pilot action horizon is outside the bounded range.")
    training = config.get("training", {})
    if (
        training.get("batch_size") not in (1, 2, 4)
        or training.get("num_workers") != 0
        or not 1 <= int(training.get("steps", 0)) <= 5000
        or training.get("wandb") is not False
        or training.get("eval_freq") != 0
    ):
        raise ValueError("ACT pilot training settings violate the bounded first-run policy.")
    resources = config.get("resources", {})
    if (
        resources.get("minimum_free_gpu_mib", 0) < 12288
        or resources.get("maximum_allowed_peak_gpu_mib", 99999) > 18432
        or resources.get("minimum_available_system_memory_gib", 0) < 12.0
        or resources.get("isaac_concurrency_allowed") is not False
    ):
        raise ValueError("ACT pilot resource gates are too permissive.")
    execution = config.get("execution", {})
    expected = {
        "training_started": False,
        "optimizer_created": False,
        "backward_called": False,
        "optimizer_steps": 0,
    }
    if execution != expected:
        raise ValueError("ACT pilot configuration must describe a zero-training state.")


def _git_commit(project_root: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def build_act_pilot_plan(
    project_root: Path,
    config: dict[str, Any],
    conversion: dict[str, Any],
    validation: dict[str, Any],
) -> dict[str, Any]:
    validate_act_pilot_config(config)
    dataset = config["dataset"]
    if conversion.get("status") != "passed" or validation.get("status") != "passed":
        raise ValueError("ACT pilot conversion and validation reports must pass.")
    shared_fields = (
        "repo_id",
        "dataset_dir",
        "dataset_contract_sha256",
        "randomization_plan_sha256",
        "episodes",
        "frames",
        "dataset_tree_sha256",
        "dataset_bytes",
    )
    for field in shared_fields:
        if conversion.get(field) != validation.get(field):
            raise ValueError(f"ACT pilot reports disagree on {field}.")
    if (
        validation.get("repo_id") != dataset["repo_id"]
        or validation.get("episodes") != 5
        or validation.get("fps") != dataset["fps"]
        or validation.get("action_dim") != dataset["action_dim"]
        or validation.get("deployable_state_dim") != dataset["state_dim"]
        or validation.get("training_inputs")
        != [dataset["image_key"], "observation.state"]
        or validation.get("privileged_state_excluded_from_training") is not True
        or validation.get("unique_action_trajectories") != 5
        or validation.get("unique_frame_trees") != 5
    ):
        raise ValueError("ACT pilot validation report violates the training contract.")
    dataset_dir = resolve_project_path(project_root, dataset["root"])
    if Path(validation["dataset_dir"]).resolve() != dataset_dir:
        raise ValueError("ACT pilot configuration points to a different dataset directory.")
    frames = validation["frames_per_episode"]
    train_episodes = dataset["train_episodes"]
    holdout_episodes = dataset["holdout_episodes"]
    return {
        "schema": ACT_PILOT_PLAN_SCHEMA,
        "status": "planned",
        "purpose": config["purpose"],
        "source_git_commit": _git_commit(project_root),
        "config": config,
        "config_sha256": canonical_json_sha256(config),
        "dataset": {
            "repo_id": dataset["repo_id"],
            "directory": str(dataset_dir),
            "tree_sha256": validation["dataset_tree_sha256"],
            "bytes": validation["dataset_bytes"],
            "episodes": validation["episodes"],
            "frames": validation["frames"],
            "contract_sha256": validation["dataset_contract_sha256"],
            "randomization_plan_sha256": validation["randomization_plan_sha256"],
        },
        "splits": {
            "train": {
                "episodes": train_episodes,
                "frames": sum(frames[index] for index in train_episodes),
            },
            "holdout": {
                "episodes": holdout_episodes,
                "frames": sum(frames[index] for index in holdout_episodes),
            },
        },
        "execution_enabled": False,
        "training_started": False,
        "optimizer_created": False,
        "backward_called": False,
        "optimizer_steps": 0,
    }


__all__ = [
    "ACT_PILOT_CONFIG_SCHEMA",
    "ACT_PILOT_PLAN_SCHEMA",
    "build_act_pilot_plan",
    "load_json",
    "resolve_project_path",
    "validate_act_pilot_config",
]
