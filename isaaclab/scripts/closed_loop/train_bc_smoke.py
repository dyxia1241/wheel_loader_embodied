#!/usr/bin/env python3
"""Fit a tiny CPU-only behavior-cloning policy for interface validation."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np


parser = argparse.ArgumentParser(description="Train a tiny RBF ridge BC smoke policy.")
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--manifest", type=Path, required=True)
parser.add_argument("--training-plan", type=Path, required=True)
parser.add_argument(
    "--execute",
    action="store_true",
    help="Required acknowledgement that this command will execute optimizer work.",
)
args = parser.parse_args()

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from closed_loop import RbfBcPolicy, canonical_json_sha256, load_json, sha256_file  # noqa: E402


def fit_policy(
    observations: np.ndarray,
    actions: np.ndarray,
    ridge: float,
    rbf_center_count: int,
) -> RbfBcPolicy:
    observation_mean = observations.mean(axis=0).astype(np.float32)
    observation_std = observations.std(axis=0).astype(np.float32)
    # Two smoke episodes differ only by centimeter-scale reset jitter. Do not
    # amplify near-constant channels into dominant features.
    observation_std[observation_std < 1.0e-2] = 1.0
    progress = observations[:, -1]
    rbf_centers = np.linspace(
        float(progress.min()), float(progress.max()), rbf_center_count, dtype=np.float32
    )
    spacing = float(rbf_centers[1] - rbf_centers[0])
    rbf_sigma = max(1.5 * spacing, 0.008)
    prototype = RbfBcPolicy(
        weights=np.zeros(
            (1 + observations.shape[1] + len(rbf_centers), actions.shape[1]),
            dtype=np.float32,
        ),
        observation_mean=observation_mean,
        observation_std=observation_std,
        rbf_centers=rbf_centers,
        rbf_sigma=rbf_sigma,
    )
    features = prototype.features(observations).astype(np.float64)
    targets = actions.astype(np.float64)
    regularizer = ridge * np.eye(features.shape[1], dtype=np.float64)
    regularizer[0, 0] = 0.0
    weights = np.linalg.solve(features.T @ features + regularizer, features.T @ targets)
    return RbfBcPolicy(
        weights=weights.astype(np.float32),
        observation_mean=observation_mean,
        observation_std=observation_std,
        rbf_centers=rbf_centers,
        rbf_sigma=rbf_sigma,
    )


def main() -> None:
    if not args.execute:
        raise RuntimeError(
            "Training is disabled by default. Build and review a training plan, then pass --execute."
        )
    plan = load_json(args.training_plan)
    if plan.get("schema") != "wheel_loader_training_plan_v1" or plan.get("status") != "planned":
        raise ValueError("Training plan is not a valid planned run.")
    if plan.get("execution_enabled") is not False or plan.get("optimizer_steps_executed") != 0:
        raise ValueError("Training plan has an invalid execution state.")
    if plan.get("config_sha256") != canonical_json_sha256(plan.get("config", {})):
        raise ValueError("Training plan configuration hash is invalid.")
    if plan.get("dataset", {}).get("sha256") != sha256_file(args.dataset):
        raise ValueError("Training plan dataset hash does not match the requested dataset.")
    config = plan["config"]
    if config["model"]["family"] != "rbf_ridge_bc_smoke":
        raise ValueError("This trainer only supports model.family=rbf_ridge_bc_smoke.")
    ridge = float(config["model"]["parameters"]["ridge"])
    rbf_center_count = int(config["model"]["parameters"]["rbf_centers"])
    train_names = list(plan["splits"]["train"]["episodes"])
    validation_names = list(plan["splits"]["validation"]["episodes"])
    if not train_names or not validation_names:
        raise ValueError("RBF BC training requires non-empty train and validation episode splits.")

    batches: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    with h5py.File(args.dataset, "r") as dataset:
        env_args = json.loads(dataset["data"].attrs["env_args"])
        for episode_name in train_names + validation_names:
            if episode_name not in dataset["data"]:
                raise ValueError(f"Training-plan episode {episode_name} is missing from the dataset.")
            episode = dataset["data"][episode_name]
            if not bool(episode.attrs.get("success", False)):
                raise ValueError(f"Training-plan episode {episode_name} is not successful.")
            batches[episode_name] = (
                np.asarray(episode["obs/policy"], dtype=np.float32),
                np.asarray(episode["actions"], dtype=np.float32),
            )

    total_samples = sum(len(batch[0]) for batch in batches.values())
    if total_samples > int(config["limits"]["max_samples"]):
        raise ValueError("Refusing training because the plan exceeds limits.max_samples.")

    train_observations = np.concatenate([batches[name][0] for name in train_names], axis=0)
    train_actions = np.concatenate([batches[name][1] for name in train_names], axis=0)
    validation_observations = np.concatenate(
        [batches[name][0] for name in validation_names], axis=0
    )
    validation_actions = np.concatenate(
        [batches[name][1] for name in validation_names], axis=0
    )
    if len(train_observations) != int(plan["splits"]["train"]["samples"]):
        raise ValueError("Training split sample count does not match the plan.")
    if len(validation_observations) != int(plan["splits"]["validation"]["samples"]):
        raise ValueError("Validation split sample count does not match the plan.")
    if (
        train_observations.ndim != 2
        or train_actions.ndim != 2
        or len(train_observations) != len(train_actions)
        or train_observations.shape[1] != int(env_args["observation_dim"])
        or train_actions.shape[1] != int(env_args["action_dim"])
    ):
        raise ValueError("Training arrays do not match the dataset observation/action contract.")
    if not all(
        np.isfinite(values).all()
        for values in (
            train_observations,
            train_actions,
            validation_observations,
            validation_actions,
        )
    ):
        raise ValueError("Training or validation arrays contain non-finite values.")
    policy = fit_policy(train_observations, train_actions, ridge, rbf_center_count)
    validation_prediction = policy.act(validation_observations)
    holdout_rmse = float(
        np.sqrt(np.mean((validation_prediction - validation_actions) ** 2))
    )
    train_prediction = policy.act(train_observations)
    train_rmse = float(np.sqrt(np.mean((train_prediction - train_actions) ** 2)))
    policy.save(args.model)

    manifest = {
        "schema": "wheel_loader_policy_manifest_v2",
        "model_type": "rbf_ridge_bc_smoke",
        "task_id": env_args["env_name"],
        "observation_dim": int(env_args["observation_dim"]),
        "action_dim": int(env_args["action_dim"]),
        "control_dt": float(env_args["control_dt"]),
        "dataset_sha256": sha256_file(args.dataset),
        "model_sha256": sha256_file(args.model),
        "episodes": len(train_names),
        "samples": len(train_observations),
        "dataset_episodes": len(train_names) + len(validation_names),
        "dataset_samples": total_samples,
        "validation_samples": len(validation_observations),
        "train_rmse": train_rmse,
        "holdout_rmse": holdout_rmse,
        "ridge": ridge,
        "rbf_centers": rbf_center_count,
        "device": "cpu",
        "dataset_schema": env_args["schema"],
        "robot_usd_sha256": env_args["robot_usd_sha256"],
        "task_contract_sha256": env_args.get("task_contract_sha256"),
        "train_episodes": train_names,
        "validation_episodes": validation_names,
        "holdout_episode": validation_names[0] if len(validation_names) == 1 else None,
        "training_plan_sha256": sha256_file(args.training_plan),
        "safe_action": train_actions[0].astype(float).tolist(),
        "max_action_delta": 0.10,
        "inference_timeout_ms": 10.0,
        "created_utc": datetime.now(UTC).isoformat(),
        "fit_method": "closed_form_ridge",
        "linear_solves": 1,
        "gradient_steps": 0,
    }
    if env_args["schema"] == "wheel_loader_golden_dataset_v1" and not manifest[
        "task_contract_sha256"
    ]:
        raise ValueError("Golden dataset is missing task_contract_sha256 metadata.")
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("TRAIN_BC_SMOKE_PASS " + json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
