#!/usr/bin/env python3
"""Evaluate a saved policy on a small locked seed suite."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Evaluate a wheel-loader smoke policy.")
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--manifest", type=Path, required=True)
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--seeds", type=int, nargs="+", default=[9001])
parser.add_argument("--max-steps", type=int, default=240)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--hard-cases", type=Path, required=True)
parser.add_argument("--deployment-config", type=Path)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=False)
args_cli = parser.parse_args()

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from closed_loop import (  # noqa: E402
    DEPLOYMENT_CONFIG_SCHEMA,
    RbfBcPolicy,
    SafePolicyAdapter,
    build_task_contract,
    build_deployment_preflight,
    load_config,
    load_json,
    sha256_file,
    validate_policy_artifacts,
)


EXPECTED_TASK_ID = "Isaac-WheelLoader-Fixed-Scoop-Direct-v0"
manifest = load_json(args_cli.manifest)
deployment_config = None
deployment_preflight = None
if args_cli.deployment_config is not None:
    deployment_config = load_config(args_cli.deployment_config, DEPLOYMENT_CONFIG_SCHEMA)
    deployment_preflight = build_deployment_preflight(
        deployment_config, manifest, args_cli.model, args_cli.dataset
    )
    if deployment_config["runtime"]["device"] != args_cli.device:
        raise ValueError("Launcher device does not match the deployment profile.")
    if int(deployment_config["runtime"]["num_envs"]) != 1:
        raise ValueError("This evaluator currently requires exactly one environment.")
    integrity = deployment_preflight["integrity"]
else:
    integrity = validate_policy_artifacts(
        manifest,
        args_cli.model,
        dataset_path=args_cli.dataset,
        expected_task_id=EXPECTED_TASK_ID,
    )

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch


from wheel_loader_task import TASK_ID, WheelLoaderScoopEnvCfg  # noqa: E402


def main() -> None:
    if args_cli.max_steps < 1 or args_cli.max_steps > 520:
        raise ValueError("Smoke evaluation is limited to 1-520 steps per seed.")
    if not 1 <= len(args_cli.seeds) <= 8:
        raise ValueError("Smoke evaluation is limited to 1-8 seeds.")
    if len(set(args_cli.seeds)) != len(args_cli.seeds):
        raise ValueError("Evaluation seeds must be unique.")

    cfg = WheelLoaderScoopEnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    if manifest.get("dataset_schema") == "wheel_loader_golden_dataset_v1":
        current_contract = build_task_contract(
            TASK_ID, cfg, sha256_file(Path(cfg.scene.loader.spawn.usd_path))
        )
        if manifest.get("task_contract_sha256") != current_contract["sha256"]:
            raise ValueError("Policy task contract does not match the current environment.")
        integrity["task_contract_verified"] = True
        integrity["task_contract_sha256"] = current_contract["sha256"]
    if deployment_config is not None:
        if TASK_ID != deployment_config["task_id"]:
            raise ValueError("Registered task ID does not match the deployment profile.")
        if cfg.observation_space != int(deployment_config["observation_dim"]):
            raise ValueError("Environment observation dimension does not match the deployment profile.")
        if cfg.action_space != int(deployment_config["action_dim"]):
            raise ValueError("Environment action dimension does not match the deployment profile.")
        if abs(cfg.sim.dt * cfg.decimation - float(deployment_config["control_dt"])) > 1.0e-9:
            raise ValueError("Environment control period does not match the deployment profile.")
    else:
        if int(manifest["observation_dim"]) != cfg.observation_space:
            raise ValueError("Policy observation dimension does not match the environment contract.")
        if int(manifest["action_dim"]) != cfg.action_space:
            raise ValueError("Policy action dimension does not match the environment contract.")
        if abs(float(manifest["control_dt"]) - cfg.sim.dt * cfg.decimation) > 1.0e-9:
            raise ValueError("Policy control period does not match the environment contract.")
    policy = RbfBcPolicy.load(args_cli.model)
    if policy.observation_dim != cfg.observation_space or policy.action_dim != cfg.action_space:
        raise ValueError("Serialized policy dimensions do not match the environment contract.")
    runtime = SafePolicyAdapter(
        policy=policy,
        safe_action=np.asarray(manifest["safe_action"], dtype=np.float32),
        max_action_delta=float(manifest["max_action_delta"]),
        inference_timeout_ms=float(manifest["inference_timeout_ms"]),
        failure_action=(
            str(deployment_config["safety"]["failure_action"])
            if deployment_config is not None
            else "hold_last"
        ),
    )

    env = gym.make(TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = False
    episode_results = []
    hard_cases = []

    with torch.inference_mode():
        for seed in args_cli.seeds:
            observations, _ = env.reset(seed=seed)
            runtime.reset(batch_size=1)
            success = False
            episode_return = 0.0
            previous_action = None
            action_deltas = []
            last_metrics = {}
            termination_reason = "max_steps"

            for step in range(args_cli.max_steps):
                observation_cpu = observations["policy"].cpu().numpy()
                action_cpu = runtime.act(observation_cpu)
                if previous_action is not None:
                    action_deltas.append(float(np.linalg.norm(action_cpu[0] - previous_action)))
                previous_action = action_cpu[0].copy()
                action = torch.from_numpy(action_cpu).to(task.device)
                observations, reward, terminated, truncated, extras = env.step(action)
                episode_return += float(reward[0].item())
                last_metrics = extras["task_metrics"]
                if bool((terminated | truncated)[0].item()):
                    success = bool(last_metrics["success"][0].item())
                    completed_steps = step + 1
                    if success:
                        termination_reason = "success"
                    elif bool(truncated[0].item()):
                        termination_reason = "timeout"
                    elif not bool(last_metrics["state_valid"][0].item()):
                        termination_reason = "invalid_state"
                    elif bool(last_metrics["out_of_bounds"][0].item()):
                        termination_reason = "out_of_bounds"
                    else:
                        termination_reason = "terminated"
                    break
            else:
                completed_steps = args_cli.max_steps

            result = {
                "seed": seed,
                "success": success,
                "steps": completed_steps,
                "termination_reason": termination_reason,
                "return": round(episode_return, 6),
                "peak_mean_object_height": round(
                    float(last_metrics["peak_mean_object_height"][0].item()), 6
                ),
                "contained_fraction": round(
                    float(last_metrics["contained_fraction"][0].item()), 6
                ),
                "mean_action_delta_l2": round(float(np.mean(action_deltas or [0.0])), 8),
                "max_action_delta_l2": round(float(np.max(action_deltas or [0.0])), 8),
            }
            episode_results.append(result)
            if not success:
                hard_cases.append(result)

    env.close()
    successes = sum(int(result["success"]) for result in episode_results)
    runtime_metrics = runtime.diagnostics()
    runtime_samples = int(runtime_metrics["samples"])
    fallback_rate = (
        int(runtime_metrics["fallback_count"]) / runtime_samples if runtime_samples else 0.0
    )
    runtime_metrics["fallback_rate"] = fallback_rate
    safety_violations = []
    if deployment_config is not None and fallback_rate > float(
        deployment_config["safety"]["max_fallback_rate"]
    ):
        safety_violations.append("fallback_rate")
    passed = successes == len(episode_results) and not safety_violations
    report = {
        "status": "passed" if passed else "failed",
        "task_id": TASK_ID,
        "policy_type": manifest["model_type"],
        "seeds": args_cli.seeds,
        "episodes": len(episode_results),
        "successes": successes,
        "success_rate": successes / len(episode_results),
        "mean_steps": float(np.mean([item["steps"] for item in episode_results])),
        "integrity": integrity,
        "deployment_config_sha256": (
            deployment_preflight["config_sha256"] if deployment_preflight is not None else None
        ),
        "runtime": runtime_metrics,
        "safety_violations": safety_violations,
        "episode_results": episode_results,
    }
    hard_case_queue = {
        "schema": "wheel_loader_hard_case_queue_v1",
        "task_id": TASK_ID,
        "policy_sha256": manifest["model_sha256"],
        "created_utc": datetime.now(UTC).isoformat(),
        "count": len(hard_cases),
        "items": hard_cases,
    }
    args_cli.report.parent.mkdir(parents=True, exist_ok=True)
    args_cli.hard_cases.parent.mkdir(parents=True, exist_ok=True)
    args_cli.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args_cli.hard_cases.write_text(json.dumps(hard_case_queue, indent=2) + "\n", encoding="utf-8")
    if report["status"] != "passed":
        raise RuntimeError(
            "Policy deployment failed: "
            f"failed_seeds={len(episode_results) - successes}, "
            f"safety_violations={safety_violations}."
        )
    print("EVALUATE_POLICY_SMOKE_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
