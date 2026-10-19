"""Offline deployment preflight checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .artifacts import validate_policy_artifacts
from .config import canonical_json_sha256, validate_deployment_config


def build_deployment_preflight(
    config: dict[str, Any],
    manifest: dict[str, Any],
    model_path: str | Path,
    dataset_path: str | Path,
) -> dict[str, Any]:
    """Verify a bundle against a deployment profile without loading Isaac Sim."""
    validate_deployment_config(config)
    integrity = validate_policy_artifacts(
        manifest,
        model_path,
        dataset_path=dataset_path,
        expected_task_id=config["task_id"],
        expected_observation_dim=int(config["observation_dim"]),
        expected_action_dim=int(config["action_dim"]),
        expected_control_dt=float(config["control_dt"]),
    )
    safety = config["safety"]
    if float(manifest["max_action_delta"]) > float(safety["max_action_delta"]):
        raise ValueError("Policy action-rate limit is weaker than the deployment profile.")
    if float(manifest["inference_timeout_ms"]) > float(safety["inference_timeout_ms"]):
        raise ValueError("Policy inference timeout is weaker than the deployment profile.")

    return {
        "schema": "wheel_loader_deployment_preflight_v1",
        "status": "ready",
        "simulator_started": False,
        "actions_sent": 0,
        "task_id": config["task_id"],
        "config_sha256": canonical_json_sha256(config),
        "policy_manifest_schema": manifest["schema"],
        "policy_model_type": manifest["model_type"],
        "integrity": integrity,
        "runtime": config["runtime"],
        "safety": {
            **safety,
            "policy_safe_action": manifest["safe_action"],
            "policy_max_action_delta": manifest["max_action_delta"],
            "policy_inference_timeout_ms": manifest["inference_timeout_ms"],
        },
        "resources": config["resources"],
    }
