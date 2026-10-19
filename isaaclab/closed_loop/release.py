"""Candidate policy release records; this module does not deploy anything."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any


def build_release_candidate(
    policy_manifest: dict[str, Any],
    deployment_preflight: dict[str, Any],
    evaluation_report: dict[str, Any],
) -> dict[str, Any]:
    """Bind a policy to passed preflight and evaluation reports as a candidate."""
    if deployment_preflight.get("status") != "ready":
        raise ValueError("Deployment preflight is not ready.")
    if evaluation_report.get("status") != "passed":
        raise ValueError("Evaluation report did not pass its gates.")
    task_ids = {
        policy_manifest.get("task_id"),
        deployment_preflight.get("task_id"),
        evaluation_report.get("task_id"),
    }
    if len(task_ids) != 1:
        raise ValueError("Release inputs do not share one task ID.")
    integrity = deployment_preflight.get("integrity", {})
    if integrity.get("model_sha256") != policy_manifest.get("model_sha256"):
        raise ValueError("Preflight model hash does not match the policy manifest.")
    if integrity.get("dataset_sha256") != policy_manifest.get("dataset_sha256"):
        raise ValueError("Preflight dataset hash does not match the policy manifest.")
    evaluated_policy = evaluation_report.get("policy", {})
    if evaluated_policy.get("model_sha256") != policy_manifest.get("model_sha256"):
        raise ValueError("Evaluation model hash does not match the policy manifest.")
    if evaluated_policy.get("dataset_sha256") != policy_manifest.get("dataset_sha256"):
        raise ValueError("Evaluation dataset hash does not match the policy manifest.")
    task_contract_sha256 = policy_manifest.get("task_contract_sha256")
    if task_contract_sha256 is not None:
        if integrity.get("task_contract_sha256") != task_contract_sha256:
            raise ValueError("Preflight task contract hash does not match the policy manifest.")
        if evaluated_policy.get("task_contract_sha256") != task_contract_sha256:
            raise ValueError("Evaluation task contract hash does not match the policy manifest.")
    return {
        "schema": "wheel_loader_release_candidate_v1",
        "status": "candidate",
        "deployed": False,
        "task_id": policy_manifest["task_id"],
        "model_type": policy_manifest["model_type"],
        "model_sha256": policy_manifest["model_sha256"],
        "dataset_sha256": policy_manifest["dataset_sha256"],
        "task_contract_sha256": task_contract_sha256,
        "training_plan_sha256": policy_manifest.get("training_plan_sha256"),
        "deployment_config_sha256": deployment_preflight["config_sha256"],
        "evaluation_config_sha256": evaluation_report["evaluation_config_sha256"],
        "evaluation_metrics": evaluation_report["metrics"],
        "created_utc": datetime.now(UTC).isoformat(),
    }
