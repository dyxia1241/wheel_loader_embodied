"""Offline policy evaluation aggregation and acceptance gates."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np

from .config import canonical_json_sha256, validate_evaluation_config


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return a 95% Wilson interval for a binomial success rate."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    radius = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def evaluate_deployment_report(
    config: dict[str, Any], deployment_report: dict[str, Any]
) -> dict[str, Any]:
    """Evaluate a simulator-produced report without rerunning simulation."""
    validate_evaluation_config(config)
    if deployment_report.get("task_id") != config["task_id"]:
        raise ValueError("Evaluation task ID does not match the deployment report.")
    episodes = deployment_report.get("episode_results")
    runtime = deployment_report.get("runtime")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("Deployment report has no episode_results.")
    if not isinstance(runtime, dict):
        raise ValueError("Deployment report has no runtime metrics.")
    integrity = deployment_report.get("integrity")
    if not isinstance(integrity, dict):
        raise ValueError("Deployment report has no artifact integrity record.")
    if integrity.get("model_verified") is not True or integrity.get("dataset_verified") is not True:
        raise ValueError("Deployment report artifacts were not verified.")
    for field in ("model_sha256", "dataset_sha256"):
        value = integrity.get(field)
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError(f"Deployment report has an invalid {field}.")

    runtime_samples = runtime.get("samples", runtime.get("calls", 0))
    fallback_count_value = runtime.get("fallback_count", 0)
    if (
        isinstance(runtime_samples, bool)
        or not isinstance(runtime_samples, int)
        or runtime_samples <= 0
    ):
        raise ValueError("Deployment runtime sample count must be a positive integer.")
    if (
        isinstance(fallback_count_value, bool)
        or not isinstance(fallback_count_value, int)
        or not 0 <= fallback_count_value <= runtime_samples
    ):
        raise ValueError("Deployment fallback count is outside [0, samples].")
    latency_p95_ms = float(runtime.get("latency_p95_ms", math.inf))
    if not math.isfinite(latency_p95_ms) or latency_p95_ms < 0.0:
        raise ValueError("Deployment latency_p95_ms must be finite and non-negative.")

    report_seeds = [int(item["seed"]) for item in episodes]
    if len(report_seeds) != len(set(report_seeds)):
        raise ValueError("Deployment report contains duplicate seeds.")
    expected_seeds = [int(seed) for seed in config["locked_seeds"]]
    if config["require_exact_seed_set"] and set(report_seeds) != set(expected_seeds):
        raise ValueError("Deployment report does not contain the exact locked seed set.")
    if not set(report_seeds).issubset(set(expected_seeds)):
        raise ValueError("Deployment report contains an unlocked evaluation seed.")

    required_episode_fields = {
        "success",
        "steps",
        "termination_reason",
        "return",
        "peak_mean_object_height",
        "contained_fraction",
        "max_action_delta_l2",
    }
    for item in episodes:
        missing = required_episode_fields - item.keys()
        if missing:
            raise ValueError(f"Evaluation episode is missing fields: {sorted(missing)}.")
        numeric = [
            item["steps"],
            item["return"],
            item["peak_mean_object_height"],
            item["contained_fraction"],
            item["max_action_delta_l2"],
        ]
        if not all(math.isfinite(float(value)) for value in numeric):
            raise ValueError("Evaluation episode contains a non-finite metric.")
        if not isinstance(item["success"], bool):
            raise ValueError("Evaluation episode success must be boolean.")
        if int(item["steps"]) <= 0:
            raise ValueError("Evaluation episode steps must be positive.")
        if not 0.0 <= float(item["contained_fraction"]) <= 1.0:
            raise ValueError("Evaluation contained_fraction must be in [0, 1].")
        if float(item["max_action_delta_l2"]) < 0.0:
            raise ValueError("Evaluation max_action_delta_l2 must be non-negative.")

    total = len(episodes)
    successes = sum(bool(item["success"]) for item in episodes)
    calls = int(runtime_samples)
    fallback_count = int(fallback_count_value)
    fallback_rate = fallback_count / calls if calls else (1.0 if fallback_count else 0.0)
    success_rate = successes / total
    interval = wilson_interval(successes, total)
    metrics = {
        "episodes": total,
        "successes": successes,
        "success_rate": success_rate,
        "success_rate_wilson_95": [interval[0], interval[1]],
        "mean_return": float(np.mean([float(item["return"]) for item in episodes])),
        "mean_steps": float(np.mean([int(item["steps"]) for item in episodes])),
        "mean_peak_object_height": float(
            np.mean([float(item["peak_mean_object_height"]) for item in episodes])
        ),
        "mean_contained_fraction": float(
            np.mean([float(item["contained_fraction"]) for item in episodes])
        ),
        "max_action_delta_l2": float(
            np.max([float(item["max_action_delta_l2"]) for item in episodes])
        ),
        "fallback_rate": fallback_rate,
        "latency_p95_ms": latency_p95_ms,
        "termination_reasons": dict(Counter(str(item["termination_reason"]) for item in episodes)),
    }
    gates_config = config["gates"]
    gate_values = [
        ("minimum_episode_count", metrics["episodes"], ">=", int(gates_config["min_episodes"])),
        ("minimum_success_rate", metrics["success_rate"], ">=", float(gates_config["min_success_rate"])),
        ("maximum_fallback_rate", metrics["fallback_rate"], "<=", float(gates_config["max_fallback_rate"])),
        ("maximum_latency_p95_ms", metrics["latency_p95_ms"], "<=", float(gates_config["max_latency_p95_ms"])),
        ("maximum_action_delta_l2", metrics["max_action_delta_l2"], "<=", float(gates_config["max_action_delta_l2"])),
        (
            "minimum_mean_contained_fraction",
            metrics["mean_contained_fraction"],
            ">=",
            float(gates_config["min_mean_contained_fraction"]),
        ),
        (
            "minimum_mean_peak_object_height",
            metrics["mean_peak_object_height"],
            ">=",
            float(gates_config["min_mean_peak_object_height"]),
        ),
        (
            "maximum_invalid_state_terminations",
            metrics["termination_reasons"].get("invalid_state", 0),
            "<=",
            int(gates_config["max_invalid_state_terminations"]),
        ),
        (
            "maximum_out_of_bounds_terminations",
            metrics["termination_reasons"].get("out_of_bounds", 0),
            "<=",
            int(gates_config["max_out_of_bounds_terminations"]),
        ),
        (
            "maximum_timeout_terminations",
            metrics["termination_reasons"].get("timeout", 0),
            "<=",
            int(gates_config["max_timeout_terminations"]),
        ),
    ]
    gates = [
        {
            "name": name,
            "actual": actual,
            "operator": operator,
            "threshold": threshold,
            "passed": actual >= threshold if operator == ">=" else actual <= threshold,
        }
        for name, actual, operator, threshold in gate_values
    ]
    passed = all(gate["passed"] for gate in gates)
    return {
        "schema": "wheel_loader_evaluation_report_v1",
        "status": "passed" if passed else "failed",
        "task_id": config["task_id"],
        "evaluation_config_sha256": canonical_json_sha256(config),
        "locked_seeds": expected_seeds,
        "evaluated_seeds": report_seeds,
        "policy": {
            "model_type": deployment_report.get("policy_type"),
            "model_sha256": integrity["model_sha256"],
            "dataset_sha256": integrity["dataset_sha256"],
            "task_contract_sha256": integrity.get("task_contract_sha256"),
        },
        "metrics": metrics,
        "gates": gates,
        "failed_gates": [gate["name"] for gate in gates if not gate["passed"]],
    }
