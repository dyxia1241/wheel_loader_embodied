"""Validated configuration contracts for training, deployment, and evaluation."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


TRAINING_CONFIG_SCHEMA = "wheel_loader_training_config_v1"
DEPLOYMENT_CONFIG_SCHEMA = "wheel_loader_deployment_config_v1"
EVALUATION_CONFIG_SCHEMA = "wheel_loader_evaluation_config_v1"


def canonical_json_sha256(value: dict[str, Any]) -> str:
    """Hash a JSON object independent of whitespace and key ordering."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_config(path: str | Path, expected_schema: str) -> dict[str, Any]:
    """Load and validate one of the closed-loop configuration schemas."""
    path = Path(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    if value.get("schema") != expected_schema:
        raise ValueError(
            f"Configuration schema mismatch: {value.get('schema')} != {expected_schema}."
        )
    if expected_schema == TRAINING_CONFIG_SCHEMA:
        validate_training_config(value)
    elif expected_schema == DEPLOYMENT_CONFIG_SCHEMA:
        validate_deployment_config(value)
    elif expected_schema == EVALUATION_CONFIG_SCHEMA:
        validate_evaluation_config(value)
    else:
        raise ValueError(f"Unsupported configuration schema: {expected_schema}.")
    return value


def _require_mapping(value: dict[str, Any], key: str) -> dict[str, Any]:
    child = value.get(key)
    if not isinstance(child, dict):
        raise ValueError(f"Configuration field {key} must be an object.")
    return child


def _require_positive_number(value: Any, field: str, *, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Configuration field {field} must be numeric.")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"Configuration field {field} must be finite and positive.")
    if maximum is not None and result > maximum:
        raise ValueError(f"Configuration field {field} must be <= {maximum}.")
    return result


def _require_nonnegative_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Configuration field {field} must be numeric.")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"Configuration field {field} must be finite and non-negative.")
    return result


def _require_positive_int(value: Any, field: str, *, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Configuration field {field} must be a positive integer.")
    if maximum is not None and value > maximum:
        raise ValueError(f"Configuration field {field} must be <= {maximum}.")
    return value


def _require_nonempty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Configuration field {field} must be a non-empty string.")
    return value


def validate_training_config(config: dict[str, Any]) -> None:
    """Validate a resource-bounded, episode-split training plan configuration."""
    _require_nonempty_string(config.get("run_name"), "run_name")
    _require_nonempty_string(config.get("task_id"), "task_id")
    _require_nonempty_string(config.get("dataset_schema"), "dataset_schema")

    model = _require_mapping(config, "model")
    _require_nonempty_string(model.get("family"), "model.family")
    observation_keys = model.get("observation_keys")
    if not isinstance(observation_keys, list) or not observation_keys:
        raise ValueError("Configuration field model.observation_keys must be a non-empty list.")
    if any(not isinstance(key, str) or not key for key in observation_keys):
        raise ValueError("Every model.observation_keys entry must be a non-empty string.")
    _require_nonempty_string(model.get("action_key"), "model.action_key")
    parameters = _require_mapping(model, "parameters")
    if model["family"] == "rbf_ridge_bc_smoke":
        _require_positive_number(parameters.get("ridge"), "model.parameters.ridge", maximum=1.0)
        rbf_centers = _require_positive_int(
            parameters.get("rbf_centers"), "model.parameters.rbf_centers", maximum=4096
        )
        if rbf_centers < 2:
            raise ValueError("Configuration field model.parameters.rbf_centers must be >= 2.")

    split = _require_mapping(config, "split")
    if isinstance(split.get("seed"), bool) or not isinstance(split.get("seed"), int):
        raise ValueError("Configuration field split.seed must be an integer.")
    validation_fraction = _require_nonnegative_number(
        split.get("validation_fraction"), "split.validation_fraction"
    )
    test_fraction = _require_nonnegative_number(split.get("test_fraction"), "split.test_fraction")
    if validation_fraction >= 1.0 or test_fraction >= 1.0:
        raise ValueError("Validation and test fractions must each be below 1.")
    if validation_fraction + test_fraction >= 1.0:
        raise ValueError("Validation and test fractions must leave a non-empty training fraction.")

    limits = _require_mapping(config, "limits")
    _require_positive_int(limits.get("max_episodes"), "limits.max_episodes")
    _require_positive_int(limits.get("max_samples"), "limits.max_samples")
    _require_positive_int(limits.get("max_dataset_bytes"), "limits.max_dataset_bytes")
    _require_positive_int(limits.get("max_epochs"), "limits.max_epochs")

    runtime = _require_mapping(config, "runtime")
    if runtime.get("device") not in {"cpu", "cuda"}:
        raise ValueError("Configuration field runtime.device must be cpu or cuda.")
    if runtime.get("precision") not in {"float32", "float16", "bfloat16"}:
        raise ValueError("Unsupported runtime.precision.")
    _require_positive_int(runtime.get("num_workers"), "runtime.num_workers", maximum=64)
    _require_positive_int(
        runtime.get("max_gpu_memory_mib"), "runtime.max_gpu_memory_mib", maximum=24576
    )
    _require_positive_int(runtime.get("min_free_memory_gib"), "runtime.min_free_memory_gib")

    execution = _require_mapping(config, "execution")
    if execution.get("require_explicit_execute") is not True:
        raise ValueError("Configuration requires execution.require_explicit_execute=true.")


def validate_deployment_config(config: dict[str, Any]) -> None:
    """Validate simulator deployment constraints without starting a simulator."""
    _require_nonempty_string(config.get("task_id"), "task_id")
    _require_positive_int(config.get("observation_dim"), "observation_dim")
    _require_positive_int(config.get("action_dim"), "action_dim")
    _require_positive_number(config.get("control_dt"), "control_dt", maximum=1.0)

    runtime = _require_mapping(config, "runtime")
    if runtime.get("headless") is not True:
        raise ValueError("This deployment profile requires runtime.headless=true.")
    if runtime.get("cameras_enabled") is not False:
        raise ValueError("This deployment profile requires runtime.cameras_enabled=false.")
    if runtime.get("device") not in {"cpu", "cuda:0"}:
        raise ValueError("Unsupported deployment runtime.device.")
    _require_positive_int(runtime.get("num_envs"), "runtime.num_envs", maximum=8)

    safety = _require_mapping(config, "safety")
    _require_positive_number(safety.get("max_action_delta"), "safety.max_action_delta", maximum=2.0)
    _require_positive_number(
        safety.get("inference_timeout_ms"), "safety.inference_timeout_ms", maximum=1000.0
    )
    _require_nonnegative_number(safety.get("max_fallback_rate"), "safety.max_fallback_rate")
    if float(safety["max_fallback_rate"]) > 1.0:
        raise ValueError("Configuration field safety.max_fallback_rate must be <= 1.")
    if safety.get("failure_action") not in {"hold_last", "manifest_safe_action"}:
        raise ValueError("Unsupported safety.failure_action.")

    resources = _require_mapping(config, "resources")
    _require_positive_int(resources.get("minimum_free_gpu_mib"), "resources.minimum_free_gpu_mib")
    _require_positive_int(
        resources.get("maximum_total_gpu_mib"), "resources.maximum_total_gpu_mib", maximum=24576
    )
    _require_positive_int(resources.get("minimum_free_system_memory_gib"), "resources.minimum_free_system_memory_gib")


def validate_evaluation_config(config: dict[str, Any]) -> None:
    """Validate a locked evaluation suite and its acceptance gates."""
    _require_nonempty_string(config.get("task_id"), "task_id")
    seeds = config.get("locked_seeds")
    if not isinstance(seeds, list) or not seeds or any(
        isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds
    ):
        raise ValueError("Configuration field locked_seeds must be a non-empty integer list.")
    if len(seeds) != len(set(seeds)):
        raise ValueError("Evaluation locked_seeds must be unique.")
    if len(seeds) > 10000:
        raise ValueError("Evaluation locked_seeds is unexpectedly large.")
    if not isinstance(config.get("require_exact_seed_set"), bool):
        raise ValueError("Configuration field require_exact_seed_set must be boolean.")

    gates = _require_mapping(config, "gates")
    _require_positive_int(gates.get("min_episodes"), "gates.min_episodes")
    for key in ("min_success_rate", "min_mean_contained_fraction"):
        value = _require_nonnegative_number(gates.get(key), f"gates.{key}")
        if value > 1.0:
            raise ValueError(f"Configuration field gates.{key} must be <= 1.")
    max_fallback_rate = _require_nonnegative_number(
        gates.get("max_fallback_rate"), "gates.max_fallback_rate"
    )
    if max_fallback_rate > 1.0:
        raise ValueError("Configuration field gates.max_fallback_rate must be <= 1.")
    _require_positive_number(gates.get("max_latency_p95_ms"), "gates.max_latency_p95_ms")
    _require_positive_number(
        gates.get("max_action_delta_l2"), "gates.max_action_delta_l2", maximum=4.0
    )
    _require_nonnegative_number(
        gates.get("min_mean_peak_object_height"), "gates.min_mean_peak_object_height"
    )
    for key in (
        "max_invalid_state_terminations",
        "max_out_of_bounds_terminations",
        "max_timeout_terminations",
    ):
        value = gates.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Configuration field gates.{key} must be a non-negative integer.")
