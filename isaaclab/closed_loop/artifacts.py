"""Integrity checks shared by training and deployment entry points."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any


SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a file without loading it all into memory."""
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: str | Path) -> dict[str, Any]:
    """Read a JSON object and reject non-object roots."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def validate_policy_artifacts(
    manifest: dict[str, Any],
    model_path: str | Path,
    *,
    dataset_path: str | Path | None = None,
    expected_task_id: str | None = None,
    expected_observation_dim: int | None = None,
    expected_action_dim: int | None = None,
    expected_control_dt: float | None = None,
) -> dict[str, str | bool]:
    """Validate a policy manifest and the files it binds together."""
    required = {
        "schema",
        "model_type",
        "task_id",
        "observation_dim",
        "action_dim",
        "control_dt",
        "dataset_sha256",
        "model_sha256",
        "safe_action",
        "max_action_delta",
        "inference_timeout_ms",
    }
    missing = sorted(required - manifest.keys())
    if missing:
        raise ValueError(f"Policy manifest is missing fields: {missing}.")
    if manifest["schema"] != "wheel_loader_policy_manifest_v2":
        raise ValueError(f"Unsupported policy manifest schema: {manifest['schema']}.")
    for field in ("model_type", "task_id"):
        if not isinstance(manifest[field], str) or not manifest[field]:
            raise ValueError(f"Manifest field {field} must be a non-empty string.")
    for field in ("observation_dim", "action_dim"):
        if isinstance(manifest[field], bool) or not isinstance(manifest[field], int):
            raise ValueError(f"Manifest field {field} must be an integer.")
        if manifest[field] <= 0:
            raise ValueError(f"Manifest field {field} must be positive.")
    control_dt = float(manifest["control_dt"])
    if not math.isfinite(control_dt) or control_dt <= 0.0:
        raise ValueError("Manifest control_dt must be finite and positive.")
    for field in ("dataset_sha256", "model_sha256"):
        if not isinstance(manifest[field], str) or not SHA256_PATTERN.fullmatch(manifest[field]):
            raise ValueError(f"Manifest field {field} is not a lowercase SHA-256 digest.")

    model_path = Path(model_path)
    if not model_path.is_file():
        raise ValueError(f"Model artifact is not a regular file: {model_path}.")
    model_digest = sha256_file(model_path)
    if model_digest != manifest["model_sha256"]:
        raise ValueError("Model SHA-256 does not match the policy manifest.")

    dataset_verified = False
    dataset_digest = ""
    if dataset_path is not None:
        if not Path(dataset_path).is_file():
            raise ValueError(f"Dataset artifact is not a regular file: {dataset_path}.")
        dataset_digest = sha256_file(dataset_path)
        if dataset_digest != manifest["dataset_sha256"]:
            raise ValueError("Dataset SHA-256 does not match the policy manifest.")
        dataset_verified = True

        task_contract_sha256 = manifest.get("task_contract_sha256")
        if task_contract_sha256 is not None:
            if (
                not isinstance(task_contract_sha256, str)
                or not SHA256_PATTERN.fullmatch(task_contract_sha256)
            ):
                raise ValueError("Manifest task_contract_sha256 is not a lowercase SHA-256 digest.")
            try:
                import h5py

                with h5py.File(dataset_path, "r") as dataset:
                    env_args = json.loads(dataset["data"].attrs["env_args"])
            except (KeyError, OSError, TypeError, json.JSONDecodeError) as error:
                raise ValueError("Dataset does not expose readable task contract metadata.") from error
            if env_args.get("task_contract_sha256") != task_contract_sha256:
                raise ValueError("Dataset task contract SHA-256 does not match the policy manifest.")

    if expected_task_id is not None and manifest["task_id"] != expected_task_id:
        raise ValueError(f"Policy task mismatch: {manifest['task_id']} != {expected_task_id}.")
    if expected_observation_dim is not None and int(manifest["observation_dim"]) != expected_observation_dim:
        raise ValueError("Policy observation dimension does not match the environment.")
    if expected_action_dim is not None and int(manifest["action_dim"]) != expected_action_dim:
        raise ValueError("Policy action dimension does not match the environment.")
    if expected_control_dt is not None and abs(float(manifest["control_dt"]) - expected_control_dt) > 1.0e-9:
        raise ValueError("Policy control period does not match the environment.")

    safe_action = manifest["safe_action"]
    if not isinstance(safe_action, list) or len(safe_action) != int(manifest["action_dim"]):
        raise ValueError("Manifest safe_action has an invalid shape.")
    if any(not -1.0 <= float(value) <= 1.0 for value in safe_action):
        raise ValueError("Manifest safe_action must remain inside [-1, 1].")
    if not 0.0 < float(manifest["max_action_delta"]) <= 2.0:
        raise ValueError("Manifest max_action_delta must be in (0, 2].")
    if not 0.0 < float(manifest["inference_timeout_ms"]) <= 1000.0:
        raise ValueError("Manifest inference_timeout_ms must be in (0, 1000].")

    return {
        "model_verified": True,
        "dataset_verified": dataset_verified,
        "task_contract_verified": (
            dataset_verified and manifest.get("task_contract_sha256") is not None
        ),
        "task_contract_sha256": manifest.get("task_contract_sha256"),
        "model_sha256": model_digest,
        "dataset_sha256": dataset_digest,
    }
