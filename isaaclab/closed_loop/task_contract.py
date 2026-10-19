"""Stable task contract shared by collection, replay, and evaluation."""

from __future__ import annotations

from typing import Any

from .config import canonical_json_sha256


TASK_CONTRACT_SCHEMA = "wheel_loader_task_contract_v1"


def build_task_contract(task_id: str, cfg: Any, robot_usd_sha256: str) -> dict[str, Any]:
    """Build the behavior-affecting contract for the registered scoop task."""
    contract = {
        "schema": TASK_CONTRACT_SCHEMA,
        "task_id": task_id,
        "robot_usd_sha256": robot_usd_sha256,
        "observation_dim": int(cfg.observation_space),
        "action_dim": int(cfg.action_space),
        "physics_dt": float(cfg.sim.dt),
        "decimation": int(cfg.decimation),
        "control_dt": float(cfg.sim.dt * cfg.decimation),
        "episode_length_s": float(cfg.episode_length_s),
        "boom_target_range": [float(value) for value in cfg.boom_target_range],
        "bucket_target_range": [float(value) for value in cfg.bucket_target_range],
        "object_xy_jitter": float(cfg.object_xy_jitter),
        "success_height": float(cfg.success_height),
        "success_hold_s": float(cfg.success_hold_s),
        "bucket_local_x_range": [float(value) for value in cfg.bucket_local_x_range],
        "bucket_local_abs_y_max": float(cfg.bucket_local_abs_y_max),
        "bucket_local_z_range": [float(value) for value in cfg.bucket_local_z_range],
        "loader_initial_position": [float(value) for value in cfg.scene.loader.init_state.pos],
        "loader_initial_joint_positions": {
            str(key): float(value)
            for key, value in sorted(cfg.scene.loader.init_state.joint_pos.items())
        },
        "block_initial_position": [float(value) for value in cfg.scene.block.init_state.pos],
        "sphere_initial_position": [float(value) for value in cfg.scene.sphere.init_state.pos],
    }
    contract["sha256"] = canonical_json_sha256(contract)
    return contract


def verify_task_contract(contract: dict[str, Any]) -> str:
    """Return the contract digest after checking its embedded hash."""
    if contract.get("schema") != TASK_CONTRACT_SCHEMA:
        raise ValueError(f"Unsupported task contract schema: {contract.get('schema')}.")
    embedded = contract.get("sha256")
    if not isinstance(embedded, str) or len(embedded) != 64:
        raise ValueError("Task contract is missing a valid SHA-256 digest.")
    payload = {key: value for key, value in contract.items() if key != "sha256"}
    actual = canonical_json_sha256(payload)
    if actual != embedded:
        raise ValueError("Task contract SHA-256 does not match its contents.")
    return actual
