"""Observable physics and controller checkpoints for serial single-scoop comparisons.

Isaac Lab does not serialize the PhysX contact solver's warm-start caches. A
restore reproduces the exposed poses, velocities, joint limits and controller
buffers without advancing physics; subsequent rollouts can still diverge.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch


_FORMAT = "wheel_loader_single_scoop_snapshot_v1"
_COUNTERS = ("common_step_counter", "_sim_step_counter")


def _cpu_copy(value: torch.Tensor) -> torch.Tensor:
    return value.detach().to(device="cpu", copy=True)


def _compatibility(task: Any) -> dict:
    if task.num_envs != 1:
        raise ValueError("Single-scoop checkpoints require one environment.")
    asset_parts = Path(task.cfg.scene.loader.spawn.usd_path).parts
    if "granular_v5" not in asset_parts:
        raise ValueError("Single-scoop snapshots require a content-addressed granular loader asset.")
    digest = asset_parts[asset_parts.index("granular_v5") + 1]
    return {
        "task_type": type(task).__qualname__,
        "granular_asset_digest": digest,
        "raised_pickup_apron": getattr(task.cfg, "raised_pickup_apron", False),
        "transfer_apron_v1": getattr(task.cfg, "transfer_apron_v1", False),
        "steeper_transfer_apron": getattr(task.cfg, "steeper_transfer_apron", False),
        "gravity_funnel_apron": getattr(task.cfg, "gravity_funnel_apron", False),
        "loader_joints": list(task.loader.joint_names),
        "loader_bodies": list(task.loader.body_names),
        "particle_bodies": list(task.cubes.body_names),
        "env_origins": _cpu_copy(task.scene.env_origins),
    }


def _physics_tensors(task: Any) -> dict[str, torch.Tensor]:
    loader = task.loader.data
    particles = task.cubes.data
    return {
        "root_pose": loader.root_link_pose_w.torch,
        "root_com_velocity": loader.root_com_vel_w.torch,
        "joint_position": loader.joint_pos.torch,
        "joint_velocity": loader.joint_vel.torch,
        "joint_velocity_limit": loader.joint_vel_limits.torch,
        "joint_effort_limit": loader.joint_effort_limits.torch,
        "particle_pose": particles.body_link_pose_w.torch,
        "particle_com_velocity": particles.body_com_vel_w.torch,
    }


def _task_tensors(task: Any) -> dict[str, torch.Tensor]:
    # Includes task-owned FSM latches, episode and action buffers, per-particle
    # masks, per-cycle logs, and derived values. Config and asset objects are
    # intentionally outside this state so arms can choose different policies.
    return {name: value for name, value in vars(task).items() if isinstance(value, torch.Tensor)}


def _copy_metrics(value: Any, device: str | torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=device, copy=True)
    if isinstance(value, dict):
        return {key: _copy_metrics(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_metrics(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_metrics(item, device) for item in value)
    if value is None or type(value) in (bool, int, float, str):
        return value
    raise TypeError(f"Unsupported checkpoint metric value: {type(value).__name__}")


def save_snapshot(task: Any) -> dict:
    """Capture a just-before-action checkpoint as host-side plain data and tensors."""
    device = torch.device(task.device)
    return {
        "format": _FORMAT,
        "compatibility": _compatibility(task),
        "physics": {name: _cpu_copy(value) for name, value in _physics_tensors(task).items()},
        "task_tensors": {name: _cpu_copy(value) for name, value in _task_tensors(task).items()},
        "counters": {name: getattr(task, name) for name in _COUNTERS},
        "extras": _copy_metrics(task.extras, "cpu"),
        "observations": _copy_metrics(task.obs_buf, "cpu"),
        "torch_rng_cpu": torch.get_rng_state(),
        "torch_rng_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _check_snapshot(snapshot: dict) -> None:
    if not isinstance(snapshot, dict) or snapshot.get("format") != _FORMAT:
        raise ValueError("Not a supported wheel-loader single-scoop checkpoint.")


def _check_tensor_layout(
    label: str, expected: dict[str, torch.Tensor], saved: dict[str, torch.Tensor]
) -> None:
    if expected.keys() != saved.keys():
        raise ValueError(f"Snapshot {label} fields do not match the active task.")
    for name, target in expected.items():
        value = saved[name]
        if not isinstance(value, torch.Tensor) or value.shape != target.shape or value.dtype != target.dtype:
            raise ValueError(f"Snapshot {label}.{name} has an incompatible tensor layout.")


def restore_snapshot(task: Any, snapshot: dict) -> None:
    """Restore one arm without stepping time or invoking an episode reset."""
    _check_snapshot(snapshot)
    compatibility = _compatibility(task)
    saved_compatibility = snapshot["compatibility"]
    # Untagged historical fixtures were captured on the pinned 1.8-m loader.
    # A wide-loader run must start fresh, never replay those poses under new
    # collision geometry merely because joint/body names happen to match.
    saved_digest = saved_compatibility.get("granular_asset_digest", "70b8127a81525f74")
    if saved_digest != compatibility["granular_asset_digest"]:
        raise ValueError("Snapshot granular asset differs from the active loader geometry.")
    if saved_compatibility.get("raised_pickup_apron", False) != compatibility["raised_pickup_apron"]:
        raise ValueError("Snapshot pickup apron differs from the active scene.")
    if saved_compatibility.get("transfer_apron_v1", False) != compatibility["transfer_apron_v1"]:
        raise ValueError("Snapshot transfer apron differs from the active scene.")
    if saved_compatibility.get("steeper_transfer_apron", False) != compatibility["steeper_transfer_apron"]:
        raise ValueError("Snapshot slope profile differs from the active scene.")
    if saved_compatibility.get("gravity_funnel_apron", False) != compatibility["gravity_funnel_apron"]:
        raise ValueError("Snapshot gravity funnel differs from the active scene.")
    for name in ("task_type", "loader_joints", "loader_bodies", "particle_bodies"):
        if saved_compatibility[name] != compatibility[name]:
            raise ValueError(f"Snapshot {name} does not match the active task.")
    if not torch.equal(saved_compatibility["env_origins"], compatibility["env_origins"]):
        raise ValueError("Snapshot environment origin does not match the active task.")

    physics = snapshot["physics"]
    buffers = _task_tensors(task)
    _check_tensor_layout("physics", _physics_tensors(task), physics)
    _check_tensor_layout("controller", buffers, snapshot["task_tensors"])
    if not all(torch.isfinite(value).all().item() for value in physics.values()):
        raise ValueError("Snapshot has non-finite physical state.")
    device = torch.device(task.device)
    if (snapshot["torch_rng_cuda"] is None) != (device.type != "cuda"):
        raise ValueError("Snapshot device type does not match the active task.")
    staged_physics = {name: value.to(device, copy=True) for name, value in physics.items()}

    # InteractiveScene.get_state/reset_to omit rigid-object collections in
    # Isaac Lab 3.0. Set the loader and granular collection explicitly, keeping
    # the same link-pose and COM-velocity conventions as the PhysX accessors.
    task.scene.reset()
    task.loader.write_root_link_pose_to_sim_index(root_pose=staged_physics["root_pose"])
    task.loader.write_root_com_velocity_to_sim_index(root_velocity=staged_physics["root_com_velocity"])
    task.loader.write_joint_state_to_sim_index(
        position=staged_physics["joint_position"], velocity=staged_physics["joint_velocity"]
    )
    task.loader.write_joint_velocity_limit_to_sim_index(limits=staged_physics["joint_velocity_limit"])
    task.loader.write_joint_effort_limit_to_sim_index(limits=staged_physics["joint_effort_limit"])
    task.cubes.write_body_link_pose_to_sim_index(body_poses=staged_physics["particle_pose"])
    task.cubes.write_body_com_velocity_to_sim_index(body_velocities=staged_physics["particle_com_velocity"])

    for name, target in buffers.items():
        target.copy_(snapshot["task_tensors"][name])
    for name in _COUNTERS:
        setattr(task, name, snapshot["counters"][name])
    task.extras = _copy_metrics(snapshot["extras"], device)
    task.obs_buf = _copy_metrics(snapshot["observations"], device)
    task._apply_action()
    task.scene.write_data_to_sim()
    task.sim.forward()

    torch.set_rng_state(snapshot["torch_rng_cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(snapshot["torch_rng_cuda"], device)


def write_snapshot(path: str | Path, snapshot: dict) -> None:
    """Atomically save the snapshot next to the paired trial's report."""
    _check_snapshot(snapshot)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        torch.save(snapshot, staging)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def read_snapshot(path: str | Path) -> dict:
    """Read a tensor-only checkpoint into host memory."""
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    _check_snapshot(snapshot)
    return snapshot
