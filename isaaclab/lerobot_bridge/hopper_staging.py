"""Validation for simulator-neutral V4.1 hopper demonstration episodes."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .contract import canonical_json_sha256
from .hopper_contract import (
    HOPPER_ACTION_NAMES,
    HOPPER_CONTROL_HZ,
    HOPPER_CONTROL_STEPS_PER_SAMPLE,
    HOPPER_DATASET_FPS,
    HOPPER_DEPLOYABLE_STATE_NAMES,
    HOPPER_CAMERA_HEIGHT,
    HOPPER_CAMERA_WIDTH,
    HOPPER_MAX_EPISODE_SAMPLES,
    HOPPER_PRIVILEGED_STATE_DIM,
    HOPPER_CONTROL_SOURCES,
    HOPPER_RECOVERY_STAGING_SCHEMA,
    HOPPER_STAGING_SCHEMA,
    validate_hopper_dataset_contract,
)
from .hopper_randomization import (
    hopper_profile_contract,
    validate_hopper_episode_randomization,
)
from .staging import load_json, sha256_file, sha256_tree


HOPPER_ARRAY_SPECS: dict[str, tuple[np.dtype, tuple[int, ...]]] = {
    "observation_state": (
        np.dtype(np.float32),
        (len(HOPPER_DEPLOYABLE_STATE_NAMES),),
    ),
    "privileged_state": (np.dtype(np.float32), (HOPPER_PRIVILEGED_STATE_DIM,)),
    "action": (np.dtype(np.float32), (len(HOPPER_ACTION_NAMES),)),
    "sim_timestamp_s": (np.dtype(np.float32), ()),
    "camera_frame": (np.dtype(np.int64), ()),
    "action_repeat": (np.dtype(np.int64), ()),
    "expert_phase": (np.dtype(np.int64), ()),
    "camera_intrinsics": (np.dtype(np.float32), (9,)),
    "camera_pose": (np.dtype(np.float32), (7,)),
    "contained_count": (np.dtype(np.int64), ()),
    "delivered_count": (np.dtype(np.int64), ()),
    "hopper_clearance": (np.dtype(np.float32), ()),
    "reward": (np.dtype(np.float32), ()),
    "done": (np.dtype(np.bool_), ()),
    "success": (np.dtype(np.bool_), ()),
}

HOPPER_RECOVERY_ARRAY_SPECS = HOPPER_ARRAY_SPECS | {
    "control_source": (np.dtype(np.int64), ()),
    "policy_action": (np.dtype(np.float32), (len(HOPPER_ACTION_NAMES),)),
    "teacher_intervention": (np.dtype(np.bool_), ()),
    "shield_active": (np.dtype(np.bool_), ()),
    "shield_wheel_scale": (np.dtype(np.float32), ()),
}


def load_hopper_staged_episode(
    root: str | Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    root = Path(root)
    manifest_path = root / "manifest.json"
    arrays_path = root / "episode.npz"
    frames_dir = root / "frames"
    manifest = load_json(manifest_path)
    schema = manifest.get("schema")
    if schema not in {HOPPER_STAGING_SCHEMA, HOPPER_RECOVERY_STAGING_SCHEMA} or (
        manifest.get("status") != "complete"
    ):
        raise ValueError("Hopper staging manifest is not a completed V4.1 episode.")
    array_specs = (
        HOPPER_RECOVERY_ARRAY_SPECS
        if schema == HOPPER_RECOVERY_STAGING_SCHEMA
        else HOPPER_ARRAY_SPECS
    )
    validate_hopper_dataset_contract(manifest.get("dataset_contract", {}))
    if manifest.get("dataset_contract_sha256") != manifest["dataset_contract"]["sha256"]:
        raise ValueError("Hopper staging is bound to a different dataset contract.")
    task_contract = manifest.get("task_contract", {})
    task_digest = task_contract.get("sha256")
    task_payload = {key: value for key, value in task_contract.items() if key != "sha256"}
    if (
        not isinstance(task_digest, str)
        or canonical_json_sha256(task_payload) != task_digest
        or manifest.get("task_contract_sha256") != task_digest
        or manifest["dataset_contract"].get("task_contract_sha256") != task_digest
    ):
        raise ValueError("Hopper staging task contract SHA-256 is inconsistent.")
    episode_spec = manifest.get("episode_randomization")
    if episode_spec is not None:
        validate_hopper_episode_randomization(episode_spec)
        if (
            int(manifest.get("seed", -1)) != episode_spec["seed"]
            or task_contract.get("randomization_profile")
            != hopper_profile_contract(episode_spec["profile"])
        ):
            raise ValueError("Hopper staging randomization binding is inconsistent.")
    if not arrays_path.is_file() or not frames_dir.is_dir():
        raise ValueError("Hopper staging is missing episode.npz or frames/.")
    artifacts = manifest.get("artifacts", {})
    if sha256_file(arrays_path) != artifacts.get("episode_npz", {}).get("sha256"):
        raise ValueError("Hopper staging array digest mismatch.")
    tree_digest, frame_count, frame_bytes = sha256_tree(frames_dir)
    frame_artifact = artifacts.get("frames", {})
    if (
        tree_digest != frame_artifact.get("sha256")
        or frame_count != frame_artifact.get("count")
        or frame_bytes != frame_artifact.get("bytes")
    ):
        raise ValueError("Hopper frame digest or size mismatch.")

    with np.load(arrays_path, allow_pickle=False) as archive:
        if set(archive.files) != set(array_specs):
            raise ValueError("Hopper staging arrays differ from the V4.1 contract.")
        arrays = {key: np.asarray(archive[key]) for key in archive.files}

    samples = int(manifest.get("samples", -1))
    if not 2 <= samples <= HOPPER_MAX_EPISODE_SAMPLES or frame_count != samples:
        raise ValueError("Hopper sample count is outside the one-episode bound.")
    for key, (dtype, trailing_shape) in array_specs.items():
        array = arrays[key]
        expected_shape = (samples, *trailing_shape)
        if array.dtype != dtype or array.shape != expected_shape:
            raise ValueError(
                f"Hopper array {key} has {array.shape}/{array.dtype}; expected "
                f"{expected_shape}/{dtype}."
            )
        if np.issubdtype(dtype, np.floating) and not np.isfinite(array).all():
            raise ValueError(f"Hopper array {key} contains non-finite values.")

    if np.any(np.abs(arrays["action"]) > 1.00001):
        raise ValueError("Hopper actions leave the normalized [-1, 1] range.")
    if np.any(np.diff(arrays["camera_frame"]) <= 0):
        raise ValueError("Hopper camera frame indices are not strictly increasing.")
    timestamp_delta = np.diff(arrays["sim_timestamp_s"].astype(np.float64))
    if np.any(timestamp_delta <= 0.0):
        raise ValueError("Hopper simulation timestamps are not strictly increasing.")
    expected_period = 1.0 / HOPPER_DATASET_FPS
    if np.max(np.abs(timestamp_delta - expected_period)) > 1.0e-3:
        raise ValueError("Hopper camera timestamps do not satisfy 15 Hz.")
    repeats = arrays["action_repeat"]
    if (
        np.any(repeats[:-1] != HOPPER_CONTROL_STEPS_PER_SAMPLE)
        or not 1 <= repeats[-1] <= HOPPER_CONTROL_STEPS_PER_SAMPLE
    ):
        raise ValueError("Hopper actions were not held for the contracted interval.")
    if np.any(arrays["done"][:-1]) or not bool(arrays["done"][-1]):
        raise ValueError("Only the last hopper sample may be terminal.")
    if np.any(arrays["success"][:-1]) or not bool(arrays["success"][-1]):
        raise ValueError("The hopper demonstration is not successful-only.")
    if int(arrays["delivered_count"][-1]) < 2:
        raise ValueError("The hopper demonstration delivered fewer than two cubes.")
    if float(np.min(arrays["hopper_clearance"])) < 0.30:
        raise ValueError("The hopper demonstration violates chassis clearance.")
    if schema == HOPPER_RECOVERY_STAGING_SCHEMA:
        source = arrays["control_source"]
        intervention = arrays["teacher_intervention"]
        if not np.isin(source, tuple(HOPPER_CONTROL_SOURCES)).all():
            raise ValueError("Hopper recovery contains an unknown control source.")
        if not intervention.any() or intervention.all():
            raise ValueError("Hopper recovery must contain policy and teacher rows.")
        first_teacher = int(np.flatnonzero(intervention)[0])
        if not intervention[first_teacher:].all():
            raise ValueError("Hopper recovery teacher takeover must be irreversible.")
        if np.any(intervention != np.isin(source, (3, 4))):
            raise ValueError("Hopper recovery source disagrees with teacher takeover.")
        if np.any(np.abs(arrays["policy_action"]) > 1.00001):
            raise ValueError("Hopper recovery policy actions leave [-1, 1].")
        if np.any(
            (arrays["shield_wheel_scale"] < 0.0)
            | (arrays["shield_wheel_scale"] > 1.0)
        ):
            raise ValueError("Hopper recovery shield scale leaves [0, 1].")
        if manifest.get("takeover_sample") != first_teacher:
            raise ValueError("Hopper recovery takeover sample is inconsistent.")

    expected_frames = [frames_dir / f"frame_{index:06d}.png" for index in range(samples)]
    if any(not path.is_file() for path in expected_frames):
        raise ValueError("Hopper staging frame names are not contiguous.")
    for path in expected_frames:
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (
                HOPPER_CAMERA_WIDTH,
                HOPPER_CAMERA_HEIGHT,
            ):
                raise ValueError(f"Unexpected hopper image contract in {path.name}.")
            image.verify()

    simulated_duration = float(repeats.sum()) / HOPPER_CONTROL_HZ
    manifest_duration = float(manifest.get("control_steps", 0)) / HOPPER_CONTROL_HZ
    if not math.isclose(simulated_duration, manifest_duration, abs_tol=1.0e-6):
        raise ValueError("Hopper control-step count does not match action repeats.")
    return manifest, arrays


__all__ = [
    "HOPPER_ARRAY_SPECS",
    "HOPPER_RECOVERY_ARRAY_SPECS",
    "load_hopper_staged_episode",
]
