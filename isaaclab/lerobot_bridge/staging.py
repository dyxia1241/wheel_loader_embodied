"""Validation and hashing for the simulator-neutral episode staging format."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .contract import (
    ACTION_NAMES,
    CONTROL_STEPS_PER_SAMPLE,
    DATASET_FPS,
    DEPLOYABLE_STATE_NAMES,
    PRIVILEGED_STATE_DIM,
    STAGING_SCHEMA,
    canonical_json_sha256,
    validate_dataset_contract,
)


ARRAY_SPECS: dict[str, tuple[np.dtype, tuple[int, ...]]] = {
    "observation_state": (np.dtype(np.float32), (len(DEPLOYABLE_STATE_NAMES),)),
    "privileged_state": (np.dtype(np.float32), (PRIVILEGED_STATE_DIM,)),
    "action": (np.dtype(np.float32), (len(ACTION_NAMES),)),
    "sim_timestamp_s": (np.dtype(np.float32), ()),
    "camera_frame": (np.dtype(np.int64), ()),
    "action_repeat": (np.dtype(np.int64), ()),
    "expert_phase": (np.dtype(np.int64), ()),
    "camera_intrinsics": (np.dtype(np.float32), (9,)),
    "camera_pose": (np.dtype(np.float32), (7,)),
    "contained_count": (np.dtype(np.int64), ()),
    "lifted_contained_count": (np.dtype(np.int64), ()),
    "reward": (np.dtype(np.float32), ()),
    "done": (np.dtype(np.bool_), ()),
    "success": (np.dtype(np.bool_), ()),
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tree(path: str | Path) -> tuple[str, int, int]:
    """Hash relative names and content for every regular file below a directory."""
    root = Path(path)
    digest = hashlib.sha256()
    count = 0
    total_bytes = 0
    for item in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        relative = item.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        size = item.stat().st_size
        total_bytes += size
        count += 1
        with item.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest(), count, total_bytes


def load_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def load_staged_episode(root: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load one completed staging episode and enforce every contract boundary."""
    root = Path(root)
    manifest_path = root / "manifest.json"
    arrays_path = root / "episode.npz"
    frames_dir = root / "frames"
    manifest = load_json(manifest_path)
    if manifest.get("schema") != STAGING_SCHEMA or manifest.get("status") != "complete":
        raise ValueError("Staging manifest is not a completed supported episode.")
    validate_dataset_contract(manifest.get("dataset_contract", {}))
    if manifest.get("dataset_contract_sha256") != manifest["dataset_contract"]["sha256"]:
        raise ValueError("Staging manifest is bound to a different dataset contract.")
    task_contract = manifest.get("task_contract", {})
    task_digest = task_contract.get("sha256")
    task_payload = {key: value for key, value in task_contract.items() if key != "sha256"}
    if (
        not isinstance(task_digest, str)
        or canonical_json_sha256(task_payload) != task_digest
        or manifest.get("task_contract_sha256") != task_digest
        or manifest["dataset_contract"].get("task_contract_sha256") != task_digest
    ):
        raise ValueError("Staging task contract SHA-256 does not match its contents.")
    if not arrays_path.is_file() or not frames_dir.is_dir():
        raise ValueError("Staging episode is missing episode.npz or frames/.")
    artifacts = manifest.get("artifacts", {})
    if sha256_file(arrays_path) != artifacts.get("episode_npz", {}).get("sha256"):
        raise ValueError("Staging array digest mismatch.")
    tree_digest, frame_count, frame_bytes = sha256_tree(frames_dir)
    frame_artifact = artifacts.get("frames", {})
    if (
        tree_digest != frame_artifact.get("sha256")
        or frame_count != frame_artifact.get("count")
        or frame_bytes != frame_artifact.get("bytes")
    ):
        raise ValueError("Staging frame digest or size mismatch.")

    with np.load(arrays_path, allow_pickle=False) as archive:
        if set(archive.files) != set(ARRAY_SPECS):
            raise ValueError(
                f"Staging arrays differ from the contract: {sorted(archive.files)}."
            )
        arrays = {key: np.asarray(archive[key]) for key in archive.files}

    samples = int(manifest.get("samples", -1))
    if not 2 <= samples <= 300 or frame_count != samples:
        raise ValueError("Staging sample count is outside the one-episode safety bound.")
    for key, (dtype, trailing_shape) in ARRAY_SPECS.items():
        array = arrays[key]
        if array.dtype != dtype or array.shape != (samples, *trailing_shape):
            raise ValueError(
                f"Array {key} has shape/dtype {array.shape}/{array.dtype}; expected "
                f"{(samples, *trailing_shape)}/{dtype}."
            )
        if np.issubdtype(dtype, np.floating) and not np.isfinite(array).all():
            raise ValueError(f"Array {key} contains non-finite values.")

    if np.any(np.abs(arrays["action"]) > 1.00001):
        raise ValueError("Staged actions leave the normalized [-1, 1] range.")
    if np.any(np.diff(arrays["camera_frame"]) <= 0):
        raise ValueError("Camera frame indices are not strictly increasing.")
    timestamp_delta = np.diff(arrays["sim_timestamp_s"].astype(np.float64))
    if np.any(timestamp_delta <= 0.0):
        raise ValueError("Simulation timestamps are not strictly increasing.")
    expected_period = 1.0 / DATASET_FPS
    if np.max(np.abs(timestamp_delta - expected_period)) > 1.0e-3:
        raise ValueError("Camera timestamps do not satisfy the fixed 15 Hz contract.")
    repeats = arrays["action_repeat"]
    if np.any(repeats[:-1] != CONTROL_STEPS_PER_SAMPLE) or not 1 <= repeats[-1] <= 2:
        raise ValueError("Actions were not held for the contracted control interval.")
    if np.any(arrays["done"][:-1]) or not bool(arrays["done"][-1]):
        raise ValueError("Only the last staged sample may be terminal.")
    if np.any(arrays["success"][:-1]) or not bool(arrays["success"][-1]):
        raise ValueError("The staged demonstration is not successful-only.")

    expected_frames = [frames_dir / f"frame_{index:06d}.png" for index in range(samples)]
    if any(not path.is_file() for path in expected_frames):
        raise ValueError("Staging frame names are not contiguous.")
    for path in expected_frames:
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (320, 240):
                raise ValueError(f"Unexpected staged image contract in {path.name}.")
            image.verify()

    simulated_duration = float(arrays["action_repeat"].sum()) / 30.0
    manifest_duration = float(manifest.get("control_steps", 0)) / 30.0
    if not math.isclose(simulated_duration, manifest_duration, abs_tol=1.0e-6):
        raise ValueError("Staged control-step count does not match action repeats.")
    return manifest, arrays


__all__ = ["ARRAY_SPECS", "load_json", "load_staged_episode", "sha256_file", "sha256_tree"]
