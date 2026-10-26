#!/usr/bin/env python3
"""Reload and validate a one-episode V4.1 LeRobot dataset without training."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import time
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from lerobot_bridge import (  # noqa: E402
    HOPPER_DATASET_FPS,
    HOPPER_TASK_PROMPT,
    load_hopper_staged_episode,
    sha256_file,
    sha256_tree,
    validate_hopper_dataset_contract,
)
from lerobot_bridge.contract import LEROBOT_PIN  # noqa: E402
from lerobot_bridge.hopper_contract import (  # noqa: E402
    HOPPER_CONVERSION_REPORT_SCHEMA,
    HOPPER_IMAGE_KEY,
    HOPPER_VALIDATION_REPORT_SCHEMA,
)
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def column(dataset: LeRobotDataset, key: str) -> np.ndarray:
    return np.asarray(dataset.hf_dataset[key])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--conversion-report", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    installed_version = importlib.metadata.version("lerobot")
    if installed_version != LEROBOT_PIN:
        raise RuntimeError(f"Expected lerobot {LEROBOT_PIN}, found {installed_version}.")

    staging_dir = args.staging_dir.resolve()
    dataset_dir = args.dataset_dir.resolve()
    staging_manifest, staging_arrays = load_hopper_staged_episode(staging_dir)
    conversion = load_json(args.conversion_report)
    if (
        conversion.get("schema") != HOPPER_CONVERSION_REPORT_SCHEMA
        or conversion.get("status") != "passed"
    ):
        raise ValueError("Hopper conversion report did not pass.")
    if Path(conversion["dataset_dir"]).resolve() != dataset_dir:
        raise ValueError("Hopper conversion report points to a different dataset.")
    tree_sha256, file_count, dataset_bytes = sha256_tree(dataset_dir)
    if (
        tree_sha256 != conversion.get("dataset_tree_sha256")
        or file_count != conversion.get("dataset_files")
        or dataset_bytes != conversion.get("dataset_bytes")
    ):
        raise ValueError("Hopper LeRobot dataset changed after conversion.")

    contract_record = load_json(dataset_dir / "meta" / "wheel_loader_contract.json")
    contract = contract_record["dataset_contract"]
    validate_hopper_dataset_contract(contract)
    if contract["sha256"] != staging_manifest["dataset_contract_sha256"]:
        raise ValueError("Hopper metadata is bound to a different dataset contract.")
    if contract_record["staging_manifest_sha256"] != sha256_file(
        staging_dir / "manifest.json"
    ):
        raise ValueError("Hopper metadata is bound to a different staging episode.")

    dataset = LeRobotDataset(
        repo_id=conversion["repo_id"],
        root=dataset_dir,
        download_videos=False,
        video_backend="pyav",
    )
    samples = int(staging_manifest["samples"])
    if (
        len(dataset) != samples
        or dataset.num_episodes != 1
        or dataset.fps != HOPPER_DATASET_FPS
    ):
        raise ValueError("Hopper LeRobot episode/frame/fps metadata is inconsistent.")
    expected_columns = {
        "observation.state": "observation_state",
        "action": "action",
        "sim.privileged_state": "privileged_state",
        "sim.timestamp_s": "sim_timestamp_s",
        "sim.camera_frame": "camera_frame",
        "sim.action_repeat": "action_repeat",
        "sim.expert_phase": "expert_phase",
        "sim.camera_intrinsics": "camera_intrinsics",
        "sim.camera_pose": "camera_pose",
        "sim.contained_count": "contained_count",
        "sim.delivered_count": "delivered_count",
        "sim.hopper_clearance": "hopper_clearance",
        "next.reward": "reward",
        "next.done": "done",
        "next.success": "success",
    }
    max_numeric_error = 0.0
    for dataset_key, staging_key in expected_columns.items():
        actual = column(dataset, dataset_key)
        expected = staging_arrays[staging_key]
        if expected.ndim == 1:
            expected = expected[:, None]
        if actual.ndim == 1 and expected.ndim == 2 and expected.shape[1] == 1:
            actual = actual[:, None]
        if actual.shape != expected.shape:
            raise ValueError(
                f"Hopper column {dataset_key} shape mismatch: "
                f"{actual.shape} != {expected.shape}."
            )
        if np.issubdtype(expected.dtype, np.floating):
            error = float(
                np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64)))
            )
            max_numeric_error = max(max_numeric_error, error)
            if error > 1.0e-6:
                raise ValueError(f"Hopper column {dataset_key} changed: {error}.")
        elif not np.array_equal(actual, expected):
            raise ValueError(f"Hopper column {dataset_key} changed during conversion.")

    timestamps = column(dataset, "timestamp").reshape(-1)
    frame_indices = column(dataset, "frame_index").reshape(-1)
    if not np.allclose(
        timestamps, np.arange(samples) / HOPPER_DATASET_FPS, atol=1.0e-6
    ):
        raise ValueError("Hopper standard timestamps are not fixed-rate 15 Hz.")
    if not np.array_equal(frame_indices, np.arange(samples)):
        raise ValueError("Hopper standard frame indices are not contiguous.")
    if dataset[0]["task"] != HOPPER_TASK_PROMPT:
        raise ValueError("Hopper task prompt changed during conversion.")
    image_tensor = dataset[0][HOPPER_IMAGE_KEY]
    if not isinstance(image_tensor, torch.Tensor) or tuple(image_tensor.shape) != (
        3,
        240,
        320,
    ):
        raise ValueError("LeRobot could not decode the hopper policy-camera video.")

    video_files = sorted(dataset_dir.glob("videos/**/*.mp4"))
    if len(video_files) != 1:
        raise ValueError(f"Expected one hopper MP4, found {len(video_files)}.")
    decoded_frames = 0
    decoded_shape: tuple[int, int, int] | None = None
    with av.open(str(video_files[0])) as container:
        stream = container.streams.video[0]
        if round(float(stream.average_rate)) != HOPPER_DATASET_FPS:
            raise ValueError("Hopper video reports the wrong frame rate.")
        for frame in container.decode(stream):
            decoded_shape = frame.to_ndarray(format="rgb24").shape
            decoded_frames += 1
    if decoded_frames != samples or decoded_shape != (240, 320, 3):
        raise ValueError("Hopper MP4 frame count or shape differs from staging.")

    report = {
        "schema": HOPPER_VALIDATION_REPORT_SCHEMA,
        "status": "passed",
        "repo_id": conversion["repo_id"],
        "lerobot_version": installed_version,
        "dataset_dir": str(dataset_dir),
        "dataset_contract_sha256": contract["sha256"],
        "episodes": 1,
        "frames": samples,
        "fps": HOPPER_DATASET_FPS,
        "video_files": 1,
        "video_frames_decoded": decoded_frames,
        "max_numeric_roundtrip_error": max_numeric_error,
        "deployable_state_dim": contract["features"]["observation.state"]["shape"][0],
        "privileged_state_dim": contract["features"]["sim.privileged_state"]["shape"][0],
        "action_dim": contract["features"]["action"]["shape"][0],
        "action_names": contract["features"]["action"]["names"],
        "training_inputs": contract["training_inputs"],
        "privileged_state_excluded_from_training": (
            "sim.privileged_state" not in contract["training_inputs"]
        ),
        "task_prompt": HOPPER_TASK_PROMPT,
        "success": bool(staging_arrays["success"][-1]),
        "delivered_count": int(staging_arrays["delivered_count"][-1]),
        "minimum_hopper_clearance_m": float(
            np.min(staging_arrays["hopper_clearance"])
        ),
        "hub_upload": False,
        "training_started": False,
        "dataset_tree_sha256": tree_sha256,
        "dataset_bytes": dataset_bytes,
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(args.report, report)
    print("HOPPER_LEROBOT_VALIDATION_PASS " + json.dumps(report, ensure_ascii=False))

if __name__ == "__main__":
    main()
