#!/usr/bin/env python3
"""Reload and validate a randomized multi-episode LeRobot dataset without training."""

from __future__ import annotations

import argparse
import hashlib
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
    DATASET_FPS,
    LEROBOT_PIN,
    PILOT_V1_RANGES,
    TASK_PROMPT,
    load_episode_plan,
    load_staged_episode,
    sha256_file,
    sha256_tree,
    validate_episode_video_index,
)
from lerobot_bridge.contract import (  # noqa: E402
    CONVERSION_REPORT_SCHEMA,
    IMAGE_KEY,
    VALIDATION_REPORT_SCHEMA,
    validate_dataset_contract,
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


def as_feature_matrix(array: np.ndarray) -> np.ndarray:
    return array[:, None] if array.ndim == 1 else array


def action_digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--conversion-report", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--expected-episodes", type=int, default=30)
    args = parser.parse_args()
    started = time.perf_counter()
    installed_version = importlib.metadata.version("lerobot")
    if installed_version != LEROBOT_PIN:
        raise RuntimeError(f"Expected lerobot {LEROBOT_PIN}, found {installed_version}.")

    plan_path = args.plan.resolve()
    plan, specs = load_episode_plan(plan_path)
    if plan["count"] != args.expected_episodes:
        raise ValueError(
            f"Expected {args.expected_episodes} episodes, plan contains {plan['count']}."
        )
    staging_root = args.staging_root.resolve()
    staging_dirs = [
        staging_root / f"episode_{index:03d}" for index in range(plan["count"])
    ]
    loaded = [load_staged_episode(path) for path in staging_dirs]
    manifests = [item[0] for item in loaded]
    arrays_by_episode = [item[1] for item in loaded]
    for index, (manifest, spec) in enumerate(zip(manifests, specs, strict=True)):
        if manifest.get("episode_randomization") != spec:
            raise ValueError(f"Staging episode {index} differs from its plan.")

    dataset_dir = args.dataset_dir.resolve()
    conversion = load_json(args.conversion_report)
    if conversion.get("schema") != CONVERSION_REPORT_SCHEMA or conversion.get("status") != "passed":
        raise ValueError("Conversion report did not pass.")
    if Path(conversion["dataset_dir"]).resolve() != dataset_dir:
        raise ValueError("Conversion report points to a different dataset.")
    if conversion.get("randomization_plan_sha256") != plan["sha256"]:
        raise ValueError("Conversion report is bound to a different randomization plan.")
    tree_sha256, file_count, dataset_bytes = sha256_tree(dataset_dir)
    if (
        tree_sha256 != conversion.get("dataset_tree_sha256")
        or file_count != conversion.get("dataset_files")
        or dataset_bytes != conversion.get("dataset_bytes")
    ):
        raise ValueError("LeRobot dataset tree changed after conversion.")

    contract_record = load_json(dataset_dir / "meta" / "wheel_loader_contract.json")
    contract = contract_record["dataset_contract"]
    validate_dataset_contract(contract)
    if contract["sha256"] != manifests[0]["dataset_contract_sha256"]:
        raise ValueError("LeRobot metadata is bound to a different dataset contract.")
    if contract_record.get("randomization_plan") != plan:
        raise ValueError("LeRobot metadata contains a different randomization plan.")
    records = contract_record.get("staging_episodes", [])
    if len(records) != len(manifests):
        raise ValueError("LeRobot metadata has the wrong staging-episode count.")
    for index, (record, staging_dir, spec) in enumerate(
        zip(records, staging_dirs, specs, strict=True)
    ):
        if (
            record.get("episode_index") != index
            or record.get("randomization_sha256") != spec["sha256"]
            or record.get("staging_manifest_sha256")
            != sha256_file(staging_dir / "manifest.json")
        ):
            raise ValueError(f"LeRobot staging binding drifted at episode {index}.")

    dataset = LeRobotDataset(
        repo_id=conversion["repo_id"],
        root=dataset_dir,
        download_videos=False,
        video_backend="pyav",
    )
    sample_counts = [int(manifest["samples"]) for manifest in manifests]
    total_frames = sum(sample_counts)
    if (
        len(dataset) != total_frames
        or dataset.num_episodes != len(manifests)
        or dataset.fps != DATASET_FPS
    ):
        raise ValueError("LeRobot episode/frame/fps metadata is inconsistent.")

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
        "sim.lifted_contained_count": "lifted_contained_count",
        "next.reward": "reward",
        "next.done": "done",
        "next.success": "success",
    }
    max_numeric_error = 0.0
    for dataset_key, staging_key in expected_columns.items():
        actual = as_feature_matrix(column(dataset, dataset_key))
        expected = np.concatenate(
            [as_feature_matrix(arrays[staging_key]) for arrays in arrays_by_episode],
            axis=0,
        )
        if actual.shape != expected.shape:
            raise ValueError(
                f"Column {dataset_key} shape mismatch: {actual.shape} != {expected.shape}."
            )
        if np.issubdtype(expected.dtype, np.floating):
            error = float(
                np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64)))
            )
            max_numeric_error = max(max_numeric_error, error)
            if error > 1.0e-6:
                raise ValueError(f"Column {dataset_key} changed during conversion: {error}.")
        elif not np.array_equal(actual, expected):
            raise ValueError(f"Column {dataset_key} changed during conversion.")

    expected_episode_indices = np.concatenate(
        [np.full(count, index) for index, count in enumerate(sample_counts)]
    )
    expected_frame_indices = np.concatenate([np.arange(count) for count in sample_counts])
    expected_timestamps = np.concatenate(
        [np.arange(count) / DATASET_FPS for count in sample_counts]
    )
    if not np.array_equal(column(dataset, "episode_index").reshape(-1), expected_episode_indices):
        raise ValueError("Standard LeRobot episode indices are inconsistent.")
    if not np.array_equal(column(dataset, "frame_index").reshape(-1), expected_frame_indices):
        raise ValueError("Standard LeRobot frame indices are not per-episode contiguous.")
    if not np.allclose(
        column(dataset, "timestamp").reshape(-1), expected_timestamps, atol=1.0e-6
    ):
        raise ValueError("Standard LeRobot timestamps are not per-episode fixed-rate values.")

    offsets = np.cumsum([0, *sample_counts[:-1]])
    for offset in offsets:
        if dataset[int(offset)]["task"] != TASK_PROMPT:
            raise ValueError("LeRobot task prompt changed during conversion.")
    for index in (0, total_frames - 1):
        image_tensor = dataset[index][IMAGE_KEY]
        if not isinstance(image_tensor, torch.Tensor) or tuple(image_tensor.shape) != (
            3,
            240,
            320,
        ):
            raise ValueError("LeRobot could not decode a boundary policy-camera frame.")

    episode_records = [
        dataset.meta.episodes[index] for index in range(len(manifests))
    ]
    expected_frames_by_file = validate_episode_video_index(
        episode_records,
        sample_counts,
        fps=DATASET_FPS,
        video_key=IMAGE_KEY,
    )
    referenced_videos: dict[tuple[int, int], Path] = {}
    for index, record in enumerate(episode_records):
        file_key = (
            int(record[f"videos/{IMAGE_KEY}/chunk_index"]),
            int(record[f"videos/{IMAGE_KEY}/file_index"]),
        )
        video_path = (
            dataset_dir / dataset.meta.get_video_file_path(index, IMAGE_KEY)
        ).resolve()
        if not video_path.is_relative_to(dataset_dir):
            raise ValueError("LeRobot video metadata points outside the dataset directory.")
        previous = referenced_videos.setdefault(file_key, video_path)
        if previous != video_path:
            raise ValueError("One LeRobot video shard key resolves to multiple paths.")

    video_files = sorted(dataset_dir.glob("videos/**/*.mp4"))
    if set(video_files) != set(referenced_videos.values()):
        raise ValueError("MP4 files do not exactly match the LeRobot episode video index.")
    decoded_total = 0
    for file_key, video_path in sorted(referenced_videos.items()):
        expected_count = expected_frames_by_file[file_key]
        decoded = 0
        decoded_shape: tuple[int, int, int] | None = None
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            if round(float(stream.average_rate)) != DATASET_FPS:
                raise ValueError(f"{video_path.name} has the wrong frame rate.")
            for frame in container.decode(stream):
                decoded_shape = frame.to_ndarray(format="rgb24").shape
                decoded += 1
        if decoded != expected_count or decoded_shape != (240, 320, 3):
            raise ValueError(f"{video_path.name} frame count or shape is inconsistent.")
        decoded_total += decoded

    parameter_coverage: dict[str, dict[str, float | int]] = {}
    for name, (minimum, maximum) in PILOT_V1_RANGES.items():
        values = np.asarray([spec["parameters"][name] for spec in specs], dtype=np.float64)
        if not np.isclose(values.min(), minimum) or not np.isclose(values.max(), maximum):
            raise ValueError(f"Randomization parameter {name} does not cover both bounds.")
        if len(np.unique(values)) < len(specs) - 3:
            raise ValueError(f"Randomization parameter {name} has insufficient diversity.")
        parameter_coverage[name] = {
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "mean": float(values.mean()),
            "unique_values": int(len(np.unique(values))),
        }

    action_digests = {
        action_digest(arrays["action"]) for arrays in arrays_by_episode
    }
    lifted_counts = [int(manifest["max_lifted_contained_count"]) for manifest in manifests]
    peak_gpu = max(
        int(manifest.get("runtime", {}).get("peak_total_gpu_mib", 0))
        for manifest in manifests
    )
    available_memory = [
        float(manifest.get("runtime", {}).get("minimum_available_memory_gib", 0.0))
        for manifest in manifests
    ]
    if any(value <= 0.0 for value in available_memory):
        raise ValueError("A staged episode is missing resource-watchdog measurements.")

    report = {
        "schema": VALIDATION_REPORT_SCHEMA,
        "status": "passed",
        "repo_id": conversion["repo_id"],
        "lerobot_version": installed_version,
        "dataset_dir": str(dataset_dir),
        "dataset_contract_sha256": contract["sha256"],
        "randomization_plan_sha256": plan["sha256"],
        "episodes": len(manifests),
        "split_counts": plan["split_counts"],
        "frames": total_frames,
        "frames_per_episode_min": min(sample_counts),
        "frames_per_episode_max": max(sample_counts),
        "fps": DATASET_FPS,
        "video_files": len(video_files),
        "video_episode_segments": len(episode_records),
        "video_frames_decoded": decoded_total,
        "max_numeric_roundtrip_error": max_numeric_error,
        "deployable_state_dim": len(contract["features"]["observation.state"]["names"]),
        "privileged_state_dim": contract["features"]["sim.privileged_state"]["shape"][0],
        "training_inputs": contract["training_inputs"],
        "privileged_state_excluded_from_training": (
            "sim.privileged_state" not in contract["training_inputs"]
        ),
        "task_prompt": TASK_PROMPT,
        "successful_episodes": sum(bool(manifest["success"]) for manifest in manifests),
        "lifted_contained_count_min": min(lifted_counts),
        "lifted_contained_count_max": max(lifted_counts),
        "unique_randomization_specs": len({spec["sha256"] for spec in specs}),
        "unique_action_trajectories": len(action_digests),
        "parameter_coverage": parameter_coverage,
        "peak_total_gpu_mib": peak_gpu,
        "minimum_available_memory_gib": min(available_memory),
        "hub_upload": False,
        "training_started": False,
        "dataset_tree_sha256": tree_sha256,
        "dataset_bytes": dataset_bytes,
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(args.report, report)
    print("LEROBOT_BATCH_VALIDATION_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
