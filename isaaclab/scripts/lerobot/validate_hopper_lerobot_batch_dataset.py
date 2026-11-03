#!/usr/bin/env python3
"""Validate a randomized hopper LeRobot batch dataset without training."""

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
    HOPPER_ACTION_NAMES,
    HOPPER_DATASET_FPS,
    HOPPER_FORMAL_PLAN_SCHEMA,
    HOPPER_TASK_PROMPT,
    hopper_plan_staging_dirname,
    load_hopper_collection_plan,
    load_hopper_staged_episode,
    sha256_file,
    sha256_tree,
    validate_episode_video_index,
    validate_hopper_dataset_contract,
)
from lerobot_bridge.contract import LEROBOT_PIN  # noqa: E402
from lerobot_bridge.hopper_contract import (  # noqa: E402
    HOPPER_CANARY_CONVERSION_REPORT_SCHEMA,
    HOPPER_CANARY_VALIDATION_REPORT_SCHEMA,
    HOPPER_FORMAL_CONVERSION_REPORT_SCHEMA,
    HOPPER_FORMAL_VALIDATION_REPORT_SCHEMA,
    HOPPER_IMAGE_KEY,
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


def feature_matrix(array: np.ndarray) -> np.ndarray:
    return array[:, None] if array.ndim == 1 else array


def array_digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--conversion-report", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    installed_version = importlib.metadata.version("lerobot")
    if installed_version != LEROBOT_PIN:
        raise RuntimeError(f"Expected lerobot {LEROBOT_PIN}, found {installed_version}.")

    plan_path = args.plan.resolve()
    plan, specs = load_hopper_collection_plan(plan_path)
    episode_count = int(plan["count"])
    formal = plan["schema"] == HOPPER_FORMAL_PLAN_SCHEMA
    expected_conversion_schema = (
        HOPPER_FORMAL_CONVERSION_REPORT_SCHEMA
        if formal
        else HOPPER_CANARY_CONVERSION_REPORT_SCHEMA
    )
    validation_schema = (
        HOPPER_FORMAL_VALIDATION_REPORT_SCHEMA
        if formal
        else HOPPER_CANARY_VALIDATION_REPORT_SCHEMA
    )
    staging_root = args.staging_root.resolve()
    staging_dirs = [
        staging_root / hopper_plan_staging_dirname(plan, index)
        for index in range(plan["count"])
    ]
    loaded = [load_hopper_staged_episode(path) for path in staging_dirs]
    manifests = [item[0] for item in loaded]
    arrays_by_episode = [item[1] for item in loaded]
    for index, (manifest, spec) in enumerate(zip(manifests, specs, strict=True)):
        if manifest.get("episode_randomization") != spec:
            raise ValueError(f"Hopper staging episode {index} differs from its plan.")

    dataset_dir = args.dataset_dir.resolve()
    conversion = load_json(args.conversion_report)
    if (
        conversion.get("schema") != expected_conversion_schema
        or conversion.get("status") != "passed"
    ):
        raise ValueError("Hopper batch conversion report did not pass.")
    if Path(conversion["dataset_dir"]).resolve() != dataset_dir:
        raise ValueError("Hopper conversion report points to a different dataset.")
    if conversion.get("randomization_plan_sha256") != plan["sha256"]:
        raise ValueError("Hopper conversion report has a different collection plan.")
    if formal and conversion.get("split_counts") != plan["split_counts"]:
        raise ValueError("Hopper conversion report has different split counts.")
    if not formal and conversion.get("split_counts") not in (
        None,
        plan["split_counts"],
    ):
        raise ValueError("Hopper conversion report has different split counts.")
    tree_sha256, file_count, dataset_bytes = sha256_tree(dataset_dir)
    if (
        tree_sha256 != conversion.get("dataset_tree_sha256")
        or file_count != conversion.get("dataset_files")
        or dataset_bytes != conversion.get("dataset_bytes")
    ):
        raise ValueError("Hopper LeRobot dataset changed after conversion.")

    contract_record = load_json(dataset_dir / "meta" / "wheel_loader_contract.json")
    expected_metadata_schema = (
        "wheel_loader_hopper_lerobot_formal_metadata_v1"
        if formal
        else "wheel_loader_hopper_lerobot_canary_metadata_v1"
    )
    if contract_record.get("schema") != expected_metadata_schema:
        raise ValueError("Hopper metadata schema differs from its plan.")
    contract = contract_record["dataset_contract"]
    validate_hopper_dataset_contract(contract)
    if contract["sha256"] != manifests[0]["dataset_contract_sha256"]:
        raise ValueError("Hopper metadata has a different dataset contract.")
    if contract_record.get("randomization_plan") != plan:
        raise ValueError("Hopper metadata has a different randomization plan.")
    records = contract_record.get("staging_episodes", [])
    if len(records) != episode_count:
        raise ValueError("Hopper metadata has the wrong staging count.")
    for index, (record, staging_dir, spec) in enumerate(
        zip(records, staging_dirs, specs, strict=True)
    ):
        if (
            record.get("episode_index") != index
            or (formal and record.get("split") != spec["split"])
            or (
                not formal
                and record.get("split") not in (None, spec["split"])
            )
            or record.get("randomization_sha256") != spec["sha256"]
            or record.get("staging_manifest_sha256")
            != sha256_file(staging_dir / "manifest.json")
        ):
            raise ValueError(f"Hopper staging binding drifted at episode {index}.")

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
        or dataset.num_episodes != episode_count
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
        actual = feature_matrix(column(dataset, dataset_key))
        expected = np.concatenate(
            [feature_matrix(arrays[staging_key]) for arrays in arrays_by_episode],
            axis=0,
        )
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

    expected_episode_indices = np.concatenate(
        [np.full(count, index) for index, count in enumerate(sample_counts)]
    )
    expected_frame_indices = np.concatenate([np.arange(count) for count in sample_counts])
    expected_timestamps = np.concatenate(
        [np.arange(count) / HOPPER_DATASET_FPS for count in sample_counts]
    )
    if not np.array_equal(
        column(dataset, "episode_index").reshape(-1), expected_episode_indices
    ):
        raise ValueError("Hopper episode indices are inconsistent.")
    if not np.array_equal(
        column(dataset, "frame_index").reshape(-1), expected_frame_indices
    ):
        raise ValueError("Hopper frame indices are not per-episode contiguous.")
    if not np.allclose(
        column(dataset, "timestamp").reshape(-1), expected_timestamps, atol=1.0e-6
    ):
        raise ValueError("Hopper timestamps are not per-episode fixed-rate values.")

    offsets = np.cumsum([0, *sample_counts[:-1]])
    for offset in offsets:
        row = dataset[int(offset)]
        if row["task"] != HOPPER_TASK_PROMPT:
            raise ValueError("Hopper task prompt changed during conversion.")
        image_tensor = row[HOPPER_IMAGE_KEY]
        if not isinstance(image_tensor, torch.Tensor) or tuple(image_tensor.shape) != (
            3,
            240,
            320,
        ):
            raise ValueError("LeRobot could not decode a hopper episode boundary frame.")

    episode_records = [
        dataset.meta.episodes[index] for index in range(episode_count)
    ]
    expected_frames_by_file = validate_episode_video_index(
        episode_records,
        sample_counts,
        fps=HOPPER_DATASET_FPS,
        video_key=HOPPER_IMAGE_KEY,
    )
    referenced_videos: dict[tuple[int, int], Path] = {}
    for index, record in enumerate(episode_records):
        file_key = (
            int(record[f"videos/{HOPPER_IMAGE_KEY}/chunk_index"]),
            int(record[f"videos/{HOPPER_IMAGE_KEY}/file_index"]),
        )
        video_path = (
            dataset_dir / dataset.meta.get_video_file_path(index, HOPPER_IMAGE_KEY)
        ).resolve()
        if not video_path.is_relative_to(dataset_dir):
            raise ValueError("Hopper video metadata points outside the dataset.")
        previous = referenced_videos.setdefault(file_key, video_path)
        if previous != video_path:
            raise ValueError("One hopper video key resolves to multiple paths.")
    video_files = sorted(dataset_dir.glob("videos/**/*.mp4"))
    if set(video_files) != set(referenced_videos.values()):
        raise ValueError("Hopper MP4 files differ from the video index.")
    decoded_total = 0
    for file_key, video_path in sorted(referenced_videos.items()):
        decoded = 0
        decoded_shape: tuple[int, int, int] | None = None
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            if round(float(stream.average_rate)) != HOPPER_DATASET_FPS:
                raise ValueError(f"{video_path.name} has the wrong frame rate.")
            for frame in container.decode(stream):
                decoded_shape = frame.to_ndarray(format="rgb24").shape
                decoded += 1
        if (
            decoded != expected_frames_by_file[file_key]
            or decoded_shape != (240, 320, 3)
        ):
            raise ValueError(f"{video_path.name} frame count or shape is inconsistent.")
        decoded_total += decoded

    parameter_coverage: dict[str, dict[str, float | int]] = {}
    profile_ranges = {
        name: (float(bounds["minimum"]), float(bounds["maximum"]))
        for name, bounds in plan["profile"]["parameters"].items()
    }
    planned_unique_values = plan.get("sampling", {}).get(
        "minimum_unique_values", {}
    )
    for name, (minimum, maximum) in profile_ranges.items():
        values = np.asarray(
            [spec["parameters"][name] for spec in specs], dtype=np.float64
        )
        required_unique_values = (
            int(planned_unique_values.get(name, 2)) if formal else 2
        )
        if len(np.unique(values)) < required_unique_values:
            raise ValueError(f"Hopper parameter {name} lacks planned coverage.")
        parameter_coverage[name] = {
            "profile_minimum": minimum,
            "profile_maximum": maximum,
            "observed_minimum": float(values.min()),
            "observed_maximum": float(values.max()),
            "unique_values": int(len(np.unique(values))),
        }

    action_digests = {array_digest(arrays["action"]) for arrays in arrays_by_episode}
    frame_tree_digests = {
        manifest["artifacts"]["frames"]["sha256"] for manifest in manifests
    }
    minimum_action_trajectories = (
        int(plan.get("sampling", {}).get("minimum_unique_action_trajectories", 10))
        if formal
        else 2
    )
    if len(action_digests) < minimum_action_trajectories:
        raise ValueError("Hopper actions lack trajectory diversity.")
    if len(frame_tree_digests) != episode_count:
        raise ValueError("Hopper RGB episodes are not visually distinct.")
    delivered_counts = [int(manifest["delivered_count"]) for manifest in manifests]
    clearances = [
        float(manifest["minimum_hopper_clearance_m"]) for manifest in manifests
    ]
    peak_gpu = max(
        int(manifest.get("runtime", {}).get("peak_total_gpu_mib", 0))
        for manifest in manifests
    )
    available_memory = [
        float(manifest.get("runtime", {}).get("minimum_available_memory_gib", 0.0))
        for manifest in manifests
    ]
    if min(delivered_counts) < 2 or min(clearances) < 0.30:
        raise ValueError("Hopper task or clearance gate failed.")
    if peak_gpu >= 18000 or min(available_memory) <= 4.0:
        raise ValueError("Hopper resource gate failed.")

    successful_episodes = sum(bool(item["success"]) for item in manifests)
    if successful_episodes != episode_count:
        raise ValueError("Hopper formal dataset contains an unsuccessful episode.")

    report = {
        "schema": validation_schema,
        "status": "passed",
        "repo_id": conversion["repo_id"],
        "lerobot_version": installed_version,
        "dataset_dir": str(dataset_dir),
        "dataset_contract_sha256": contract["sha256"],
        "randomization_plan_sha256": plan["sha256"],
        "episodes": episode_count,
        "successful_episodes": successful_episodes,
        "split_counts": plan["split_counts"],
        "frames": total_frames,
        "frames_per_episode": sample_counts,
        "fps": HOPPER_DATASET_FPS,
        "video_files": len(video_files),
        "video_episode_segments": len(episode_records),
        "video_frames_decoded": decoded_total,
        "max_numeric_roundtrip_error": max_numeric_error,
        "action_dim": len(HOPPER_ACTION_NAMES),
        "action_names": list(HOPPER_ACTION_NAMES),
        "deployable_state_dim": contract["features"]["observation.state"]["shape"][0],
        "privileged_state_dim": contract["features"]["sim.privileged_state"]["shape"][0],
        "training_inputs": contract["training_inputs"],
        "privileged_state_excluded_from_training": (
            "sim.privileged_state" not in contract["training_inputs"]
        ),
        "unique_randomization_specs": len({spec["sha256"] for spec in specs}),
        "unique_action_trajectories": len(action_digests),
        "unique_frame_trees": len(frame_tree_digests),
        "parameter_coverage": parameter_coverage,
        "delivered_count_min": min(delivered_counts),
        "delivered_count_max": max(delivered_counts),
        "minimum_hopper_clearance_m": min(clearances),
        "peak_total_gpu_mib": peak_gpu,
        "minimum_available_memory_gib": min(available_memory),
        "dataset_tree_sha256": tree_sha256,
        "dataset_bytes": dataset_bytes,
        "hub_upload": False,
        "training_started": False,
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(args.report, report)
    label = "HOPPER_FORMAL_VALIDATION_PASS" if formal else "HOPPER_CANARY_VALIDATION_PASS"
    print(label + " " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
