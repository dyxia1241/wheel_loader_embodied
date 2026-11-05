#!/usr/bin/env python3
"""Convert one V4.1 hopper staging episode into local LeRobot v3."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from lerobot_bridge import (  # noqa: E402
    HOPPER_DATASET_FPS,
    HOPPER_TASK_PROMPT,
    hopper_lerobot_features,
    load_hopper_staged_episode,
    sha256_file,
    sha256_tree,
)
from lerobot_bridge.contract import LEROBOT_PIN  # noqa: E402
from lerobot_bridge.hopper_contract import (  # noqa: E402
    HOPPER_CONVERSION_REPORT_SCHEMA,
    HOPPER_CONTROL_SOURCE_KEY,
    HOPPER_IMAGE_KEY,
    HOPPER_POLICY_ACTION_KEY,
    HOPPER_SHIELD_ACTIVE_KEY,
    HOPPER_SHIELD_WHEEL_SCALE_KEY,
    HOPPER_TEACHER_INTERVENTION_KEY,
)
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_output(root: Path, replace: bool) -> Path:
    resolved = root.resolve()
    data_root = (PROJECT_ROOT / "isaaclab" / "data").resolve()
    if not resolved.is_relative_to(data_root) or resolved == data_root:
        raise ValueError(f"LeRobot output must be a child of {data_root}.")
    if resolved.exists():
        if not replace:
            raise FileExistsError(f"Dataset output exists; pass --replace: {resolved}")
        shutil.rmtree(resolved)
    return resolved


def scalar(value: Any, dtype: np.dtype) -> np.ndarray:
    return np.asarray([value], dtype=dtype)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--repo-id", default="local/wheel_loader_hopper_rgb_v2")
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if args.repo_id.count("/") != 1:
        raise ValueError("--repo-id must have the local namespace/name form.")
    installed_version = importlib.metadata.version("lerobot")
    if installed_version != LEROBOT_PIN:
        raise RuntimeError(f"Expected lerobot {LEROBOT_PIN}, found {installed_version}.")

    staging_dir = args.staging_dir.resolve()
    staging_manifest, arrays = load_hopper_staged_episode(staging_dir)
    output_dir = prepare_output(args.output_dir, args.replace)
    contract = staging_manifest["dataset_contract"]
    features = hopper_lerobot_features(contract)
    started = time.perf_counter()

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=HOPPER_DATASET_FPS,
        features=features,
        root=output_dir,
        robot_type="wheel_loader_sim",
        use_videos=True,
        image_writer_processes=0,
        image_writer_threads=0,
        video_backend="pyav",
        batch_encoding_size=1,
        vcodec="h264",
    )
    try:
        for index in range(staging_manifest["samples"]):
            with Image.open(staging_dir / "frames" / f"frame_{index:06d}.png") as image:
                rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            frame = {
                HOPPER_IMAGE_KEY: rgb,
                "observation.state": arrays["observation_state"][index],
                "action": arrays["action"][index],
                "sim.privileged_state": arrays["privileged_state"][index],
                "sim.timestamp_s": scalar(arrays["sim_timestamp_s"][index], np.float32),
                "sim.camera_frame": scalar(arrays["camera_frame"][index], np.int64),
                "sim.action_repeat": scalar(arrays["action_repeat"][index], np.int64),
                "sim.expert_phase": scalar(arrays["expert_phase"][index], np.int64),
                "sim.camera_intrinsics": arrays["camera_intrinsics"][index],
                "sim.camera_pose": arrays["camera_pose"][index],
                "sim.contained_count": scalar(arrays["contained_count"][index], np.int64),
                "sim.delivered_count": scalar(arrays["delivered_count"][index], np.int64),
                "sim.hopper_clearance": scalar(arrays["hopper_clearance"][index], np.float32),
                "next.reward": scalar(arrays["reward"][index], np.float32),
                "next.done": scalar(arrays["done"][index], np.bool_),
                "next.success": scalar(arrays["success"][index], np.bool_),
                "task": HOPPER_TASK_PROMPT,
            }
            recovery_fields = {
                HOPPER_CONTROL_SOURCE_KEY: ("control_source", np.int64),
                HOPPER_POLICY_ACTION_KEY: ("policy_action", None),
                HOPPER_TEACHER_INTERVENTION_KEY: (
                    "teacher_intervention",
                    np.bool_,
                ),
                HOPPER_SHIELD_ACTIVE_KEY: ("shield_active", np.bool_),
                HOPPER_SHIELD_WHEEL_SCALE_KEY: (
                    "shield_wheel_scale",
                    np.float32,
                ),
            }
            for feature, (array_key, dtype) in recovery_fields.items():
                if array_key not in arrays:
                    continue
                value = arrays[array_key][index]
                frame[feature] = value if dtype is None else scalar(value, dtype)
            dataset.add_frame(frame)
        dataset.save_episode(parallel_encoding=False)
        dataset.finalize()
    finally:
        if dataset.image_writer is not None:
            dataset.stop_image_writer()

    contract_record = {
        "schema": "wheel_loader_hopper_lerobot_metadata_v2",
        "repo_id": args.repo_id,
        "lerobot_version": installed_version,
        "dataset_contract": contract,
        "dataset_contract_sha256": contract["sha256"],
        "task_contract": staging_manifest["task_contract"],
        "task_contract_sha256": staging_manifest["task_contract_sha256"],
        "staging_manifest_sha256": sha256_file(staging_dir / "manifest.json"),
        "training_inputs": contract["training_inputs"],
        "training_target": contract["training_target"],
        "training_sample_filter": contract.get("training_sample_filter"),
        "privileged_features": contract["privileged_features"],
        "hub_upload": False,
        "training_started": False,
    }
    write_json(output_dir / "meta" / "wheel_loader_contract.json", contract_record)
    tree_sha256, file_count, dataset_bytes = sha256_tree(output_dir)
    report = {
        "schema": HOPPER_CONVERSION_REPORT_SCHEMA,
        "status": "passed",
        "repo_id": args.repo_id,
        "lerobot_version": installed_version,
        "lerobot_format": "v3.0",
        "dataset_dir": str(output_dir),
        "staging_dir": str(staging_dir),
        "staging_manifest_sha256": contract_record["staging_manifest_sha256"],
        "dataset_contract_sha256": contract["sha256"],
        "episodes": 1,
        "frames": int(staging_manifest["samples"]),
        "fps": HOPPER_DATASET_FPS,
        "video_codec": "h264",
        "dataset_tree_sha256": tree_sha256,
        "dataset_files": file_count,
        "dataset_bytes": dataset_bytes,
        "hub_upload": False,
        "training_started": False,
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(args.report, report)
    print("HOPPER_LEROBOT_CONVERSION_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
