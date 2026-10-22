#!/usr/bin/env python3
"""Convert a validated randomized staging batch into one local LeRobot v3 dataset."""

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
    DATASET_FPS,
    LEROBOT_PIN,
    TASK_PROMPT,
    lerobot_features,
    load_episode_plan,
    load_staged_episode,
    sha256_file,
    sha256_tree,
)
from lerobot_bridge.contract import CONVERSION_REPORT_SCHEMA, IMAGE_KEY  # noqa: E402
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


def episode_paths(staging_root: Path, count: int) -> list[Path]:
    resolved = staging_root.resolve()
    allowed = (PROJECT_ROOT / "isaaclab" / "data" / "lerobot_staging").resolve()
    if not resolved.is_relative_to(allowed) or resolved == allowed:
        raise ValueError(f"Staging root must be a child of {allowed}.")
    return [resolved / f"episode_{index:03d}" for index in range(count)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--repo-id", default="local/wheel_loader_scoop_rgb_pilot_v1")
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if args.repo_id.count("/") != 1:
        raise ValueError("--repo-id must have the local namespace/name form.")
    installed_version = importlib.metadata.version("lerobot")
    if installed_version != LEROBOT_PIN:
        raise RuntimeError(f"Expected lerobot {LEROBOT_PIN}, found {installed_version}.")

    plan_path = args.plan.resolve()
    plan, specs = load_episode_plan(plan_path)
    staging_dirs = episode_paths(args.staging_root, plan["count"])
    loaded = [load_staged_episode(path) for path in staging_dirs]
    manifests = [item[0] for item in loaded]
    arrays_by_episode = [item[1] for item in loaded]
    for index, (manifest, spec) in enumerate(zip(manifests, specs, strict=True)):
        if manifest.get("episode_randomization") != spec:
            raise ValueError(f"Staging episode {index} differs from its randomization spec.")
        if manifest.get("seed") != spec["seed"] or not manifest.get("success"):
            raise ValueError(f"Staging episode {index} is not a successful planned sample.")

    contract = manifests[0]["dataset_contract"]
    task_contract = manifests[0]["task_contract"]
    for index, manifest in enumerate(manifests[1:], start=1):
        if manifest["dataset_contract"] != contract:
            raise ValueError(f"Dataset contract drifted at episode {index}.")
        if manifest["task_contract"] != task_contract:
            raise ValueError(f"Task contract drifted at episode {index}.")

    output_dir = prepare_output(args.output_dir, args.replace)
    features = lerobot_features(contract)
    started = time.perf_counter()
    total_frames = 0
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=DATASET_FPS,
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
        for staging_dir, manifest, arrays in zip(
            staging_dirs, manifests, arrays_by_episode, strict=True
        ):
            for index in range(manifest["samples"]):
                with Image.open(staging_dir / "frames" / f"frame_{index:06d}.png") as image:
                    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
                frame = {
                    IMAGE_KEY: rgb,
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
                    "sim.lifted_contained_count": scalar(
                        arrays["lifted_contained_count"][index], np.int64
                    ),
                    "next.reward": scalar(arrays["reward"][index], np.float32),
                    "next.done": scalar(arrays["done"][index], np.bool_),
                    "next.success": scalar(arrays["success"][index], np.bool_),
                    "task": TASK_PROMPT,
                }
                dataset.add_frame(frame)
            dataset.save_episode(parallel_encoding=False)
            total_frames += int(manifest["samples"])
        dataset.finalize()
    finally:
        if dataset.image_writer is not None:
            dataset.stop_image_writer()

    staging_records = [
        {
            "episode_index": spec["episode_index"],
            "seed": spec["seed"],
            "split": spec["split"],
            "staging_dir": str(staging_dir),
            "staging_manifest_sha256": sha256_file(staging_dir / "manifest.json"),
            "randomization_sha256": spec["sha256"],
            "frames": int(manifest["samples"]),
        }
        for staging_dir, manifest, spec in zip(
            staging_dirs, manifests, specs, strict=True
        )
    ]
    contract_record = {
        "schema": "wheel_loader_lerobot_batch_metadata_v1",
        "repo_id": args.repo_id,
        "lerobot_version": installed_version,
        "dataset_contract": contract,
        "dataset_contract_sha256": contract["sha256"],
        "task_contract": task_contract,
        "task_contract_sha256": task_contract["sha256"],
        "randomization_plan": plan,
        "randomization_plan_sha256": plan["sha256"],
        "staging_episodes": staging_records,
        "training_inputs": contract["training_inputs"],
        "training_target": contract["training_target"],
        "privileged_features": contract["privileged_features"],
        "hub_upload": False,
    }
    write_json(output_dir / "meta" / "wheel_loader_contract.json", contract_record)
    tree_sha256, file_count, dataset_bytes = sha256_tree(output_dir)
    report = {
        "schema": CONVERSION_REPORT_SCHEMA,
        "status": "passed",
        "repo_id": args.repo_id,
        "lerobot_version": installed_version,
        "lerobot_format": "v3.0",
        "dataset_dir": str(output_dir),
        "staging_root": str(args.staging_root.resolve()),
        "randomization_plan": str(plan_path),
        "randomization_plan_sha256": plan["sha256"],
        "dataset_contract_sha256": contract["sha256"],
        "episodes": len(manifests),
        "frames": total_frames,
        "fps": DATASET_FPS,
        "video_codec": "h264",
        "dataset_tree_sha256": tree_sha256,
        "dataset_files": file_count,
        "dataset_bytes": dataset_bytes,
        "hub_upload": False,
        "training_started": False,
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(args.report, report)
    print("LEROBOT_BATCH_CONVERSION_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
