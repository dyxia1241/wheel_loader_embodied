#!/usr/bin/env python3
"""Convert and reload one streamed granular recording in the CPU LeRobot environment."""

import argparse
from copy import deepcopy
import importlib.metadata
import json
from pathlib import Path
import sys

import av
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
from lerobot_bridge.granular_contract import FEATURES, FPS, IMAGE_KEY, TASK_PROMPT, load_staged_episode
from lerobot_bridge.contract import LEROBOT_PIN
from lerobot_bridge.staging import sha256_file, sha256_tree
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--repo-id", default="local/wheel_loader_granular_rgb_smoke_v1")
    args = parser.parse_args()
    if importlib.metadata.version("lerobot") != LEROBOT_PIN:
        raise RuntimeError("The pinned isolated LeRobot environment is required.")
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    if not output.is_relative_to(PROJECT_ROOT / "isaaclab" / "data"):
        raise ValueError("The output must be under the project data directory.")
    manifest, arrays = load_staged_episode(args.staging_dir)
    features = deepcopy(manifest["dataset_contract"]["features"])
    for feature in features.values():
        feature["shape"] = tuple(feature["shape"])
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id, fps=FPS, features=features, root=output,
        robot_type="wheel_loader_granular_sim", use_videos=True,
        image_writer_processes=0, image_writer_threads=0, video_backend="pyav",
        batch_encoding_size=1, vcodec="h264",
    )
    decoded = 0
    try:
        with av.open(str(args.staging_dir / "policy_camera.mp4")) as video:
            for index, image in enumerate(video.decode(video=0)):
                if index >= manifest["samples"]:
                    raise ValueError("Staging video has more frames than the control recording.")
                rgb = image.to_ndarray(format="rgb24")
                if rgb.shape != (240, 320, 3):
                    raise ValueError("Staging video dimensions drifted.")
                frame = {key: value[index] for key, value in arrays.items()}
                frame[IMAGE_KEY] = rgb
                frame["task"] = TASK_PROMPT
                dataset.add_frame(frame)
                decoded += 1
        if decoded != manifest["samples"]:
            raise ValueError("Staging video frame count differs from the control rows.")
        dataset.save_episode(parallel_encoding=False)
        dataset.finalize()
    finally:
        if dataset.image_writer is not None:
            dataset.stop_image_writer()
    record = {
        "schema": "wheel_loader_granular_lerobot_metadata_v1",
        "dataset_contract": manifest["dataset_contract"],
        "staging_manifest_sha256": sha256_file(args.staging_dir / "manifest.json"),
        "conversion_source_sha256": sha256_file(Path(__file__)),
        "training_inputs": manifest["dataset_contract"]["training_inputs"],
        "training_target": "action", "privileged_features": ["sim.privileged_state"],
        "recording_truncated": True, "milestone_success": manifest["milestone_success"],
        "whole_pile_completed": manifest["whole_pile_completed"], "hub_upload": False,
    }
    (output / "meta" / "wheel_loader_contract.json").write_text(json.dumps(record, indent=2) + "\n")

    loaded = LeRobotDataset(args.repo_id, root=output, video_backend="pyav")
    if len(loaded) != decoded or loaded.fps != FPS:
        raise ValueError("Reloaded LeRobot frame count or FPS drifted.")
    numeric_errors = {}
    for key, expected in arrays.items():
        actual = np.asarray(loaded.hf_dataset[key])
        # LeRobot stores shape-[1] features as scalar Arrow columns.
        if expected.shape == (decoded, 1) and actual.shape == (decoded,):
            actual = actual[:, None]
        if actual.shape != expected.shape:
            raise ValueError(f"Reloaded numerical column shape drifted: {key}.")
        if np.issubdtype(expected.dtype, np.floating):
            error = float(np.max(np.abs(actual.astype(np.float64) - expected)))
            if not np.isfinite(actual).all() or error > 1e-6:
                raise ValueError(f"Reloaded numerical values drifted: {key}.")
            numeric_errors[key] = error
        elif not np.array_equal(actual, expected):
            raise ValueError(f"Reloaded discrete values drifted: {key}.")
    maximum_state_error = numeric_errors["observation.state"]
    maximum_action_error = numeric_errors["action"]
    for index in sorted({0, decoded // 2, decoded - 1}):
        row = loaded[index]
        if tuple(row[IMAGE_KEY].shape) != (3, 240, 320) or not bool(torch.isfinite(row[IMAGE_KEY]).all()):
            raise ValueError("Reloaded policy image is invalid.")
    video_frames = 0
    for path in sorted((output / "videos").rglob("*.mp4")):
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            if stream.width != 320 or stream.height != 240 or abs(float(stream.average_rate) - FPS) > 1e-6:
                raise ValueError("Converted video dimensions or FPS drifted.")
            video_frames += sum(1 for _ in container.decode(video=0))
    if video_frames != decoded:
        raise ValueError("Converted video frame count differs from the control rows.")
    digest, files, size = sha256_tree(output)
    report = {
        "schema": "wheel_loader_granular_lerobot_conversion_v1", "passed": True,
        "dataset_dir": str(output), "episodes": 1, "frames": decoded, "fps": FPS,
        "decoded_converted_video_frames": video_frames,
        "maximum_reload_state_error": maximum_state_error,
        "maximum_reload_action_error": maximum_action_error,
        "validated_numerical_rows": decoded, "validated_numerical_columns": len(arrays),
        "maximum_reload_column_errors": numeric_errors,
        "dataset_tree_sha256": digest, "dataset_files": files, "dataset_bytes": size,
        "actor_state_dim": 23, "action_dim": 4, "privileged_qa_dim": 996,
        "recording_truncated": True, "whole_pile_completed": manifest["whole_pile_completed"],
        "milestone_success": manifest["milestone_success"], "hub_upload": False, "training_started": False,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"LeRobot reload passed: {decoded} frames, {size / 1024**2:.2f} MiB", flush=True)


if __name__ == "__main__":
    main()
