#!/usr/bin/env python3
"""Create local-scoop LeRobot episodes from verified windows, without training."""

import argparse
from copy import deepcopy
import importlib.metadata
import json
from pathlib import Path
import sys

import av
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
from lerobot_bridge.contract import LEROBOT_PIN, canonical_json_sha256
from lerobot_bridge.granular_contract import FEATURES, FPS, IMAGE_KEY, load_staged_episode
from lerobot_bridge.granular_skill import (SKILL_INPUTS, physical_rollout_fingerprint,
    teacher_signature, train_only_window_stats, validate_parent_splits, verified_scoop_windows)
from lerobot_bridge.staging import sha256_file, sha256_tree
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True,
                        help="JSON containing rollouts with staging_dir and train/validation/test split.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--repo-id", default="local/wheel_loader_granular_local_scoop_v1")
    args = parser.parse_args()
    if importlib.metadata.version("lerobot") != LEROBOT_PIN:
        raise RuntimeError("Use the pinned isolated CPU LeRobot environment.")
    output = args.output_dir.resolve()
    if output.exists() or not output.is_relative_to(PROJECT_ROOT / "isaaclab/data"):
        raise ValueError("A fresh dataset path under isaaclab/data is required.")
    plan = json.loads(args.plan.read_text())
    if plan.get("schema") != "wheel_loader_granular_local_dataset_plan_v1" or not plan.get("rollouts"):
        raise ValueError("Invalid local dataset conversion plan.")
    rollouts, windows, contracts, physical_groups, teachers = {}, [], set(), set(), {}
    for item in plan["rollouts"]:
        root = Path(item["staging_dir"]).resolve()
        manifest, arrays = load_staged_episode(root)
        intervention = manifest.get("intervention_provenance")
        if intervention is not None and (intervention.get("source_split") != "train" or item["split"] != "train"):
            raise ValueError("Training-only interventions cannot become validation or test episodes.")
        teacher = teacher_signature(manifest)
        teachers[teacher["sha256"]] = teacher
        digest = sha256_file(root / "manifest.json")
        if digest in rollouts:
            raise ValueError("Duplicate parent rollout in the conversion plan.")
        physical_group = physical_rollout_fingerprint(arrays)
        if physical_group in physical_groups:
            raise ValueError("An identical physical trajectory cannot be re-recorded as independent data.")
        physical_groups.add(physical_group)
        rollouts[digest] = {"root": root, "manifest": manifest, "arrays": arrays}
        local_windows = verified_scoop_windows(manifest, arrays, rollout_sha256=digest, split=item["split"])
        for window in local_windows:
            window["physical_rollout_group_sha256"] = physical_group
        windows += local_windows
        contracts.add(manifest["dataset_contract"]["sha256"])
    if len(contracts) != 1:
        raise ValueError("Local episodes must share the same camera, action and asset contract.")
    if len(teachers) != 1:
        raise ValueError("A training cohort cannot mix different expert revisions.")
    validate_parent_splits(windows)
    stats = train_only_window_stats({key: value["arrays"] for key, value in rollouts.items()}, windows)
    features = deepcopy(next(iter(rollouts.values()))["manifest"]["dataset_contract"]["features"])
    features["sim.local_scoop_success"] = {"dtype": "bool", "shape": [1], "names": ["certified_local_scoop"]}
    for feature in features.values():
        feature["shape"] = tuple(feature["shape"])
    dataset = LeRobotDataset.create(repo_id=args.repo_id, fps=FPS, features=features, root=output,
        robot_type="wheel_loader_granular_sim", use_videos=True, image_writer_processes=0,
        image_writer_threads=0, video_backend="pyav", batch_encoding_size=1, vcodec="h264")
    total = 0
    try:
        for episode_index, window in enumerate(windows):
            source = rollouts[window["parent_rollout_sha256"]]
            start, stop = window["start_frame"], window["stop_frame_exclusive"]
            emitted = 0
            with av.open(str(source["root"] / "policy_camera.mp4")) as video:
                for index, frame in enumerate(video.decode(video=0)):
                    if index >= stop:
                        break
                    if index < start:
                        continue
                    row = {key: value[index].copy() for key, value in source["arrays"].items()}
                    # Local recording boundaries do not change whole-pile success.
                    row["next.done"][:] = index == stop - 1
                    row["next.truncated"][:] = index == stop - 1
                    row["sim.local_scoop_success"] = np.array([index == stop - 1], dtype=bool)
                    row[IMAGE_KEY] = frame.to_ndarray(format="rgb24")
                    row["task"] = "Scoop material from the sloped pile and lift it securely for transport."
                    dataset.add_frame(row)
                    emitted += 1
            if emitted != window["frames"]:
                raise ValueError("Source video ended before its certified local interval.")
            dataset.save_episode(parallel_encoding=False)
            window["learning_episode_index"] = episode_index
            total += emitted
        dataset.finalize()
    finally:
        if dataset.image_writer is not None:
            dataset.stop_image_writer()
    contract = {
        "schema": "wheel_loader_granular_local_skill_contract_v1", "source_dataset_contract_sha256": next(iter(contracts)),
        "teacher_signature": next(iter(teachers.values())),
        "conversion_plan_sha256": sha256_file(args.plan), "source_script_sha256": sha256_file(Path(__file__)),
        "training_inputs": SKILL_INPUTS, "training_target": "action", "windows": windows,
        "action_chunks_may_cross_episode_boundary": False,
        "whole_pile_success_feature": "next.success", "local_success_feature": "sim.local_scoop_success",
        **stats,
    }
    contract["sha256"] = canonical_json_sha256(contract)
    (output / "meta/local_scoop_contract.json").write_text(json.dumps(contract, indent=2, allow_nan=False) + "\n")
    loaded = LeRobotDataset(args.repo_id, root=output, video_backend="pyav")
    if len(loaded) != total or loaded.num_episodes != len(windows):
        raise ValueError("Local episode or frame counts changed on reload.")
    offset = 0
    for window in windows:
        source = rollouts[window["parent_rollout_sha256"]]["arrays"]
        begin, end = window["start_frame"], window["stop_frame_exclusive"]
        for key in ("observation.state", "action"):
            actual = np.asarray(loaded.hf_dataset[key])[offset:offset + window["frames"]]
            if not np.array_equal(actual, source[key][begin:end]):
                raise ValueError("Local state/action data changed during conversion.")
        last = loaded[offset + window["frames"] - 1]
        if not bool(last["next.done"]) or not bool(last["sim.local_scoop_success"]):
            raise ValueError("Local handoff boundary is missing.")
        offset += window["frames"]
    video_frames = 0
    for path in (output / "videos").rglob("*.mp4"):
        with av.open(str(path)) as container:
            video_frames += sum(1 for _ in container.decode(video=0))
    if video_frames != total:
        raise ValueError("Local video and action rows do not match.")
    digest, files, size = sha256_tree(output)
    report = {"schema": "wheel_loader_granular_local_skill_conversion_v1", "passed": True,
              "dataset_dir": str(output), "parent_rollouts": len(rollouts), "local_episodes": len(windows),
              "frames": total, "decoded_video_frames": video_frames, "fps": FPS,
              "dataset_tree_sha256": digest, "dataset_bytes": size, "dataset_files": files,
              "contract_sha256": contract["sha256"], "formal_training_ready": stats["formal_training_ready"],
              "training_started": False, "hub_upload": False}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
