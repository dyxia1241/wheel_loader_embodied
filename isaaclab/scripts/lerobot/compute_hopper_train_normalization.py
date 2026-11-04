#!/usr/bin/env python3
"""Compute state/action normalization strictly from formal training episodes."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from lerobot_bridge import (  # noqa: E402
    HOPPER_TRAIN_NORMALIZATION_SCHEMA,
    feature_statistics,
    is_hopper_formal_plan,
    load_hopper_collection_plan,
    sha256_file,
    sha256_tree,
    split_episode_indices,
)
from lerobot_bridge.contract import LEROBOT_PIN  # noqa: E402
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-frame-index", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.minimum_frame_index <= 120:
        raise ValueError("minimum-frame-index must remain in [0, 120].")
    if importlib.metadata.version("lerobot") != LEROBOT_PIN:
        raise RuntimeError(f"Expected lerobot {LEROBOT_PIN}.")

    plan, specs = load_hopper_collection_plan(args.plan)
    if not is_hopper_formal_plan(plan):
        raise ValueError("Train-only normalization requires a formal plan.")
    splits = split_episode_indices(specs)
    if {name: len(indices) for name, indices in splits.items()} != plan["split_counts"]:
        raise ValueError("Normalization split indices differ from the formal plan.")
    validation = load_json(args.validation_report)
    dataset_dir = args.dataset_dir.resolve()
    if validation.get("status") != "passed" or Path(
        validation.get("dataset_dir", "")
    ).resolve() != dataset_dir:
        raise ValueError("Normalization requires the passed validation report for this dataset.")
    tree_sha256, file_count, dataset_bytes = sha256_tree(dataset_dir)
    if (
        validation.get("dataset_tree_sha256") != tree_sha256
        or validation.get("dataset_bytes") != dataset_bytes
    ):
        raise ValueError("Formal dataset changed after validation.")

    dataset = LeRobotDataset(
        repo_id=validation["repo_id"],
        root=dataset_dir,
        download_videos=False,
        video_backend="pyav",
    )
    episode_index = np.asarray(dataset.hf_dataset["episode_index"], dtype=np.int64)
    frame_index = np.asarray(dataset.hf_dataset["frame_index"], dtype=np.int64)
    train_episode_mask = np.isin(
        episode_index, np.asarray(splits["train"], dtype=np.int64)
    )
    train_mask = train_episode_mask & (frame_index >= args.minimum_frame_index)
    source_train_frames = sum(
        int(validation["frames_per_episode"][index]) for index in splits["train"]
    )
    excluded_prefix_frames = sum(
        min(args.minimum_frame_index, int(validation["frames_per_episode"][index]))
        for index in splits["train"]
    )
    expected_train_frames = source_train_frames - excluded_prefix_frames
    if int(train_mask.sum()) != expected_train_frames:
        raise ValueError("Train-only normalization selected the wrong frame count.")
    if np.any(np.isin(episode_index[train_mask], splits["validation"] + splits["test"])):
        raise ValueError("Validation/test leakage entered the normalization mask.")

    features = dataset.meta.features
    state_names = list(features["observation.state"]["names"])
    action_names = list(features["action"]["names"])
    observation_state = np.asarray(
        dataset.hf_dataset["observation.state"], dtype=np.float32
    )[train_mask]
    action = np.asarray(dataset.hf_dataset["action"], dtype=np.float32)[train_mask]
    result = {
        "schema": HOPPER_TRAIN_NORMALIZATION_SCHEMA,
        "status": "passed",
        "source": {
            "plan": str(args.plan.resolve()),
            "plan_sha256": plan["sha256"],
            "dataset_dir": str(dataset_dir),
            "dataset_tree_sha256": tree_sha256,
            "dataset_files": file_count,
            "dataset_bytes": dataset_bytes,
            "validation_report": str(args.validation_report.resolve()),
            "validation_report_sha256": sha256_file(args.validation_report),
        },
        "split": {
            "train_episodes": splits["train"],
            "validation_episodes_excluded": splits["validation"],
            "test_episodes_excluded": splits["test"],
            "minimum_frame_index": args.minimum_frame_index,
            "source_train_frames": source_train_frames,
            "excluded_prefix_frames": excluded_prefix_frames,
            "train_frames": expected_train_frames,
        },
        "normalization": {
            "observation.images.policy_camera": {
                "mode": "fixed_imagenet_mean_std",
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
                "dataset_frames_used": 0,
            },
            "observation.state": {
                "mode": "train_only_mean_std",
                **feature_statistics(observation_state, state_names),
            },
            "action": {
                "mode": "train_only_mean_std",
                **feature_statistics(action, action_names),
            },
        },
        "leakage_audit": {
            "full_dataset_meta_stats_ignored": True,
            "validation_frames_used": 0,
            "test_frames_used": 0,
            "passed": True,
        },
        "training_started": False,
    }
    write_json(args.output, result)
    print(
        "HOPPER_TRAIN_NORMALIZATION_PASS "
        + json.dumps(
            {
                "train_episodes": len(splits["train"]),
                "train_frames": expected_train_frames,
                "minimum_frame_index": args.minimum_frame_index,
                "excluded_prefix_frames": excluded_prefix_frames,
                "validation_frames_used": 0,
                "test_frames_used": 0,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
