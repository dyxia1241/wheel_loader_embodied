#!/usr/bin/env python3
"""Build a read-only ACT train view and freeze the formal pilot plan."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from act_formal_pilot import (  # noqa: E402
    ACT_TRAIN_VIEW_SCHEMA,
    build_plan,
    load_json,
    resolve_project_path,
    train_only_stats,
    validate_config,
    write_json,
)
from lerobot_bridge import sha256_file, sha256_tree  # noqa: E402


def hardlink_copy(source: str, destination: str) -> str:
    os.link(source, destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--replace-view", action="store_true")
    args = parser.parse_args()
    config = load_json(args.config)
    validate_config(config)
    dataset = config["dataset"]
    source_root = resolve_project_path(PROJECT_ROOT, dataset["source_root"])
    view_root = resolve_project_path(PROJECT_ROOT, dataset["train_view_root"])
    normalization_path = resolve_project_path(PROJECT_ROOT, dataset["normalization_report"])
    validation_path = resolve_project_path(PROJECT_ROOT, dataset["validation_report"])
    normalization = load_json(normalization_path)
    source_tree_sha256, source_files, source_bytes = sha256_tree(source_root)
    if normalization["source"]["dataset_tree_sha256"] != source_tree_sha256:
        raise ValueError("Normalization is bound to a different source dataset.")

    if view_root.exists():
        if not args.replace_view:
            raise FileExistsError(f"ACT train view already exists: {view_root}")
        shutil.rmtree(view_root)
    shutil.copytree(source_root, view_root, copy_function=hardlink_copy)
    stats_path = view_root / "meta" / "stats.json"
    stats_path.unlink()
    write_json(stats_path, train_only_stats(normalization))
    write_json(
        view_root / "meta" / "act_train_view.json",
        {
            "schema": ACT_TRAIN_VIEW_SCHEMA,
            "source_dataset": str(source_root),
            "source_dataset_tree_sha256": source_tree_sha256,
            "source_dataset_files": source_files,
            "source_dataset_bytes": source_bytes,
            "normalization_report": str(normalization_path),
            "normalization_report_sha256": sha256_file(normalization_path),
            "validation_report": str(validation_path),
            "validation_report_sha256": sha256_file(validation_path),
            "train_episodes": dataset["train_episodes"],
            "validation_episodes_excluded": dataset["validation_episodes"],
            "test_episodes_excluded": dataset["test_episodes"],
            "train_frames": normalization["split"]["train_frames"],
            "source_train_frames": normalization["split"].get(
                "source_train_frames", normalization["split"]["train_frames"]
            ),
            "policy_start_frame": int(dataset.get("policy_start_frame", 0)),
            "excluded_prefix_frames": normalization["split"].get(
                "excluded_prefix_frames", 0
            ),
            "full_dataset_meta_stats_ignored": True,
            "hardlinked_payload": True,
        },
    )
    plan = build_plan(PROJECT_ROOT, config)
    write_json(args.plan, plan)
    print(
        "ACT_FORMAL_PLAN_READY "
        + str(
            {
                "train_episodes": len(plan["splits"]["train"]),
                "validation_episodes": len(plan["splits"]["validation"]),
                "test_episodes": len(plan["splits"]["test"]),
                "train_frames": plan["normalization_report"]["train_frames"],
                "validation_frames_used": plan["normalization_report"]["validation_frames_used"],
                "test_frames_used": plan["normalization_report"]["test_frames_used"],
                "train_view_tree_sha256": plan["train_view"]["tree_sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
