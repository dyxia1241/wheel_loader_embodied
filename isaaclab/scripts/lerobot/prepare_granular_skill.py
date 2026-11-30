#!/usr/bin/env python3
"""Validate local-scoop intervals and write a zero-training preparation report."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from lerobot_bridge.granular_contract import load_staged_episode
from lerobot_bridge.granular_skill import SKILL_INPUTS, SKILL_SCHEMA, train_only_window_stats, verified_scoop_windows
from lerobot_bridge.staging import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest, arrays = load_staged_episode(args.staging_dir)
    digest = sha256_file(args.staging_dir / "manifest.json")
    windows = verified_scoop_windows(manifest, arrays, rollout_sha256=digest)
    stats = train_only_window_stats({digest: arrays}, windows)
    report = {
        "schema": SKILL_SCHEMA, "passed": True, "source_staging": str(args.staging_dir.resolve()),
        "source_manifest_sha256": digest, "source_script_sha256": sha256_file(Path(__file__)),
        "scope": "source_entry_through_certified_transport_lift", "fps": 30,
        "training_inputs": SKILL_INPUTS, "training_target": "action", "state_dim": 23, "action_dim": 4,
        "action_horizon_frames": 30, "max_local_control_steps": 540,
        "windows": windows, "local_frames": sum(window["frames"] for window in windows),
        "episode_boundaries": "one_local_window_per_learning_episode",
        "action_chunks_may_cross_window_boundary": False,
        "route_controller": "existing_scripted_approach_transport_dump",
        "evaluation_expert_fallback_allowed": False, **stats,
        "not_ready_reasons": ["Independent validation and test rollouts are not yet available."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: report[key] for key in ("passed", "local_frames", "formal_training_ready", "training_started")}))


if __name__ == "__main__":
    main()
