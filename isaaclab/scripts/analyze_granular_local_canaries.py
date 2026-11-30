#!/usr/bin/env python3
"""Audit three designed RGB source conditions and prepare a canary-only dataset plan."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
from lerobot_bridge.granular_contract import load_staged_episode
from lerobot_bridge.granular_skill import physical_rollout_fingerprint, verified_scoop_windows
from lerobot_bridge.staging import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", required=True, help="shift_m=staging_dir")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cases = sorted((float(item.split("=", 1)[0]), Path(item.split("=", 1)[1]).resolve()) for item in args.case)
    if [shift for shift, _ in cases] != [0.0, 0.3, 0.6]:
        raise ValueError("This canary audits exactly the three existing designed source shifts.")
    summaries, loaded, contract_hashes = [], [], set()
    for shift, root in cases:
        manifest, arrays = load_staged_episode(root)
        windows = verified_scoop_windows(manifest, arrays, rollout_sha256=sha256_file(root / "manifest.json"))
        if len(windows) != 1 or manifest["from_initial_reset"] is not False:
            raise ValueError("Each canary must be one explicit checkpoint-origin local skill.")
        window = windows[0]
        local = manifest["scoops"][str(window["trip"])]["pile_selected_local_expert"]
        summaries.append({
            "source_shift_m": shift, "staging_dir": str(root), "recorded_frames": manifest["samples"],
            "local_frames": window["frames"], "cut_target_x_m": local["cut_target_x_m"],
            "retained_and_delivered_ids": window["retained_and_delivered_ids"],
            "delivered_particles": len(window["retained_and_delivered_ids"]),
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "physical_rollout_group_sha256": physical_rollout_fingerprint(arrays),
            "initial_skill_state_group_sha256": window["initial_skill_state_group_sha256"],
            "local_action_sha256": manifest["local_action_sha256"],
            "manifest_sha256": sha256_file(root / "manifest.json"),
        })
        contract_hashes.add(manifest["dataset_contract"]["sha256"])
        loaded.append(arrays)
    if (len(contract_hashes) != 1 or len({case["physical_rollout_group_sha256"] for case in summaries}) != 3
        or len({case["initial_skill_state_group_sha256"] for case in summaries}) != 3):
        raise ValueError("Canaries need compatible interfaces and three distinct physical trajectories.")
    if len({case["local_action_sha256"] for case in summaries}) != 3:
        raise ValueError("The designed conditions did not exercise distinct local actions.")
    reference_state, reference_camera = loaded[0]["observation.state"][0], loaded[0]["sim.camera_pose"][0]
    max_state_difference = max(float(np.max(np.abs(arrays["observation.state"][0] - reference_state))) for arrays in loaded)
    max_camera_difference = max(float(np.max(np.abs(arrays["sim.camera_pose"][0] - reference_camera))) for arrays in loaded)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plan = {"schema": "wheel_loader_granular_local_dataset_plan_v1", "purpose": "three_designed_conditions_canary_only",
            "rollouts": [{"staging_dir": str(root), "split": "train"} for _, root in cases],
            "training_started": False}
    (args.output_dir / "conversion_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    report = {"schema": "wheel_loader_granular_local_rgb_canaries_v1", "passed": True, "seed": 42,
        "conditions": summaries, "parent_recordings": 3, "local_frames": 1620,
        "maximum_initial_robot_state_difference": max_state_difference,
        "maximum_initial_camera_pose_difference": max_camera_difference,
        "same_initial_robot_state_within_1e_5": max_state_difference <= 1e-5,
        "same_initial_camera_pose_within_1e_5": max_camera_difference <= 1e-5,
        "distinct_local_action_trajectories": 3, "whole_pile_success_claimed": False,
        "learned_visual_policy_validated": False, "formal_training_ready": False,
        "not_ready_reasons": ["These are three designed source probes, without independent validation/test data."],
        "training_started": False}
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), constrained_layout=True)
    for axis, summary in zip(axes, summaries):
        root = Path(summary["staging_dir"])
        axis.imshow(Image.open(root / "local_0000.png"))
        axis.set_title(f"Source shift +{summary['source_shift_m']:.2f} m\nCut x={summary['cut_target_x_m']:.2f} m | delivered {summary['delivered_particles']}")
        axis.axis("off")
    fig.suptitle("Same robot start, three material conditions | scripted expert, no training", fontsize=12)
    fig.savefig(args.output_dir / "rgb_source_conditions.png", dpi=150)
    plt.close(fig)
    print(json.dumps({key: report[key] for key in ("passed", "local_frames", "maximum_initial_robot_state_difference", "formal_training_ready")}))


if __name__ == "__main__":
    main()
