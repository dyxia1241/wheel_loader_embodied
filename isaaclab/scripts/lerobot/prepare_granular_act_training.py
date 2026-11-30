#!/usr/bin/env python3
"""Bind a bounded ACT pilot to independently split, train-only-normalized skill data."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
from granular_act import MODES, training_contract
from lerobot_bridge.contract import canonical_json_sha256
from lerobot_bridge.staging import sha256_file, sha256_tree
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--conversion-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        conversion = json.loads(args.conversion_report.read_text())
        config = json.loads(args.config.read_text())
        if not conversion.get("passed") or config.get("comparison") != list(MODES):
            raise ValueError("Dataset conversion and the paired ACT comparison must be verified.")
        root = Path(conversion["dataset_dir"])
        tree, _, _ = sha256_tree(root)
        if tree != conversion["dataset_tree_sha256"]:
            raise ValueError("Local dataset changed after conversion.")
        contract = json.loads((root / "meta/local_scoop_contract.json").read_text())
        data_gate = training_contract(contract)
        data = LeRobotDataset("local/wheel_loader_granular_local_scoop_v1", root=root, video_backend="pyav")
        offsets = np.cumsum([0] + [window["frames"] for window in contract["windows"]])
        train_rows = np.concatenate([np.arange(offsets[ep], offsets[ep + 1]) for ep in data_gate["splits"]["train"]])
        for key in ("observation.state", "action"):
            rows = np.asarray(data.hf_dataset[key])[train_rows].astype(np.float64)
            expected = data_gate["normalization"][key]
            actual = {"mean": rows.mean(0), "std": rows.std(0), "min": rows.min(0), "max": rows.max(0)}
            if any(not np.allclose(value, expected[name], atol=1e-10, rtol=1e-10) for name, value in actual.items()):
                raise ValueError("Stored actor statistics differ from actual training-only rows.")
        plan = {
            "schema": "wheel_loader_granular_act_training_plan_v1", "status": "ready",
            "purpose": "first_bounded_local_skill_pilot", "dataset_dir": str(root.resolve()),
            "dataset_tree_sha256": tree, "local_contract_sha256": contract["sha256"],
            "config_sha256": sha256_file(args.config), "policy": config["policy"],
            "splits": data_gate["splits"], "train_frames": data_gate["train_frames"],
            "normalization": data_gate["normalization"], "normalization_source": "training_windows_only",
            "validation_frames_used_for_normalization": 0, "test_frames_used_for_normalization": 0,
            "modes": list(MODES), "sim_seed": 42, "training_seed": 42,
            "fps": 30, "chunk_size": 30, "n_action_steps": 3,
            "maximum_optimizer_steps": 1000, "batch_size": 2, "num_workers": 0,
            "optimizer_lr": 3e-5, "weight_decay": 1e-4, "gradient_clip_norm": 1.0,
            "validation_every_steps": 200, "validation_frame_stride": 60,
            "checkpoint_selection": "minimum_validation_action_mae", "test_used_for_checkpoint_selection": False,
            "isaac_concurrency_allowed": False, "training_started": False,
            "source_sha256": {str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in (
                PROJECT_ROOT / "isaaclab/granular_act.py", Path(__file__),
                PROJECT_ROOT / "isaaclab/scripts/lerobot/run_granular_act_pilot.py",
                PROJECT_ROOT / "isaaclab/lerobot_bridge/granular_skill.py")},
        }
        plan["sha256"] = canonical_json_sha256(plan)
    except (ValueError, KeyError, FileNotFoundError) as error:
        plan = {"schema": "wheel_loader_granular_act_training_plan_v1", "status": "data_gate_failed",
                "reason": str(error), "training_started": False, "optimizer_created": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: plan.get(key) for key in ("status", "reason", "train_frames", "training_started")}))


if __name__ == "__main__":
    main()
