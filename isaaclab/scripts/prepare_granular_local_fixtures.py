#!/usr/bin/env python3
"""Create bounded source-position initial states before collection, without cameras."""

import argparse
import json
from pathlib import Path
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--source-shift", type=float, action="append", required=True)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=False)
args = parser.parse_args()
if not args.headless or args.enable_cameras or any(not 0 <= value <= .60 for value in args.source_shift):
    parser.error("Use one camera-free environment and source shifts inside [0, 0.60] m.")
simulation_app = AppLauncher(args).app

import gymnasium as gym
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
from lerobot_bridge.staging import sha256_file
from wheel_loader_task import WHOLE_PILE_TRANSFER_TASK_ID
from wheel_loader_task.pile_cut_assay import prepare_fixture
from wheel_loader_task.single_scoop_snapshot import read_snapshot, write_snapshot
from wheel_loader_task.whole_pile_transfer_env import WholePileContinuation160EnvCfg


def main():
    cfg = WholePileContinuation160EnvCfg()
    cfg.seed = 42
    cfg.sim.device = args.device
    cfg.expert_later_retry_entry_offset_m = -.20
    cfg.expert_stage_later_load = True
    cfg.expert_lift_before_curl = True
    cfg.expert_later_cleanup_scoops = True
    args.output_dir.mkdir(parents=True, exist_ok=False)
    original = read_snapshot(args.checkpoint)
    if int(original["task_tensors"]["episode_length_buf"][0]) != 7168:
        raise ValueError("Use the original validated after-two-unloads checkpoint.")
    results = []
    env = gym.make(WHOLE_PILE_TRANSFER_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = False
    try:
        with torch.inference_mode():
            env.reset(seed=42)
            env.step(task.state_feedback_expert_action())
            for shift in args.source_shift:
                state = prepare_fixture(env, task, original, shift)
                torch.testing.assert_close(state["physics"]["root_pose"], original["physics"]["root_pose"], rtol=0, atol=0)
                credited = state["task_tensors"]["_credited_delivery"][0]
                if not bool(task._in_hopper[0, credited].all()):
                    raise ValueError("An existing deposit left the receiver during fixture preparation.")
                output = args.output_dir / f"source_shift_{shift:.2f}.pt"
                write_snapshot(output, state)
                results.append({"source_shift_m": shift, "path": str(output.resolve()), "sha256": sha256_file(output),
                                "particles": 160, "source_setup_seconds": 2.0,
                                "initial_vehicle_pose_unchanged": True, "prior_deposits_preserved": True})
                print(f"Prepared source fixture shift={shift:.2f}", flush=True)
    finally:
        env.close()
    report = {"schema": "wheel_loader_granular_local_fixture_preparation_v1", "passed": True,
              "source_checkpoint_sha256": sha256_file(args.checkpoint), "seed": 42,
              "source_script_sha256": sha256_file(Path(__file__)), "fixtures": results,
              "headless": True, "cameras_enabled": False, "training_started": False}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")


try:
    main()
except Exception as error:
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"passed": False, "error": str(error), "traceback": traceback.format_exc()}) + "\n")
    traceback.print_exc()
    raise
finally:
    simulation_app.close()
