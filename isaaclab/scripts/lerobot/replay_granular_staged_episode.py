#!/usr/bin/env python3
"""Replay one granular RGB recording through the camera-free task."""

import argparse
import json
from pathlib import Path
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--staging-dir", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, enable_cameras=False, device="cuda:0", livestream=0)
args = parser.parse_args()
if not args.headless or args.enable_cameras or args.livestream:
    parser.error("Replay requires headless physics with cameras disabled.")
simulation_app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lerobot_bridge.granular_contract import load_staged_episode
from lerobot_bridge.staging import sha256_file
from wheel_loader_task import WHOLE_PILE_TRANSFER_TASK_ID
from wheel_loader_task.whole_pile_transfer_env import WholePileContinuation160EnvCfg


def main():
    manifest, arrays = load_staged_episode(args.staging_dir)
    cfg = WholePileContinuation160EnvCfg()
    cfg.seed = 42
    cfg.sim.device = args.device
    cfg.expert_later_retry_entry_offset_m = -0.20
    cfg.expert_stage_later_load = True
    cfg.expert_lift_before_curl = True
    cfg.expert_later_cleanup_scoops = True
    cfg.expert_seam_roll_third_scoop = True
    cfg.expert_seam_roll_fourth_scoop = True
    cfg.expert_pile_selected_cut = True
    env = gym.make(WHOLE_PILE_TRANSFER_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = False
    maximum_state_error = 0.0
    maximum_action_error = 0.0
    first_state_mismatch = None
    executed = 0
    try:
        np.random.seed(42)
        torch.manual_seed(42)
        env.reset(seed=42)
        with torch.inference_mode():
            for index, stored_action in enumerate(arrays["action"]):
                raw = task._get_state_observation()[0].cpu().numpy()
                state_error = float(np.max(np.abs(raw - arrays["sim.privileged_state"][index])))
                maximum_state_error = max(maximum_state_error, state_error)
                if state_error > 1e-3 and first_state_mismatch is None:
                    first_state_mismatch = index
                # Recompute the supervisor's phase/actuator scheduling, then
                # execute the recorded command on the physical scene.
                proposed = task.state_feedback_expert_action()
                maximum_action_error = max(maximum_action_error, float(np.max(np.abs(proposed[0].cpu().numpy() - stored_action))))
                action = torch.as_tensor(stored_action, device=task.device).unsqueeze(0)
                task._expert_actions.copy_(action)
                _, _, terminated, truncated, extras = env.step(action)
                executed = index + 1
                if executed % 900 == 0:
                    print(f"Granular replay {executed}/{len(arrays['action'])}, maximum state error {maximum_state_error:.3g}", flush=True)
                if bool((terminated | truncated)[0]):
                    break
            metrics = extras["task_metrics"]
            stable_count = int(extras["whole_pile"]["stable_in_receiver"][0].sum())
            completed = int(metrics["completed_cycles"][0])
            safe = not any(bool(metrics[key][0]) for key in (
                "wheel_material_contact_violation", "hopper_safety_violation", "out_of_bounds"
            ))
    finally:
        env.close()
    passed = (executed == manifest["samples"] and maximum_state_error <= 1e-3
              and maximum_action_error <= 1e-4 and completed == 4
              and stable_count == manifest["cycles"][-1]["stable_delivered"] and safe)
    report = {
        "schema": "wheel_loader_granular_replay_v1", "passed": passed,
        "control_steps": executed, "maximum_privileged_state_error": maximum_state_error,
        "maximum_supervisor_action_error": maximum_action_error,
        "first_state_mismatch_sample": first_state_mismatch,
        "staging_manifest_sha256": sha256_file(args.staging_dir / "manifest.json"),
        "replay_source_sha256": sha256_file(Path(__file__)),
        "completed_cycles": completed, "stable_delivered": stable_count, "safe": safe,
        "headless": True, "cameras_enabled": False, "training_started": False, "resources": {},
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not passed:
        raise RuntimeError("Granular camera-free replay did not meet the physical/data gate.")


try:
    main()
except Exception as error:
    if not args.report.exists():
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({"passed": False, "error": str(error), "resources": {}}) + "\n")
    traceback.print_exc()
    raise
finally:
    simulation_app.close()
