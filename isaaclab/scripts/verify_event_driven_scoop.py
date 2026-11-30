#!/usr/bin/env python3
"""Verify feedback-triggered lifting and delivery from one fixed source fixture."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--fixture", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=False, livestream=0)
args = parser.parse_args()
if not args.headless or args.enable_cameras or args.livestream:
    parser.error("Use one headless environment without cameras.")
simulation_app = AppLauncher(args).app

import gymnasium as gym
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
from lerobot_bridge.staging import sha256_file
from wheel_loader_task import WHOLE_PILE_TRANSFER_TASK_ID
from wheel_loader_task.event_driven_scoop_expert import EventDrivenScoopExpert
from wheel_loader_task.single_scoop_snapshot import read_snapshot, restore_snapshot
from wheel_loader_task.whole_pile_transfer_env import WholePileContinuation160EnvCfg


def main():
    cfg = WholePileContinuation160EnvCfg()
    cfg.seed = 42
    cfg.sim.device = args.device
    cfg.scene.num_envs = 1
    cfg.expert_later_retry_entry_offset_m = -.20
    cfg.expert_stage_later_load = True
    cfg.expert_lift_before_curl = True
    cfg.expert_later_cleanup_scoops = True
    env = gym.make(WHOLE_PILE_TRANSFER_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = False
    handoff, completion = None, None
    boom_at_handoff = None
    passed, reason = False, "delivery_budget_exhausted"
    flags = {key: False for key in ("wheel_material_contact_violation", "hopper_safety_violation", "out_of_bounds")}
    action_digest = hashlib.sha256()
    try:
        with torch.inference_mode():
            env.reset(seed=42)
            env.step(task.state_feedback_expert_action())
            restore_snapshot(task, read_snapshot(args.fixture))
            origin, cycles = int(task.episode_length_buf[0]), int(task._cycle_count[0])
            initial = set(task.extras["whole_pile"]["stable_in_receiver"][0].nonzero().flatten().tolist())
            if origin != 7168 or cycles != 2:
                raise ValueError("Use a registered after-two-unloads source fixture.")
            task._advance_expert_phase(task._cycle_count == cycles, 2, task.episode_length_buf)
            expert = EventDrivenScoopExpert(task)
            for index in range(round(80 / task.step_dt)):
                if handoff is None:
                    action = expert.action(index)
                    if action is None:
                        handoff = expert.result
                        boom_at_handoff = float(task.loader.data.joint_pos.torch[0, task.boom_joint_ids[0]])
                        if not handoff["accepted"]:
                            reason = "local_scoop_rejected"
                            break
                        if boom_at_handoff < cfg.expert_transport_boom_rad - .05:
                            reason = "transport_boom_not_ready"
                            break
                        task.seam_roll_result = {"trip": cycles + 1,
                            "dump_clearance_m": float(cfg.expert_receiver_clearance_dump_m)}
                        task._advance_expert_phase(task._cycle_count == cycles, 8, task.episode_length_buf)
                if handoff is not None:
                    action = task.state_feedback_expert_action()
                action_digest.update(action[0].cpu().numpy().tobytes())
                _, _, terminated, truncated, extras = env.step(action)
                safety = extras["task_metrics"]
                for key in flags:
                    flags[key] |= bool(safety[key][0])
                if any(flags.values()):
                    reason = "physical_safety_violation"
                    break
                if int(safety["completed_cycles"][0]) > cycles:
                    stable = set(extras["whole_pile"]["stable_in_receiver"][0].nonzero().flatten().tolist())
                    confirmed = set(handoff["transport_retained_ids"]).intersection(stable - initial)
                    passed = initial.issubset(stable) and len(confirmed) >= handoff["required_particles"]
                    completion = {"new_ids": sorted(stable - initial), "certified_delivered_ids": sorted(confirmed),
                        "lost_ids": sorted(initial - stable)}
                    reason = "event_lift_and_delivery_verified" if passed else "delivery_certificate_failed"
                    break
                if bool((terminated | truncated)[0]):
                    reason = "terminated_before_verified_delivery"
                    break
    finally:
        env.close()
    result = {"schema": "wheel_loader_event_driven_lift_canary_v1", "passed": passed,
        "stop_reason": reason, "fixture": str(args.fixture.resolve()), "fixture_sha256": sha256_file(args.fixture),
        "local_handoff": handoff, "boom_at_handoff_rad": boom_at_handoff,
        "completion": completion, "hard_safety_violations": flags,
        "action_sha256": action_digest.hexdigest(), "seed": 42, "num_envs": 1,
        "headless": True, "cameras_enabled": False, "training_started": False,
        "whole_pile_success": False, "from_initial_reset": False,
        "source_sha256": {str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in
            [Path(__file__)] + sorted((PROJECT_ROOT / "isaaclab/wheel_loader_task").glob("*.py"))}}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": passed, "stop_reason": reason,
        "lift_start_seconds": (handoff or {}).get("lift_start_seconds"), "completion": completion}), flush=True)


try:
    main()
except Exception as error:
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"passed": False, "error": str(error), "traceback": traceback.format_exc()}, indent=2) + "\n")
    raise
finally:
    simulation_app.close()
