#!/usr/bin/env python3
"""Test one bounded recovery from saved observable state, then verify delivery."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--cut-target", type=float, default=7.86)
parser.add_argument("--prepare-source-entry", action="store_true")
parser.add_argument("--adaptive-loading", action="store_true",
    help="Use the existing opt-in inboard-load feedback within the original cut guard.")
parser.add_argument("--loading-profile", choices=("baseline", "low-layer"), default="baseline")
parser.add_argument("--diagnostics", type=Path,
    help="Save small CPU arrays of material, bucket geometry and executed actions.")
parser.add_argument("--report", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=False)
args = parser.parse_args()
if not args.headless or args.enable_cameras or not 7.30 <= args.cut_target <= 8.10:
    parser.error("Use a headless camera-free probe and a guarded cut endpoint.")
if args.loading_profile == "low-layer" and not args.adaptive_loading:
    parser.error("The low-layer candidate requires explicit --adaptive-loading.")
simulation_app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch
from isaaclab.utils.math import quat_apply_inverse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
from lerobot_bridge.staging import sha256_file
from wheel_loader_task import WHOLE_PILE_TRANSFER_TASK_ID
from wheel_loader_task.pile_scoop_expert import PileScoopExpert
from wheel_loader_task.single_scoop_snapshot import read_snapshot, restore_snapshot
from wheel_loader_task.source_recovery_setup import SourceRecoverySetup
from wheel_loader_task.whole_pile_transfer_env import WholePileContinuation160EnvCfg


def main():
    cfg = WholePileContinuation160EnvCfg()
    cfg.seed = 42
    cfg.episode_length_s = 900.0
    cfg.sim.device = args.device
    cfg.expert_later_retry_entry_offset_m = -.20
    cfg.expert_stage_later_load = True
    cfg.expert_lift_before_curl = True
    cfg.expert_later_cleanup_scoops = True
    env = gym.make(WHOLE_PILE_TRANSFER_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = False
    handoff, completion = None, None
    stop_reason = "recovery_delivery_budget_exhausted"
    flags = {key: False for key in (
        "wheel_material_contact_violation", "hopper_safety_violation", "out_of_bounds")}
    source_paths = sorted((PROJECT_ROOT / "isaaclab/wheel_loader_task").glob("*.py")) + [Path(__file__)]
    source_hashes = {str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in source_paths}
    trace = []
    stages = []
    action_hash = hashlib.sha256()
    setup_result = None
    expert = None
    after_auto_reset = False

    def record(action, controller, label):
        action_hash.update(action[0].cpu().numpy().tobytes())
        if args.diagnostics is None:
            return
        bucket_position = task.loader.data.body_pos_w.torch[0, task.bucket_body_id]
        bucket_quat = task.loader.data.body_quat_w.torch[0, task.bucket_body_id]
        particles = task.cubes.data.body_pos_w.torch[0]
        relative = quat_apply_inverse(bucket_quat.expand(particles.shape[0], -1), particles - bucket_position)
        trace.append({
            "action": action[0].cpu().numpy().copy(),
            "particle_world": (particles - task.scene.env_origins[0]).cpu().numpy().copy(),
            "particle_bucket": relative.cpu().numpy().copy(),
            "bucket_position": (bucket_position - task.scene.env_origins[0]).cpu().numpy().copy(),
            "bucket_quaternion_xyzw": bucket_quat.cpu().numpy().copy(),
            "root_position": (task.loader.data.root_pos_w.torch[0] - task.scene.env_origins[0]).cpu().numpy().copy(),
            "wheel_position": (task.loader.data.body_pos_w.torch[0, task.wheel_body_ids] - task.scene.env_origins[0]).cpu().numpy().copy(),
            "control_geometry": np.array([controller.lip_x, controller.lip_y, controller.lip_clearance_m,
                controller.floor_clearance_m, controller.plate_pitch_rad, controller.inboard_count,
                controller.wheel_clearance_ahead_m], dtype=np.float32),
            "step": np.array(int(task.episode_length_buf[0]), dtype=np.int64),
        })
        stages.append(label)

    def update_safety(extras):
        for key in flags:
            flags[key] |= bool(extras["task_metrics"][key][0])
    try:
        with torch.inference_mode():
            env.reset(seed=42)
            env.step(task.state_feedback_expert_action())
            restore_snapshot(task, read_snapshot(args.checkpoint))
            initial_cycles = int(task._cycle_count[0])
            initial_ids = set(task.extras["whole_pile"]["stable_in_receiver"][0].nonzero().flatten().tolist())
            # Match the single transition hold in continuous recovery. Contact
            # warm-start caches are not serialized, so this remains a probe.
            env.step(task._expert_actions.clone())
            task._advance_expert_phase(task._cycle_count == initial_cycles, 2, task.episode_length_buf)
            if args.prepare_source_entry:
                setup = SourceRecoverySetup(task, args.cut_target)
                for setup_step in range(round(13.0 / task.step_dt)):
                    setup_action = setup.action(setup_step)
                    if setup_action is None:
                        setup_result = setup.result
                        break
                    record(setup_action, setup.edge, "setup_" + setup.edge.stage)
                    _, _, terminated, truncated, extras = env.step(setup_action)
                    update_safety(extras)
                    if bool((terminated | truncated)[0]) or any(flags.values()):
                        raise RuntimeError("Source recovery setup terminated the environment.")
                if setup_result is None or not setup_result["ready"]:
                    raise RuntimeError(f"Source recovery setup failed: {setup_result}")
                print(f"Source recovery setup: {setup_result}", flush=True)
            if args.loading_profile == "low-layer":
                from wheel_loader_task.low_layer_scoop_expert import LowLayerScoopExpert
                expert = LowLayerScoopExpert(task, cut_target_x_m=args.cut_target)
            else:
                expert = PileScoopExpert(task, cut_target_x_m=args.cut_target,
                    adaptive_loading=args.adaptive_loading)
            print(f"Recovery cut={expert.target_x_m:.3f}, lane={expert.selection['recovery_lane']}", flush=True)
            steps = 0
            for step in range(round(80 / task.step_dt)):
                if step < expert.scoop_steps + expert.lift_steps:
                    action = expert.action(step)
                else:
                    if handoff is None:
                        assert expert.action(step) is None
                        handoff = expert.result
                        if not handoff["accepted"]:
                            stop_reason = "local_scoop_rejected"
                            break
                        task.seam_roll_result = {"trip": initial_cycles + 1,
                            "dump_clearance_m": float(cfg.expert_receiver_clearance_dump_m)}
                        task._advance_expert_phase(task._cycle_count == initial_cycles, 8, task.episode_length_buf)
                    action = task.state_feedback_expert_action()
                record(action, expert.controller, expert.stage if handoff is None else "route")
                _, _, terminated, truncated, extras = env.step(action)
                steps += 1
                update_safety(extras)
                if bool((terminated | truncated)[0]):
                    after_auto_reset = True
                    stop_reason = "environment_terminated"
                    break
                if any(flags.values()):
                    stop_reason = "physical_safety_violation"
                    break
                stable_ids = set(extras["whole_pile"]["stable_in_receiver"][0].nonzero().flatten().tolist())
                if int(task._cycle_count[0]) > initial_cycles:
                    confirmed = set(handoff["transport_retained_ids"]).intersection(stable_ids - initial_ids)
                    completion = {"new_ids": sorted(stable_ids - initial_ids),
                                  "retained_and_delivered_ids": sorted(confirmed),
                                  "previous_delivery_preserved": initial_ids.issubset(stable_ids)}
                    stop_reason = "recovery_delivery_verified"
                    break
                if step % 300 == 0:
                    print(f"Recovery probe step={step} retained={expert.metrics.stable_retained_count}", flush=True)
            passed = (completion is not None and completion["previous_delivery_preserved"] and not any(flags.values())
                      and len(completion["retained_and_delivered_ids"]) >= handoff["required_particles"])
            if source_hashes != {str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in source_paths}:
                raise RuntimeError("Recovery source files changed during execution.")
            diagnostics = None
            if args.diagnostics is not None and trace:
                args.diagnostics.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(args.diagnostics, **{key: np.stack([row[key] for row in trace]) for key in trace[0]},
                    stage=np.asarray(stages), initial_delivered_ids=np.asarray(sorted(initial_ids), dtype=np.int64))
                diagnostics = {"path": str(args.diagnostics.resolve()), "sha256": sha256_file(args.diagnostics),
                    "rows": len(trace), "actor_input": False, "timing": "before_executed_action"}
            report = {"schema": "wheel_loader_local_recovery_probe_v1", "passed": passed,
                "from_initial_reset": False, "checkpoint_sha256": sha256_file(args.checkpoint),
                "source_sha256": source_hashes,
                "stop_reason": stop_reason, "initial_cycles": initial_cycles, "steps": steps,
                "simulated_seconds": steps * task.step_dt, "local_handoff": handoff,
                "completion": completion, "safety": flags, "whole_pile_completed": bool(stable_ids == set(range(160))),
                "recovery_setup": setup_result,
                "adaptive_loading": args.adaptive_loading,
                "loading_profile": args.loading_profile,
                "diagnostics": diagnostics,
                "terminal_snapshot_after_auto_reset": after_auto_reset,
                "training_started": False}
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    finally:
        env.close()


try:
    main()
except Exception as error:
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"passed": False, "error": str(error), "traceback": traceback.format_exc()}) + "\n")
    traceback.print_exc()
    raise
finally:
    simulation_app.close()
