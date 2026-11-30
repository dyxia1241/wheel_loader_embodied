#!/usr/bin/env python3
"""Replay the original sloped yard and compare isolated scoops at fixed checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


SEED = 42
ASSET_DIGEST = "70b8127a81525f74"
CHECKPOINTS = {615: ("thick_bank", 0), 7168: ("after_two_unloads", 2)}
TRIAL_STEPS = 900
ARMS = ("baseline", "nominal", "deeper", "floor_roll", "baseline_repeat")
REFERENCE_COMPLETIONS = {
    2439: (1, 6, "9ef3ecf7ec691e6993e5d9397e9cdbb43205b445fdae4b88d9100da5ea3df8a0"),
    5967: (2, 10, "0abc46a01d797fb02e8b4034dc25536739f844d78d1ee8b9f0d9b61c9ab0762b"),
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=("capture", "compare", "verify-transfer", "adapt-cut"))
parser.add_argument("--checkpoints", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--source-shift", action="append", type=float, choices=(0.0, 0.30, 0.60))
parser.add_argument("--fixture-dir", type=Path)
parser.add_argument("--policy", choices=("fixed", "pile_selected"))
parser.add_argument("--case", choices=tuple(case for case, _ in CHECKPOINTS.values()))
parser.add_argument("--arm", action="append", choices=(*ARMS, "clearance_roll", "seam_roll"))
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=False, livestream=0)
args = parser.parse_args()
if not args.headless or args.enable_cameras or args.livestream or args.device != "cuda:0":
    parser.error("The assay requires headless CUDA, one environment, and no cameras.")
if os.environ.get("GRANULAR_ASSET_DIGEST_OVERRIDE") != ASSET_DIGEST:
    parser.error(f"The replay requires granular asset {ASSET_DIGEST}.")
if args.mode != "compare" and (args.case or args.arm):
    parser.error("Case and arm filters only apply to comparisons.")
if (args.source_shift or args.fixture_dir or args.policy) and args.mode != "adapt-cut":
    parser.error("Source shifts only apply to adapt-cut.")

simulation_app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wheel_loader_task import WHOLE_PILE_TRANSFER_TASK_ID
from wheel_loader_task.wheel_loader_granular_multicycle_env import EXPERT_PHASE_NAMES
from wheel_loader_task.whole_pile_transfer_env import WholePileContinuation160EnvCfg


def write_report(payload: dict) -> None:
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(args.report.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.report)


def action_bytes(action: torch.Tensor) -> bytes:
    return action.detach().cpu().to(torch.float32).numpy().tobytes()


def capture(env, task) -> dict:
    from wheel_loader_task.single_scoop_snapshot import save_snapshot, write_snapshot

    hasher = hashlib.sha256()
    checkpoints = []
    completions = []
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    for step in range(1, max(CHECKPOINTS) + 1):
        action = task.state_feedback_expert_action()
        hasher.update(action_bytes(action))
        _, _, terminated, truncated, extras = env.step(action)
        if bool((terminated | truncated)[0]):
            raise RuntimeError(f"Native replay ended prematurely at step {step}.")
        if step % 900 == 0:
            print(f"Replay step {step}/{max(CHECKPOINTS)}", flush=True)
        if step in REFERENCE_COMPLETIONS:
            expected = REFERENCE_COMPLETIONS[step]
            actual = (
                int(task._cycle_count[0]),
                int(extras["whole_pile"]["stable_in_receiver"][0].sum()),
                hasher.hexdigest(),
            )
            if actual != expected:
                raise RuntimeError(f"Native replay mismatch at step {step}: {actual} != {expected}")
            completions.append({
                "step": step, "cycles": actual[0], "delivered": actual[1], "action_sha256": actual[2]
            })
            print(f"Matched native trip {actual[0]} with {actual[1]} delivered", flush=True)
        if step in CHECKPOINTS:
            label, expected_cycles = CHECKPOINTS[step]
            phase = int(task._expert_phase[0])
            completed_cycles = int(task._cycle_count[0])
            if phase != 1 or completed_cycles != expected_cycles:
                raise RuntimeError(f"Unexpected {label} boundary: phase {phase}, trips {completed_cycles}")
            path = args.checkpoints / f"{label}.pt"
            write_snapshot(path, save_snapshot(task))
            checkpoints.append({
                "case": label,
                "step": step,
                "phase": EXPERT_PHASE_NAMES[phase],
                "completed_cycles": completed_cycles,
                "action_sha256": hasher.hexdigest(),
                "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "file": path.name,
            })
            print(f"Saved {label} before its first cut, step {step}", flush=True)
    return {"checkpoints": checkpoints, "matched_reference_completions": completions}


def run_trial(env, task, arm: str) -> dict:
    from wheel_loader_task.single_scoop_controller import LipScoopController
    from wheel_loader_task.single_scoop_metrics import MIN_CHASSIS_RETREAT_M, ScoopMetrics

    controller = None if arm.startswith("baseline") else LipScoopController(task, variant=arm)
    metrics = ScoopMetrics(task)
    hasher = hashlib.sha256()
    trace = []
    previous_stage = None
    reversing = False
    first_withdrawal_threshold = None
    steps = 0
    extras = task.extras
    stop_reason = "step_limit"
    metrics.update("start")

    for step in range(1, TRIAL_STEPS + 1):
        if controller is None:
            action = task.state_feedback_expert_action()
            phase = int(task._expert_phase[0])
            stage = EXPERT_PHASE_NAMES[phase]
            if phase in (4, 5, 6):
                stop_reason = "first_scoop_requested_retry"
                break
            if phase >= 9:
                stop_reason = "baseline_withdrawal_complete"
                break
            metric_stage = "reverse" if phase == 8 else stage
        else:
            action = controller.action(step - 1)
            stage = controller.stage
            metric_stage = "reverse" if stage == "retreat" else stage
        if metric_stage == "reverse" and not reversing:
            metrics.update("reverse")
        reversing = metric_stage == "reverse"
        hasher.update(action_bytes(action))

        _, _, terminated, truncated, extras = env.step(action)
        steps = step
        if bool((terminated | truncated)[0]):
            # DirectRLEnv may already have reset the physical buffers.
            stop_reason = "environment_terminated"
            break
        metrics.update(metric_stage)
        if first_withdrawal_threshold is None and metrics.withdrawal_distance_m >= MIN_CHASSIS_RETREAT_M:
            measured = metrics.summary()
            first_withdrawal_threshold = {
                "step": step,
                "distance_m": measured["withdrawal_distance_m"],
                "retained_ids": measured["stable_retained_ids"],
            }
        if stage != previous_stage or step % 30 == 0:
            row = {
                "step": step,
                "stage": stage,
                "contained_proxy": int(task._contained_count[0]),
                "action": action[0].tolist(),
            }
            if controller is not None:
                row["before_action"] = {
                    "lip_x_m": round(controller.lip_x, 4),
                    "lip_y_m": round(controller.lip_y, 4),
                    "lip_clearance_m": round(controller.lip_clearance_m, 4),
                    "plate_pitch_rad": round(controller.plate_pitch_rad, 4),
                    "inboard_proxy": controller.inboard_count,
                    "wheel_clearance_ahead_m": round(controller.wheel_clearance_ahead_m, 4),
                }
                if arm in ("floor_roll", "clearance_roll", "seam_roll"):
                    row["before_action"].update(
                        floor_clearance_m=round(controller.floor_clearance_m, 4),
                        floor_nose_x_m=round(controller.floor_nose_x, 4),
                    )
            trace.append(row)
            previous_stage = stage
        if controller is not None and stage == "hold" and step >= round(14.0 / task.step_dt):
            stop_reason = "controller_hold_complete"
            break
    safety = extras.get("task_metrics", {})
    return {
        "arm": arm,
        "steps": steps,
        "seconds": round(steps * task.step_dt, 3),
        "stop_reason": stop_reason,
        "action_sha256": hasher.hexdigest(),
        "wheel_material_contact": bool(safety.get("wheel_material_contact_violation", [False])[0]),
        "max_wheel_envelope_particles": int(safety.get("max_wheel_material_contact_particle_count", [0])[0]),
        "hopper_safety_violation": bool(safety.get("hopper_safety_violation", [False])[0]),
        "out_of_bounds": bool(safety.get("out_of_bounds", [False])[0]),
        "first_withdrawal_threshold": first_withdrawal_threshold,
        "stages": trace,
        "metrics": metrics.summary(),
    }


def compare(env, task) -> dict:
    from wheel_loader_task.single_scoop_snapshot import read_snapshot, restore_snapshot

    # DirectRLEnv creates reward_buf and step-only buffers on its first tick.
    # All simulated state and counters at that tick are overwritten by restore.
    env.step(task.state_feedback_expert_action())
    cases = []
    for checkpoint_step, (case, _) in CHECKPOINTS.items():
        if args.case and args.case != case:
            continue
        path = args.checkpoints / f"{case}.pt"
        snapshot = read_snapshot(path)
        observed_step = int(snapshot["task_tensors"]["episode_length_buf"][0])
        if observed_step != checkpoint_step:
            raise ValueError(f"Unexpected step {observed_step} in {path}.")
        trials = []
        for arm in args.arm or ARMS:
            restore_snapshot(task, snapshot)
            torch.testing.assert_close(
                task.loader.data.root_link_pose_w.torch.cpu(), snapshot["physics"]["root_pose"], rtol=0, atol=1e-5
            )
            torch.testing.assert_close(
                task.cubes.data.body_link_pose_w.torch.cpu(), snapshot["physics"]["particle_pose"], rtol=0, atol=1e-5
            )
            trial = run_trial(env, task, arm)
            trials.append(trial)
            metrics = trial["metrics"]
            print(f"{case}/{arm}: lifted={metrics['qualified_lift_peak_count']} "
                  f"retained={metrics['stable_retained_count']} stop={trial['stop_reason']}", flush=True)
        cases.append({
            "case": case,
            "checkpoint_step": checkpoint_step,
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "trials": trials,
        })
    return {
        "cases": cases,
        "restore_scope": "Observable physics, controller state and RNG. PhysX contact warm-start caches are not serialized.",
    }


def verify_transfer(env, task) -> dict:
    from wheel_loader_task.single_scoop_snapshot import read_snapshot, restore_snapshot

    env.step(task.state_feedback_expert_action())
    path = args.checkpoints / "after_two_unloads.pt"
    snapshot = read_snapshot(path)
    restore_snapshot(task, snapshot)
    start_step = int(task.episode_length_buf[0])
    initial_delivery = task.extras["whole_pile"]["stable_in_receiver"][0].clone()
    if start_step != 7168 or int(task._cycle_count[0]) != 2 or int(initial_delivery.sum()) != 10:
        raise RuntimeError("Third-scoop validation requires the original step-7168 checkpoint.")

    trace = []
    particle_trace = []
    previous_phase = None
    handoff = None
    tracked_ids = []
    previous_particle_flags = None
    stop_reason = "step_limit"
    for step in range(1, 2401):
        action = task.state_feedback_expert_action()
        phase = int(task._expert_phase[0])
        if handoff is None and task.seam_roll_result is not None:
            handoff = task.seam_roll_result
            tracked_ids = handoff["metrics"]["stable_retained_ids"]
            print(f"Third-scoop handoff: {handoff['handoff']}; "
                  f"retained={tracked_ids}", flush=True)
        _, _, terminated, truncated, extras = env.step(action)
        safety = extras["task_metrics"]
        completed = int(safety["completed_cycles"][0])
        stable = extras["whole_pile"]["stable_in_receiver"][0]
        if tracked_ids:
            pile = extras["whole_pile"]
            flags = torch.stack((pile["in_bucket"][0, tracked_ids], pile["in_receiver"][0, tracked_ids],
                                 stable[tracked_ids]), dim=-1).tolist()
            if flags != previous_particle_flags or phase != previous_phase or step % 90 == 0:
                position = pile["positions"][0, tracked_ids].tolist()
                bucket_local = task._cube_bucket_local[0, tracked_ids].tolist()
                particle_trace.append({
                    "step": start_step + step,
                    "phase": EXPERT_PHASE_NAMES[phase],
                    "particles": [
                        {"id": particle_id, "in_bucket": state[0], "in_receiver": state[1],
                         "stable_delivery": state[2], "xyz_m": [round(v, 4) for v in xyz],
                         "bucket_local_xyz_m": [round(v, 4) for v in local]}
                        for particle_id, state, xyz, local in zip(tracked_ids, flags, position, bucket_local, strict=True)
                    ],
                })
                previous_particle_flags = flags
        if phase != previous_phase or step % 150 == 0:
            phase_name = EXPERT_PHASE_NAMES[phase]
            count = int(stable.sum())
            trace.append({"step": start_step + step, "phase": phase_name, "stable_delivered": count,
                          "completed_cycles": completed})
            previous_phase = phase
            print(f"Transfer step {step}: {phase_name}, trips={completed}, stable delivered={count}", flush=True)
        if bool((terminated | truncated)[0]):
            stop_reason = "environment_terminated"
            break
        if completed == 3:
            stop_reason = "third_trip_completed"
            break

    new_ids = (stable & ~initial_delivery).nonzero().flatten().tolist()
    retained = handoff["metrics"]["stable_retained_ids"] if handoff is not None else []
    retained_and_delivered = sorted(set(retained).intersection(new_ids))
    safety_flags = {
        name: bool(safety[name][0]) for name in (
            "wheel_material_contact_violation", "hopper_safety_violation", "out_of_bounds"
        )
    }
    passed = (
        stop_reason == "third_trip_completed"
        and handoff is not None
        and handoff["handoff"] == "reverse_clear"
        and len(retained_and_delivered) >= handoff["required_retained"]
        and bool(stable[initial_delivery].all())
        and not any(safety_flags.values())
    )
    return {
        "passed": passed,
        "stop_reason": stop_reason,
        "restored_step": start_step,
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "steps": step,
        "simulated_seconds_after_restore": round(step * task.step_dt, 3),
        "completed_cycles": completed,
        "stable_delivered": int(stable.sum()),
        "previous_delivery_preserved": bool(stable[initial_delivery].all()),
        "new_stable_delivery_ids": new_ids,
        "same_ids_retained_and_delivered": retained_and_delivered,
        "whole_pile_completed": bool(stable.all()),
        "safety": safety_flags,
        "handoff": handoff,
        "trace": trace,
        "particle_trace": particle_trace,
    }


@torch.inference_mode()
def run_assay() -> None:
    cfg = WholePileContinuation160EnvCfg()
    cfg.seed = SEED
    cfg.scene.num_envs = 1
    cfg.sim.device = args.device
    cfg.expert_later_retry_entry_offset_m = -0.20
    cfg.expert_stage_later_load = True
    cfg.expert_lift_before_curl = True
    cfg.expert_later_cleanup_scoops = True
    cfg.expert_seam_roll_third_scoop = args.mode == "verify-transfer"
    env = gym.make(WHOLE_PILE_TRANSFER_TASK_ID, cfg=cfg)
    try:
        task = env.unwrapped
        task.render_enabled = False
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        observation, _ = env.reset(seed=SEED)
        if observation["policy"].shape != (1, cfg.state_observation_dim):
            raise RuntimeError(f"Unexpected observation shape {observation['policy'].shape}.")
        if args.mode == "adapt-cut":
            from wheel_loader_task.pile_cut_assay import run_experiment
            result = run_experiment(
                env, task, args.checkpoints, args.report.parent,
                args.source_shift or [0.0, 0.30, 0.60], args.fixture_dir, args.policy,
            )
        else:
            run = {"capture": capture, "compare": compare, "verify-transfer": verify_transfer}[args.mode]
            result = run(env, task)
        write_report({
            "schema": "single_scoop_assay_v1",
            "mode": args.mode,
            "seed": SEED,
            "asset_digest": ASSET_DIGEST,
            "particle_count": cfg.particle_count,
            "num_envs": 1,
            "headless": True,
            "cameras": False,
            "training_started": False,
            "resources": {},
            **result,
        })
    finally:
        env.close()


if __name__ == "__main__":
    try:
        run_assay()
    finally:
        simulation_app.close()
