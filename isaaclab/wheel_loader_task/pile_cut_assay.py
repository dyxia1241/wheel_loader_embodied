"""Paired source-position experiment with a shared 80-second transfer budget."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import torch

from .pile_cut_selection import source_support_height
from .pile_scoop_expert import PileScoopExpert
from .single_scoop_snapshot import read_snapshot, restore_snapshot, save_snapshot, write_snapshot
from .wheel_loader_granular_multicycle_env import EXPERT_PHASE_NAMES


def prepare_fixture(env, task, original: dict, shift: float) -> dict:
    """Translate uncredited material before the trial and let it settle under gravity."""
    task.seam_roll_result = None
    shifted = copy.deepcopy(original)
    active = ~shifted["task_tensors"]["_credited_delivery"][0]
    pose = shifted["physics"]["particle_pose"][0]
    for particle_id in active.nonzero().flatten().tolist():
        old_x = float(pose[particle_id, 0])
        new_x = old_x + shift
        pose[particle_id, 0] = new_x
        pose[particle_id, 2] += source_support_height(new_x) - source_support_height(old_x)
    shifted["physics"]["particle_com_velocity"][0, active] = 0
    restore_snapshot(task, shifted)
    joints = task.loader.data.joint_pos.torch
    hold = task._targets_to_actions(
        joints.new_zeros(1), joints[:, task.boom_joint_ids[0]], joints[:, task.bucket_joint_ids[0]],
        steering=joints[:, task.steering_joint_ids[0]],
    )
    for _ in range(round(2.0 / task.step_dt)):
        _, _, terminated, truncated, _ = env.step(hold)
        if bool((terminated | truncated)[0]):
            raise RuntimeError(f"Fixture settling terminated for shift {shift}.")
    # Reuse the identical initial vehicle state in every fixture. Particle
    # placement is part of setup only, and is never changed during a rollout.
    settled = copy.deepcopy(original)
    settled["physics"]["particle_pose"] = task.cubes.data.body_link_pose_w.torch.detach().cpu().clone()
    settled["physics"]["particle_com_velocity"] = task.cubes.data.body_com_vel_w.torch.detach().cpu().clone()
    restore_snapshot(task, settled)
    task._compute_task_state()
    task._compute_feed_state()
    task._compute_hopper_state()
    task._compute_hopper_clearance()
    return save_snapshot(task)


def run_trial(env, task, fixture: dict, arm: str) -> dict:
    task.seam_roll_result = None
    restore_snapshot(task, fixture)
    torch.testing.assert_close(task.loader.data.root_link_pose_w.torch.cpu(), fixture["physics"]["root_pose"], rtol=0, atol=1e-5)
    torch.testing.assert_close(task.cubes.data.body_link_pose_w.torch.cpu(), fixture["physics"]["particle_pose"], rtol=0, atol=1e-5)
    expert = PileScoopExpert(task, select_endpoint=arm == "pile_selected")
    selection = expert.selection
    target = expert.target_x_m
    controller = expert.controller
    initial_delivery = task._stable_delivery_steps[0] >= task._delivery_hold_steps_required
    initial_delivery = initial_delivery.clone()
    initial_root = task.loader.data.root_link_pose_w.torch[0].tolist()
    action_hash = hashlib.sha256()
    scoop_steps = expert.scoop_steps
    lift_steps = expert.lift_steps
    budget_steps = round(80.0 / task.step_dt)
    previous_stage = None
    trace = []
    handoff = None
    completion_step = None
    hold = None
    stop_reason = "fixed_budget_exhausted"

    for step in range(1, budget_steps + 1):
        if step <= scoop_steps + lift_steps:
            action = expert.action(step - 1)
            assert action is not None
            stage = expert.stage
        else:
            if handoff is None:
                assert expert.action(step - 1) is None
                handoff = expert.result
                assert handoff is not None
                if not handoff["accepted"]:
                    stop_reason = "insufficient_retained_load"
                    step -= 1
                    break
                task.seam_roll_result = {"trip": 3, "dump_clearance_m": float(task.cfg.expert_receiver_clearance_dump_m)}
                task._advance_expert_phase(task._cycle_count == 2, 8, task.episode_length_buf)
            if hold is None:
                action = task.state_feedback_expert_action()
                stage = EXPERT_PHASE_NAMES[int(task._expert_phase[0])]
            else:
                action = hold
                stage = "completed_hold"

        # The native route interpolates from this buffer at the handoff.
        # Keep it synchronized with every action executed by the scoop arm.
        task._expert_actions.copy_(action)
        action_hash.update(action.detach().cpu().numpy().tobytes())
        _, _, terminated, truncated, extras = env.step(action)
        safety = extras["task_metrics"]
        pile = extras["whole_pile"]
        if bool((terminated | truncated)[0]):
            stop_reason = "environment_terminated"
            break
        if stage != previous_stage or step % 90 == 0:
            trace.append({
                "step": step, "stage": stage,
                "stable_delivered": int(pile["stable_in_receiver"][0].sum()),
                "contained_proxy": int(task._contained_count[0]),
                "lip_before_action_xyz_m": [controller.lip_x, controller.lip_y, controller.lip_height_m]
                if step <= scoop_steps else None,
                "tracked_particles": [
                    {"id": particle_id, "xyz_m": pile["positions"][0, particle_id].tolist(),
                     "in_bucket": bool(pile["in_bucket"][0, particle_id]),
                     "stable_delivered": bool(pile["stable_in_receiver"][0, particle_id])}
                    for particle_id in (handoff["metrics"]["stable_retained_ids"] if handoff else [])
                ],
            })
        previous_stage = stage
        if int(safety["completed_cycles"][0]) == 3 and completion_step is None:
            completion_step = step
            joints = task.loader.data.joint_pos.torch
            hold = task._targets_to_actions(
                joints.new_zeros(1), joints[:, task.boom_joint_ids[0]], joints[:, task.bucket_joint_ids[0]],
                steering=joints[:, task.steering_joint_ids[0]],
            )

    stable = pile["stable_in_receiver"][0]
    delivered_ids = (stable & ~initial_delivery).nonzero().flatten().tolist()
    retained_ids = handoff["transport_retained_ids"] if handoff else []
    flags = {key: bool(safety[key][0]) for key in (
        "wheel_material_contact_violation", "hopper_safety_violation", "out_of_bounds"
    )}
    return {
        "arm": arm, "cut_target_x_m": target, "selection": selection,
        "initial_vehicle_pose": initial_root, "budget_seconds": 80.0,
        "simulated_seconds": round(step * task.step_dt, 4),
        "completion_seconds": round(completion_step * task.step_dt, 4) if completion_step else None,
        "stop_reason": stop_reason, "completed_trip": completion_step is not None,
        "new_stable_delivery_ids": delivered_ids, "new_stable_delivery_count": len(delivered_ids),
        "same_ids_retained_and_delivered": sorted(set(delivered_ids).intersection(retained_ids)),
        "previous_delivery_preserved": bool(stable[initial_delivery].all()),
        "safety": flags, "handoff": handoff, "action_sha256": action_hash.hexdigest(), "trace": trace,
    }


def run_experiment(
    env, task, checkpoint_dir: Path, output_dir: Path, shifts: list[float], fixture_dir: Path | None = None,
    policy: str | None = None,
) -> dict:
    path = checkpoint_dir / "after_two_unloads.pt"
    original = read_snapshot(path)
    if int(original["task_tensors"]["episode_length_buf"][0]) != 7168:
        raise ValueError("Expected the validated third-cut checkpoint at step 7168.")
    env.step(task.state_feedback_expert_action())
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    for case_index, shift in enumerate(shifts):
        fixture_path = output_dir / f"source_shift_{shift:.2f}.pt"
        if fixture_dir is None:
            fixture = prepare_fixture(env, task, original, shift)
        else:
            fixture = read_snapshot(fixture_dir / fixture_path.name)
            torch.testing.assert_close(fixture["physics"]["root_pose"], original["physics"]["root_pose"], rtol=0, atol=0)
        write_snapshot(fixture_path, fixture)
        rows = []
        arms = ("fixed", "pile_selected") if case_index % 2 == 0 else ("pile_selected", "fixed")
        if policy is not None:
            arms = (policy,)
        for arm in arms:
            trial = run_trial(env, task, fixture, arm)
            rows.append(trial)
            retained = trial["handoff"]["metrics"]["stable_retained_count"] if trial["handoff"] else 0
            print(f"Shift {shift:.2f}/{arm}: target={trial['cut_target_x_m']:.3f}, "
                  f"retained={retained}, delivered={trial['new_stable_delivery_count']}, "
                  f"safe={not any(trial['safety'].values())}", flush=True)
            progress = {"source_shift_m": shift, "trials": rows}
            (output_dir / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")
        source_fixture = fixture_dir / fixture_path.name if fixture_dir else fixture_path
        cases.append({
            "source_shift_m": shift, "fixture": str(fixture_path),
            "fixture_sha256": hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
            "source_fixture_sha256": hashlib.sha256(source_fixture.read_bytes()).hexdigest(),
            "trials": rows,
        })
    totals = {}
    for arm in ("fixed", "pile_selected"):
        trials = [trial for case in cases for trial in case["trials"] if trial["arm"] == arm]
        totals[arm] = {
            "trials": len(trials),
            "stable_delivered_particles": sum(trial["new_stable_delivery_count"] for trial in trials),
            "safe_successful_transfers": sum(
                trial["completed_trip"] and trial["previous_delivery_preserved"]
                and not any(trial["safety"].values())
                and len(trial["same_ids_retained_and_delivered"]) >= trial["handoff"]["required_particles"]
                for trial in trials
            ),
            "unsafe_trials": sum(any(trial["safety"].values()) for trial in trials),
        }
    return {
        "source_checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "cases": cases,
        "totals": totals,
        "input": "privileged_particle_positions",
        "reused_fixture_directory": str(fixture_dir) if fixture_dir else None,
        "policy_filter": policy,
        "controlled_change": "longitudinal_cut_endpoint",
        "protocol": {
            "single_scoop_budget_seconds": 80.0,
            "scoop_seconds": 14.0,
            "shared_transport_lift_seconds": 4.0,
            "fixture_settle_seconds": 2.0,
            "retry_attempts": 0,
            "fixed_cut_target_x_m": 7.56,
            "selection_front_quantile": 0.20,
            "selection_loading_distance_m": 0.58,
            "cut_target_bounds_m": [7.30, 8.10],
        },
        "setup": "Shift source material along the fixed slope, settle for 2 seconds, restore the identical vehicle state.",
        "restore_limit": "PhysX contact warm-start state is unavailable. Paired arms restore identical observable state.",
    }
