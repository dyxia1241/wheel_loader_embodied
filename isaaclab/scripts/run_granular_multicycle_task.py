#!/usr/bin/env python3
"""Run one bounded headless V5 granular multi-cycle expert canary."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--particle-count", type=int, choices=(24, 80, 160), default=160)
parser.add_argument("--target-cycles", type=int, choices=(1, 2, 3))
parser.add_argument("--continue-after-two", action="store_true")
parser.add_argument("--earlier-toe-insert", action="store_true")
parser.add_argument("--stage-later-load", action="store_true")
parser.add_argument("--lift-before-curl", action="store_true")
parser.add_argument("--cleanup-scoops", action="store_true")
parser.add_argument("--cleanup-crowd", action="store_true")
parser.add_argument("--seam-roll-third-scoop", action="store_true")
parser.add_argument("--seam-roll-fourth-scoop", action="store_true")
parser.add_argument("--pile-selected-cut", action="store_true")
parser.add_argument("--repeat-pile-scoops", action="store_true")
parser.add_argument("--scoop-recovery", action="store_true")
parser.add_argument("--save-local-checkpoints", action="store_true")
parser.add_argument("--episode-seconds", type=float)
parser.add_argument("--max-productive-trips", type=int, default=8)
parser.add_argument("--no-delivery-seconds", type=float, default=180.0)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max-steps", type=int, default=4050)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--allow-failure", action="store_true")
parser.add_argument("--require-asset-geometry-match", action="store_true")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=False)
args_cli = parser.parse_args()
if args_cli.particle_count == 80 and args_cli.target_cycles in (2, 3):
    parser.error("The 80-particle profile supports one canary cycle.")
if args_cli.particle_count == 24 and args_cli.target_cycles is not None:
    parser.error("The 24-particle profile is scored by whole-pile delivery.")
if args_cli.continue_after_two and (args_cli.particle_count != 160 or args_cli.target_cycles is not None):
    parser.error("--continue-after-two requires the 160-particle scene and no fixed trip count.")
if args_cli.earlier_toe_insert and not args_cli.continue_after_two:
    parser.error("--earlier-toe-insert is an ablation of --continue-after-two.")
if args_cli.stage_later_load and not args_cli.continue_after_two:
    parser.error("--stage-later-load requires --continue-after-two.")
if args_cli.lift_before_curl and not args_cli.stage_later_load:
    parser.error("--lift-before-curl requires --stage-later-load.")
if args_cli.cleanup_scoops and not args_cli.stage_later_load:
    parser.error("--cleanup-scoops requires --stage-later-load.")
if args_cli.cleanup_crowd and not args_cli.cleanup_scoops:
    parser.error("--cleanup-crowd requires --cleanup-scoops.")
if args_cli.seam_roll_third_scoop and not args_cli.cleanup_scoops:
    parser.error("--seam-roll-third-scoop requires the 160-particle continuation with --cleanup-scoops.")
if args_cli.seam_roll_fourth_scoop and not args_cli.seam_roll_third_scoop:
    parser.error("--seam-roll-fourth-scoop requires --seam-roll-third-scoop.")
if args_cli.pile_selected_cut and not args_cli.seam_roll_third_scoop:
    parser.error("--pile-selected-cut requires --seam-roll-third-scoop.")
if args_cli.repeat_pile_scoops and not (args_cli.pile_selected_cut and args_cli.seam_roll_fourth_scoop):
    parser.error("--repeat-pile-scoops requires the validated pile-selected third/fourth prefix.")
if (args_cli.scoop_recovery or args_cli.save_local_checkpoints) and not args_cli.repeat_pile_scoops:
    parser.error("Recovery and local checkpoints require --repeat-pile-scoops.")
if args_cli.episode_seconds is not None and (
    not args_cli.repeat_pile_scoops or not 480.0 <= args_cli.episode_seconds <= 1800.0
):
    parser.error("--episode-seconds is a [480, 1800] second bounded continuation option.")
if args_cli.max_productive_trips < 5 or args_cli.no_delivery_seconds <= 0:
    parser.error("Continuation needs at least five trips and a positive stagnation budget.")

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import psutil
import torch
from isaaclab.utils.math import quat_apply


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from wheel_loader_task import (  # noqa: E402
    GRANULAR_MULTICYCLE_TASK_ID,
    WHOLE_PILE_TRANSFER_TASK_ID,
)
from wheel_loader_task.granular_asset_paths import asset_root  # noqa: E402
from wheel_loader_task.whole_pile_progress import TransferProgress  # noqa: E402
from wheel_loader_task.granular_multicycle_layout import (  # noqa: E402
    FEED_RAMP_CENTER,
    FEED_RAMP_SIZE,
    PICKUP_APRON_CENTER,
    PICKUP_APRON_SIZE,
    PICKUP_RECOVERY_FLOOR_CENTER,
    PICKUP_RECOVERY_FLOOR_SIZE,
    RESEARCH_BUCKET_WIDTH_M,
    SOURCE_HARDWARE_CLEARANCE_M,
    PARTICLE_MASS_KG,
    PARTICLE_SIDE_M,
    PARTICLE_TOTAL_MASS_KG,
    PARTICLE_TOTAL_VOLUME_M3,
    SOURCE_TO_COMPACT_HOPPER_M,
    SOURCE_TO_V4_HOPPER_M,
)
from wheel_loader_task.wheel_loader_granular_multicycle_env import (  # noqa: E402
    EXPERT_PHASE_NAMES,
)
from wheel_loader_task.wheel_loader_granular_multicycle_env_cfg import (  # noqa: E402
    WheelLoaderGranularCanary80EnvCfg,
    WheelLoaderGranularFeasibility160EnvCfg,
    WheelLoaderGranularMultiCycleEnvCfg,
)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def git_value(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def tensor_list(value: torch.Tensor) -> list:
    return value.detach().cpu().tolist()


def continuation_summary(report: dict, step_dt: float) -> dict:
    """Compare completed trips using their full duration, and bin the remaining pile."""
    trips = []
    cycles = report["cycles"]
    for i, completion in enumerate(report["cycle_trace"]):
        source = [entry for entry in report["phase_trace"] if entry["cycle"] == i]
        approach = next((entry["step"] for entry in source if entry["phase"] == 1), None)
        breakout = next((entry["step"] for entry in source if entry["phase"] == 8), None)
        duration = cycles["cycle_duration_s"][i]
        delivered = cycles["cycle_delivered_particles"][i]
        trips.append({
            "trip": i + 1,
            "delivered_particles": delivered,
            "cumulative_stable_particles": completion["cumulative_stable_particles"],
            "trip_seconds": round(duration, 2),
            "source_seconds": round((breakout - approach) * step_dt, 2)
            if approach is not None and breakout is not None else None,
            "delivered_particles_per_minute": round(60.0 * delivered / duration, 3),
        })
    front = PICKUP_RECOVERY_FLOOR_CENTER[0] - PICKUP_RECOVERY_FLOOR_SIZE[0] / 2
    apron_front = PICKUP_APRON_CENTER[0] - PICKUP_APRON_SIZE[0] / 2
    apron_rear = PICKUP_APRON_CENTER[0] + PICKUP_APRON_SIZE[0] / 2
    ramp_rear = FEED_RAMP_CENTER[0] + FEED_RAMP_SIZE[0] / 2
    half_width = PICKUP_APRON_SIZE[1] / 2
    remaining_by_region = dict.fromkeys(
        ("feed_ramp", "pickup_apron", "front_pocket", "yard", "bucket", "receiver_unsettled"), 0
    )
    for particle in report["whole_pile"]["undelivered_particles"]:
        x, y, _ = particle["position_xyz_m"]
        if particle["in_receiver"]:
            region = "receiver_unsettled"
        elif particle["in_bucket"]:
            region = "bucket"
        elif abs(y) > half_width or not front <= x <= ramp_rear:
            region = "yard"
        elif x < apron_front:
            region = "front_pocket"
        elif x <= apron_rear:
            region = "pickup_apron"
        else:
            region = "feed_ramp"
        particle["region"] = region
        remaining_by_region[region] += 1
    return {"trips": trips, "remaining_by_region": remaining_by_region}


def main() -> None:
    continuation = args_cli.continue_after_two
    whole_pile = args_cli.particle_count == 24 or continuation
    task_id = GRANULAR_MULTICYCLE_TASK_ID
    if whole_pile:
        from wheel_loader_task.whole_pile_transfer_env import (
            WholePileContinuation160EnvCfg,
            WholePileTransferEnvCfg,
        )

        cfg = WholePileContinuation160EnvCfg() if continuation else WholePileTransferEnvCfg()
        if args_cli.earlier_toe_insert:
            # The raised retry approach stalled short of the stock target.
            # Hand off to the existing low toe insertion while still moving.
            cfg.expert_later_retry_entry_offset_m = -0.20
        cfg.expert_stage_later_load = args_cli.stage_later_load
        cfg.expert_lift_before_curl = args_cli.lift_before_curl
        cfg.expert_later_cleanup_scoops = args_cli.cleanup_scoops
        if continuation:
            cfg.expert_seam_roll_third_scoop = args_cli.seam_roll_third_scoop
            cfg.expert_seam_roll_fourth_scoop = args_cli.seam_roll_fourth_scoop
            cfg.expert_pile_selected_cut = args_cli.pile_selected_cut
            cfg.expert_repeat_pile_scoops = args_cli.repeat_pile_scoops
            cfg.expert_repeat_scoop_recovery = args_cli.scoop_recovery
        if args_cli.cleanup_crowd:
            cfg.expert_later_crowd_s = 0.65
        task_id = WHOLE_PILE_TRANSFER_TASK_ID
    elif args_cli.particle_count == 80:
        cfg = WheelLoaderGranularCanary80EnvCfg()
    else:
        cfg = (
            WheelLoaderGranularFeasibility160EnvCfg()
            if args_cli.target_cycles == 2
            else WheelLoaderGranularMultiCycleEnvCfg()
        )
    if args_cli.target_cycles is not None:
        cfg.target_cycles = args_cli.target_cycles
    if args_cli.episode_seconds is not None:
        cfg.episode_length_s = args_cli.episode_seconds
    required_steps = round(cfg.episode_length_s / (cfg.sim.dt * cfg.decimation))
    if args_cli.max_steps < 300 or args_cli.max_steps > required_steps:
        raise ValueError(f"--max-steps must lie in [300, {required_steps}].")
    cfg.seed = args_cli.seed
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device

    from audit_granular_asset_geometry import audit
    geometry_audit = audit(Path(cfg.scene.loader.spawn.usd_path), RESEARCH_BUCKET_WIDTH_M)
    geometry_report = args_cli.report.with_name(args_cli.report.stem + "_asset_geometry.json")
    geometry_report.parent.mkdir(parents=True, exist_ok=True)
    geometry_report.write_text(json.dumps(geometry_audit, indent=2) + "\n")
    if args_cli.require_asset_geometry_match and not geometry_audit["passed"]:
        raise RuntimeError("Loaded asset geometry does not match the research task; see asset geometry report.")

    process = psutil.Process()
    peak_rss = process.memory_info().rss
    started = time.perf_counter()
    env = gym.make(task_id, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = False
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)
    observation, _ = env.reset(seed=args_cli.seed)
    if observation["policy"].shape != (1, cfg.state_observation_dim):
        raise RuntimeError(f"Unexpected V5 observation shape: {observation['policy'].shape}")

    phase_trace: list[dict] = []
    cycle_trace: list[dict] = []
    last_phase = -1
    last_cycle = 0
    action_hasher = hashlib.sha256()
    final_metrics: dict[str, torch.Tensor] = {}
    final_pile: dict[str, torch.Tensor] = {}
    seam_roll_results: dict[int, dict] = {}
    fourth_particle_trace: list[dict] = []
    fourth_previous_sample = None
    previous_delivery_ids: set[int] = set()
    progress = TransferProgress(cfg.particle_count, args_cli.max_productive_trips, args_cli.no_delivery_seconds)
    source_paths = sorted((PROJECT_ROOT / "isaaclab/wheel_loader_task").glob("*.py")) + [Path(__file__),
        Path(__file__).with_name("audit_granular_asset_geometry.py")]
    source_hashes = {str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in source_paths}
    termination_reason = "runner_limit"
    steps = 0
    try:
        with torch.inference_mode():
            for steps in range(1, args_cli.max_steps + 1):
                action = task.state_feedback_expert_action()
                if args_cli.seam_roll_third_scoop and task.seam_roll_result is not None:
                    result = task.seam_roll_result
                    trip = result["trip"]
                    if trip not in seam_roll_results or result.get("attempt") != seam_roll_results[trip].get("attempt"):
                        seam_roll_results[trip] = result
                        print(f"Trip {trip} scoop attempt {result.get('attempt', 1)}: {result['handoff']}, "
                              f"retained IDs {result['metrics']['stable_retained_ids']}", flush=True)
                        if args_cli.save_local_checkpoints:
                            from wheel_loader_task.single_scoop_snapshot import save_snapshot, write_snapshot
                            checkpoint = args_cli.report.parent / "checkpoints" / f"trip_{trip}_attempt_{result.get('attempt', 1)}.pt"
                            checkpoint.parent.mkdir(parents=True, exist_ok=True)
                            write_snapshot(checkpoint, save_snapshot(task))
                action_hasher.update(
                    action.detach().cpu().to(torch.float32).numpy().tobytes()
                )
                phase = int(task._expert_phase[0].item())
                if (
                    phase != last_phase
                    or (phase == 1 and steps % 30 == 0)
                    or (phase in (2, 3, 6, 7) and steps % 15 == 0)
                    or (phase == 9 and steps % 30 == 0)
                    or (phase == 10 and steps % 60 == 0)
                    or (phase in (14, 15, 16) and steps % 30 == 0)
                ):
                    root = task.loader.data.root_pos_w.torch[0] - task.scene.env_origins[0]
                    bucket = (
                        task.loader.data.body_pos_w.torch[0, task.bucket_body_id]
                        - task.scene.env_origins[0]
                    )
                    front_forward = quat_apply(
                        task.loader.data.body_quat_w.torch[
                            0, task.front_chassis_body_id
                        ].unsqueeze(0),
                        torch.tensor(
                            ((1.0, 0.0, 0.0),), device=task.device
                        ),
                    )[0]
                    rear_forward = quat_apply(
                        task.loader.data.root_quat_w.torch[0].unsqueeze(0),
                        torch.tensor(
                            ((1.0, 0.0, 0.0),), device=task.device
                        ),
                    )[0]
                    contained_mask = task._contained[0]
                    bucket_local = task._cube_bucket_local[0]
                    if bool(contained_mask.any().item()):
                        contained_centroid = (
                            task._cube_positions[0, contained_mask]
                            - task.scene.env_origins[0]
                        ).mean(dim=0)
                        centroid_value = [
                            round(float(value), 4) for value in contained_centroid
                        ]
                        contained_bucket_local = bucket_local[contained_mask]
                        contained_local_bounds = {
                            "min": [
                                round(float(value), 4)
                                for value in contained_bucket_local.min(dim=0).values
                            ],
                            "mean": [
                                round(float(value), 4)
                                for value in contained_bucket_local.mean(dim=0)
                            ],
                            "max": [
                                round(float(value), 4)
                                for value in contained_bucket_local.max(dim=0).values
                            ],
                        }
                    else:
                        centroid_value = None
                        contained_local_bounds = None
                    near_bucket_mask = (
                        (bucket_local[:, 0] >= -0.50)
                        & (bucket_local[:, 0] <= 2.60)
                        & (torch.abs(bucket_local[:, 1]) <= 1.10)
                        & (bucket_local[:, 2] >= -1.00)
                        & (bucket_local[:, 2] <= 1.00)
                        & (~task._credited_delivery[0])
                    )
                    near_bucket_local = bucket_local[near_bucket_mask]
                    if near_bucket_local.shape[0] > 0:
                        near_bucket_local_bounds = {
                            "min": [
                                round(float(value), 4)
                                for value in near_bucket_local.min(dim=0).values
                            ],
                            "mean": [
                                round(float(value), 4)
                                for value in near_bucket_local.mean(dim=0)
                            ],
                            "max": [
                                round(float(value), 4)
                                for value in near_bucket_local.max(dim=0).values
                            ],
                        }
                    else:
                        near_bucket_local_bounds = None
                    capture_candidate_base = (
                        task._contained[0]
                        & (
                            bucket_local[:, 0]
                            >= task.cfg.capture_core_local_x_range[0]
                        )
                        & (
                            bucket_local[:, 0]
                            <= task.cfg.capture_core_local_x_range[1]
                        )
                        & (
                            torch.abs(bucket_local[:, 1])
                            <= task.cfg.capture_core_abs_y_max
                        )
                        & (~task._credited_delivery[0])
                    )
                    capture_height_counts = {
                        f"z_ge_{str(threshold).replace('-', 'm').replace('.', 'p')}": int(
                            (
                                capture_candidate_base
                                & (bucket_local[:, 2] >= threshold)
                            ).sum().item()
                        )
                        for threshold in (-0.40, -0.30, -0.20, -0.12, 0.0)
                    }
                    source_count, pile_height = task._source_state()
                    phase_trace.append(
                        {
                            "step": steps,
                            "time_s": round((steps - 1) * task.step_dt, 4),
                            "cycle": int(task._cycle_count[0].item()),
                            "phase": phase,
                            "phase_name": EXPERT_PHASE_NAMES[phase],
                            "root_xy": [round(float(root[0]), 4), round(float(root[1]), 4)],
                            "front_heading_rad": round(
                                float(torch.atan2(front_forward[1], front_forward[0])),
                                4,
                            ),
                            "rear_heading_rad": round(
                                float(torch.atan2(rear_forward[1], rear_forward[0])),
                                4,
                            ),
                            "bucket_xyz": [round(float(value), 4) for value in bucket],
                            "contained_centroid_xyz": centroid_value,
                            "contained_bucket_local_bounds": contained_local_bounds,
                            "near_bucket_particles": int(
                                near_bucket_mask.sum().item()
                            ),
                            "near_bucket_local_bounds": near_bucket_local_bounds,
                            "receiver_clearance_m": round(
                                float(task._hopper_clearance[0]), 4
                            ),
                            "command_action": [
                                round(float(value), 4) for value in action[0]
                            ],
                            "root_linear_speed_mps": round(
                                float(
                                    torch.linalg.vector_norm(
                                        task.loader.data.root_lin_vel_w.torch[0, :2]
                                    )
                                ),
                                4,
                            ),
                            "wheel_velocity_rad_s": [
                                round(float(value), 4)
                                for value in task.loader.data.joint_vel.torch[
                                    0, task.wheel_joint_ids
                                ]
                            ],
                            "steering_joint_rad": round(
                                float(
                                    task.loader.data.joint_pos.torch[
                                        0, task.steering_joint_ids[0]
                                    ]
                                ),
                                4,
                            ),
                            "boom_joint_rad": round(
                                float(
                                    task.loader.data.joint_pos.torch[
                                        0, task.boom_joint_ids[0]
                                    ]
                                ),
                                4,
                            ),
                            "bucket_joint_rad": round(
                                float(
                                    task.loader.data.joint_pos.torch[
                                        0, task.bucket_joint_ids[0]
                                    ]
                                ),
                                4,
                            ),
                            "source_particles": int(source_count[0].item()),
                            "pile_height_m": round(float(pile_height[0]), 4),
                            "contained_particles": int(task._contained_count[0].item()),
                            "capture_core_particles": int(
                                task._capture_core_mask()[0].sum().item()
                            ),
                            "capture_trigger_particles": int(
                                task._capture_trigger_mask()[0].sum().item()
                            ),
                            "capture_hold_steps": int(
                                task._capture_stable_count[0].item()
                            ),
                            "lift_hold_steps": int(
                                task._lift_stable_count[0].item()
                            ),
                            "expert_retry_count": int(
                                task._expert_retry_count[0].item()
                            ),
                            "first_breakout_latched": bool(
                                task._first_breakout_latched[0].item()
                            ),
                            "second_capture_latched": bool(
                                task._second_capture_latched[0].item()
                            ),
                            "second_source_straightened": bool(
                                task._second_source_straightened[0].item()
                            ),
                            "second_entry_rear_aligned": bool(
                                task._second_entry_rear_aligned[0].item()
                            ),
                            "second_capture_bucket_target_rad": round(
                                float(task._second_capture_bucket_target[0]), 4
                            ),
                            "second_one_pass_failed": bool(
                                task._second_one_pass_failed[0].item()
                            ),
                            "capture_height_counts": capture_height_counts,
                            "delivered_particles": int(task._delivered_count[0].item()),
                        }
                    )
                    last_phase = phase
                _, _, terminated, truncated, extras = env.step(action)
                peak_rss = max(peak_rss, process.memory_info().rss)
                final_metrics = extras.get("task_metrics", {})
                completed = int(
                    final_metrics.get("completed_cycles", torch.zeros(1))[0].item()
                )
                if whole_pile:
                    final_pile = extras["whole_pile"]
                if 4 in seam_roll_results and last_cycle == 3:
                    ids = seam_roll_results[4]["metrics"]["stable_retained_ids"]
                    if ids:
                        flags = torch.stack((final_pile["in_bucket"][0, ids], final_pile["in_receiver"][0, ids],
                                             final_pile["stable_in_receiver"][0, ids]), dim=-1).tolist()
                        sample = (phase, flags)
                        if sample != fourth_previous_sample or steps % 90 == 0:
                            positions = final_pile["positions"][0, ids].tolist()
                            fourth_particle_trace.append({
                                "step": steps, "phase": EXPERT_PHASE_NAMES[phase],
                                "particles": [
                                    {"id": particle_id, "in_bucket": state[0], "in_receiver": state[1],
                                     "stable_delivery": state[2], "xyz_m": [round(value, 4) for value in xyz]}
                                    for particle_id, state, xyz in zip(ids, flags, positions, strict=True)
                                ],
                            })
                            fourth_previous_sample = sample
                if completed > last_cycle:
                    completion = {
                        "cycle": completed,
                        "step": steps,
                        "time_s": round(steps * task.step_dt, 4),
                    }
                    if continuation:
                        completion["cumulative_stable_particles"] = int(
                            final_pile["stable_in_receiver"][0].sum().item()
                        )
                        completion["action_prefix_sha256"] = action_hasher.hexdigest()
                        if args_cli.seam_roll_fourth_scoop:
                            delivered_ids = set(final_pile["stable_in_receiver"][0].nonzero().flatten().tolist())
                            completion["new_stable_delivery_ids"] = sorted(delivered_ids - previous_delivery_ids)
                            completion["lost_delivery_ids"] = sorted(previous_delivery_ids - delivered_ids)
                            previous_delivery_ids = delivered_ids
                    cycle_trace.append(completion)
                    last_cycle = completed
                if whole_pile:
                    if steps % 900 == 0 or (cycle_trace and cycle_trace[-1]["step"] == steps):
                        delivered = int(final_pile["stable_in_receiver"][0].sum().item())
                        print(
                            f"Whole pile step={steps} phase={EXPERT_PHASE_NAMES[phase]} "
                            f"completed_trips={completed} stable_delivered={delivered}/{cfg.particle_count}",
                            flush=True,
                        )
                progress_stop = None
                if args_cli.repeat_pile_scoops:
                    progress_stop = progress.update(
                        time_s=steps * task.step_dt, completed_trips=completed,
                        stable_ids=set(final_pile["stable_in_receiver"][0].nonzero().flatten().tolist()),
                        receiver_ids=set(final_pile["in_receiver"][0].nonzero().flatten().tolist()),
                    )
                    if (task.seam_roll_result is not None and task.seam_roll_result["handoff"] != "reverse_clear"
                        and not task.seam_roll_result.get("retry_scheduled", False)):
                        progress_stop = progress_stop or "local_scoop_rejected"
                    if steps % 900 == 0 or (cycle_trace and cycle_trace[-1]["step"] == steps):
                        write_json(args_cli.report.with_name(args_cli.report.stem + "_progress.json"), {
                            "status": "running", "step": steps, "phase": EXPERT_PHASE_NAMES[phase],
                            "completed_cycles": completed, **progress.summary(),
                        })
                if bool(terminated[0].item()) or bool(truncated[0].item()):
                    if bool(final_metrics.get("wheel_material_contact_violation", torch.zeros_like(terminated))[0].item()):
                        termination_reason = "wheel_material_contact"
                    elif bool(final_metrics.get("success", torch.zeros_like(terminated))[0].item()):
                        termination_reason = "success"
                    elif bool(final_metrics.get("hopper_safety_violation", torch.zeros_like(terminated))[0].item()):
                        termination_reason = "hopper_safety_violation"
                    elif bool(final_metrics.get("out_of_bounds", torch.zeros_like(terminated))[0].item()):
                        termination_reason = "out_of_bounds"
                    elif not bool(final_metrics.get("state_valid", torch.ones_like(terminated))[0].item()):
                        termination_reason = "invalid_state"
                    elif bool(
                        final_metrics.get(
                            "second_one_pass_failed",
                            torch.zeros_like(terminated),
                        )[0].item()
                    ):
                        termination_reason = "second_one_pass_failed"
                    else:
                        termination_reason = "timeout"
                    break
                if progress_stop is not None:
                    termination_reason = progress_stop
                    break
                if args_cli.seam_roll_fourth_scoop and not args_cli.repeat_pile_scoops and completed == 4:
                    termination_reason = "four_trip_limit_reached"
                    break
    finally:
        env.close()

    completed_cycles = int(
        final_metrics.get("completed_cycles", torch.zeros(1))[0].item()
    )
    success = termination_reason == "success"
    cycle_fields = (
        "cycle_loaded_particles",
        "cycle_loaded_mass_kg",
        "cycle_delivered_particles",
        "cycle_delivered_mass_kg",
        "cycle_spilled_particles",
        "cycle_spilled_mass_kg",
        "cycle_carried_in_particles",
        "cycle_carried_in_mass_kg",
        "cycle_source_particles_start",
        "cycle_source_particles_end",
        "cycle_duration_s",
        "cycle_energy_j",
        "cycle_pile_height_start_m",
        "cycle_pile_height_end_m",
        "cycle_action_abs_integral",
        "cycle_action_variation",
        "cycle_expert_approach_x",
        "cycle_expert_approach_speed",
        "cycle_expert_penetration_x",
        "cycle_expert_curl_speed",
        "cycle_expert_curl_boom",
        "cycle_expert_source_lane_y",
        "cycle_dump_retries",
    )
    cycles = {
        name: tensor_list(final_metrics[name][0])
        for name in cycle_fields
        if name in final_metrics
    }
    report = {
        "schema": "wheel_loader_granular_multicycle_canary_v1",
        "status": "passed" if success else "failed",
        "task_id": task_id,
        "profile": (
            "canary80"
            if args_cli.particle_count == 80
            else (
                "formal160"
                if int(cfg.target_cycles) == 3
                else (
                    "feasibility160_two_cycle"
                    if int(cfg.target_cycles) == 2
                    else "diagnostic160_one_cycle"
                )
            )
        ),
        "headless": bool(args_cli.headless),
        "cameras_enabled": False,
        "num_envs": 1,
        "seed": args_cli.seed,
        "granular_asset_digest": asset_root().name,
        "asset_geometry_audit": geometry_audit,
        "source_git_commit": git_value("rev-parse", "HEAD"),
        "source_git_dirty": bool(git_value("status", "--short")),
        "source_sha256": source_hashes,
        "success": success,
        "termination_reason": termination_reason,
        "steps": steps,
        "simulated_seconds": round(steps * task.step_dt, 5),
        "particle_inventory": {
            "count": args_cli.particle_count,
            "side_m": PARTICLE_SIDE_M,
            "mass_per_particle_kg": PARTICLE_MASS_KG,
            "full_profile_total_mass_kg": PARTICLE_TOTAL_MASS_KG,
            "full_profile_total_solid_volume_m3": PARTICLE_TOTAL_VOLUME_M3,
        },
        "geometry": {
            "research_bucket_width_m": RESEARCH_BUCKET_WIDTH_M,
            "source_hardware_clearance_m": SOURCE_HARDWARE_CLEARANCE_M,
            "v4_source_to_receiver_m": round(SOURCE_TO_V4_HOPPER_M, 5),
            "v5_source_to_receiver_m": round(SOURCE_TO_COMPACT_HOPPER_M, 5),
            "distance_reduction_fraction": round(
                1.0 - SOURCE_TO_COMPACT_HOPPER_M / SOURCE_TO_V4_HOPPER_M, 5
            ),
            "minimum_receiver_clearance_m": round(
                float(
                    final_metrics.get(
                        "minimum_hopper_clearance",
                        torch.full((1,), 100.0, device=task.device),
                    )[0].item()
                ),
                5,
            ),
            "minimum_wheel_material_clearance_m": round(
                float(
                    final_metrics.get(
                        "minimum_wheel_material_clearance_m",
                        torch.full((1,), 100.0, device=task.device),
                    )[0].item()
                ),
                5,
            ),
        },
        "target_cycles": int(cfg.target_cycles),
        "completed_cycles": completed_cycles,
        "minimum_particles_per_scoop": int(cfg.minimum_success_cubes),
        "minimum_delivered_per_cycle": int(cfg.minimum_delivered_cubes),
        "minimum_particles_per_scoop_by_cycle": list(
            cfg.cycle_minimum_success_cubes
        ),
        "minimum_delivered_per_cycle_by_cycle": list(
            cfg.cycle_minimum_delivered_cubes
        ),
        "maximum_residual_particles_by_cycle": list(
            cfg.cycle_maximum_residual_particles
        ),
        "action_dim": int(cfg.action_space),
        "observation_dim": int(cfg.state_observation_dim),
        "action_trajectory_sha256": action_hasher.hexdigest(),
        "phase_trace": phase_trace,
        "cycle_trace": cycle_trace,
        "final_phase": int(final_metrics.get("expert_phase", torch.zeros(1))[0].item()),
        "final_contained_particles": int(
            final_metrics.get("contained_count", torch.zeros(1))[0].item()
        ),
        "final_in_receiver_particles": int(
            final_metrics.get("in_hopper_count", torch.zeros(1))[0].item()
        ),
        "final_delivered_particles": int(
            final_metrics.get("delivered_count", torch.zeros(1))[0].item()
        ),
        "max_delivered_particles": int(
            final_metrics.get("max_delivered_count", torch.zeros(1))[0].item()
        ),
        "ever_entered_receiver_particles": int(
            final_metrics.get("ever_entered_hopper_count", torch.zeros(1))[0].item()
        ),
        "final_out_of_bounds_particles": int(
            final_metrics.get(
                "out_of_bounds_particle_count", torch.zeros(1)
            )[0].item()
        ),
        "wheel_material_contact_violation": bool(
            final_metrics.get(
                "wheel_material_contact_violation",
                torch.zeros(1, dtype=torch.bool),
            )[0].item()
        ),
        "hopper_safety_violation": bool(final_metrics.get("hopper_safety_violation", torch.zeros(1, dtype=torch.bool))[0]),
        "state_valid": bool(final_metrics.get("state_valid", torch.zeros(1, dtype=torch.bool))[0]),
        "second_one_pass_failed": bool(
            final_metrics.get(
                "second_one_pass_failed",
                torch.zeros(1, dtype=torch.bool),
            )[0].item()
        ),
        "max_wheel_material_contact_particles": int(
            final_metrics.get(
                "max_wheel_material_contact_particle_count", torch.zeros(1)
            )[0].item()
        ),
        "final_root_position_local": [
            round(float(value), 4)
            for value in final_metrics.get(
                "root_position_local", torch.zeros((1, 3))
            )[0]
        ],
        "max_contained_particles": int(
            final_metrics.get("max_contained_count", torch.zeros(1))[0].item()
        ),
        "max_lifted_contained_particles": int(
            final_metrics.get("max_lifted_contained_count", torch.zeros(1))[0].item()
        ),
        **({"third_scoop_seam_roll": seam_roll_results.get(3)} if args_cli.seam_roll_third_scoop else {}),
        "completion_diagnostics": {
            "cycle_armed": bool(
                final_metrics.get("cycle_armed", torch.zeros(1, dtype=torch.bool))[0].item()
            ),
            "delivery_hold_steps": int(
                final_metrics.get("cycle_delivery_hold_steps", torch.zeros(1))[0].item()
            ),
            "required_delivery_hold_steps": int(task._delivery_hold_steps_required),
            "new_delivered_particles": int(
                final_metrics.get("new_delivered_count", torch.zeros(1))[0].item()
            ),
            "active_residual_particles": int(
                final_metrics.get("active_residual_count", torch.zeros(1))[0].item()
            ),
            "receiver_clearance_m": round(
                float(final_metrics.get("receiver_clearance_m", torch.zeros(1))[0].item()),
                5,
            ),
        },
        "terminal_particle_distribution": {
            "counts": {
                name.removesuffix("_particle_count"): int(
                    final_metrics.get(name, torch.zeros(1))[0].item()
                )
                for name in (
                    "source_particle_count",
                    "spill_particle_count",
                    "front_spill_particle_count",
                    "front_margin_particle_count",
                    "lateral_spill_particle_count",
                    "rear_spill_particle_count",
                    "invalid_height_particle_count",
                )
            },
            "xyz_min": [
                round(float(value), 4)
                for value in final_metrics.get(
                    "particle_xyz_min", torch.zeros((1, 3))
                )[0]
            ],
            "xyz_max": [
                round(float(value), 4)
                for value in final_metrics.get(
                    "particle_xyz_max", torch.zeros((1, 3))
                )[0]
            ],
        },
        "cycles": cycles,
        "resources": {
            "peak_process_rss_gib": round(peak_rss / 1024**3, 3),
            "wall_seconds": round(time.perf_counter() - started, 3),
        },
        "training_started": False,
    }
    if whole_pile:
        stable = tensor_list(final_pile["stable_in_receiver"][0])
        count = sum(stable)
        positions = tensor_list(final_pile["positions"][0])
        in_bucket = tensor_list(final_pile["in_bucket"][0])
        in_receiver = tensor_list(final_pile["in_receiver"][0])
        report["schema"] = "wheel_loader_whole_pile_transfer_verification_v1"
        report["profile"] = "whole_pile160_continuation" if continuation else "whole_pile24"
        report["productive_trip_capacity"] = report.pop("target_cycles")
        report["cycles"] = {key: values[:completed_cycles] for key, values in cycles.items()}
        report["particle_inventory"]["initial_mass_kg"] = cfg.particle_count * cfg.particle_mass_kg
        report["whole_pile"] = {
            "initial_particles": cfg.particle_count,
            "required_stable_particles": cfg.particle_count,
            "stable_delivered_particles": count,
            "stable_delivered_mass_kg": count * cfg.particle_mass_kg,
            "transfer_fraction": count / cfg.particle_count,
            "undelivered_particles": [
                {
                    "particle_id": index,
                    "position_xyz_m": [round(value, 4) for value in positions[index]],
                    "in_receiver": in_receiver[index],
                    "in_bucket": in_bucket[index],
                }
                for index, delivered in enumerate(stable)
                if not delivered
            ],
        }
        if continuation:
            report["continuation"] = continuation_summary(report, task.step_dt)
            report["continuation"]["later_retry_entry_offset_m"] = (
                cfg.expert_later_retry_entry_offset_m
            )
            report["continuation"]["staged_later_load"] = cfg.expert_stage_later_load
            report["continuation"]["lift_before_curl"] = cfg.expert_lift_before_curl
            report["continuation"]["pile_selected_cut"] = cfg.expert_pile_selected_cut
            report["continuation"]["repeat_pile_scoops"] = cfg.expert_repeat_pile_scoops
            if args_cli.repeat_pile_scoops:
                report["continuation"]["progress"] = progress.summary()
                report["continuation"]["local_scoops"] = task.local_scoop_history
                report["continuation"]["scoop_recovery"] = cfg.expert_repeat_scoop_recovery
            if cfg.expert_later_cleanup_scoops:
                report["continuation"]["cleanup_scoops"] = {
                    "applies_from_trip": 3,
                    "prelift_capture_particles": cfg.cycle_minimum_success_cubes[-1],
                    "minimum_physically_lifted_particles": cfg.expert_later_cleanup_minimum_lifted,
                    "minimum_delivered_particles": cfg.cycle_minimum_delivered_cubes[-1],
                    "crowd_seconds": cfg.expert_later_crowd_s,
                    "crowd_wheel_command": cfg.expert_later_crowd_speed,
                    "max_source_root_x_m": None if args_cli.cleanup_crowd else cfg.expert_later_cleanup_max_root_x,
                }
    four_trip_passed = False
    if args_cli.seam_roll_fourth_scoop:
        fourth = seam_roll_results.get(4)
        delivered = cycle_trace[3]["new_stable_delivery_ids"] if completed_cycles >= 4 else []
        retained = fourth["metrics"]["stable_retained_ids"] if fourth else []
        if fourth and fourth.get("pile_selected_local_expert"):
            retained = fourth["pile_selected_local_expert"]["transport_retained_ids"]
        confirmed = sorted(set(delivered).intersection(retained))
        four_trip_passed = (
            (termination_reason == "four_trip_limit_reached" or args_cli.repeat_pile_scoops and completed_cycles >= 4)
            and fourth is not None
            and fourth["handoff"] == "reverse_clear"
            and len(confirmed) >= fourth["required_retained"]
            and not any(cycle["lost_delivery_ids"] for cycle in cycle_trace)
            and not report["wheel_material_contact_violation"]
        )
        report["four_trip_validation"] = {
            "passed": four_trip_passed,
            "from_initial_reset": True,
            "target_completed_trips": 4,
            "completed_trips": completed_cycles,
            "fourth_scoop": fourth,
            "fourth_retained_and_delivered_ids": confirmed,
            "fourth_retained_particle_trace": fourth_particle_trace,
        }
    write_json(args_cli.report, report)
    if args_cli.repeat_pile_scoops:
        write_json(args_cli.report.with_name(args_cli.report.stem + "_progress.json"), {
            "status": "finished", "step": steps, "termination_reason": termination_reason,
            "whole_pile_success": success, "completed_cycles": completed_cycles, **progress.summary(),
        })
    if not (success or four_trip_passed or args_cli.allow_failure):
        raise RuntimeError(
            f"V5 canary failed: {termination_reason}; completed {completed_cycles}/"
            f"{cfg.target_cycles} cycles."
        )
    if continuation:
        print(f"Whole-pile result: {termination_reason}; {completed_cycles} trips; report={args_cli.report}")
    else:
        print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        import traceback
        write_json(args_cli.report.with_name(args_cli.report.stem + "_failure.json"), {
            "schema": "wheel_loader_granular_runtime_failure_v1", "status": "failed",
            "error_type": type(error).__name__, "error": str(error),
            "traceback": traceback.format_exc(), "training_started": False,
        })
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
