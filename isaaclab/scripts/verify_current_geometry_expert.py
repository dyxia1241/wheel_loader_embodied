#!/usr/bin/env python3
"""Test the same feedback local expert from fresh, geometry-checked task states."""

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--max-trips", type=int, choices=range(1, 161), default=1)
parser.add_argument("--max-seconds", type=float, default=180)
parser.add_argument("--prepare-source-entry", action="store_true")
parser.add_argument("--clear-entry-path", action="store_true")
parser.add_argument("--approach-material-face", action="store_true")
parser.add_argument("--match-required-load", action="store_true")
parser.add_argument("--distance-aware-cut", action="store_true")
parser.add_argument("--align-source-envelope", action="store_true")
parser.add_argument("--repeat-source-alignment", action="store_true")
parser.add_argument("--realign-checkpoint", action="store_true")
parser.add_argument("--checkpoint", type=Path,
    help="Observable-state feasibility probe only; a resumed run does not establish a fresh task loop.")
parser.add_argument("--trace-forward-gates", action="store_true")
parser.add_argument("--entry-layout", choices=("legacy", "flared"), default="flared")
parser.add_argument("--forward-probe", action="store_true",
    help="Stop after verified forward entry; do not run transport, dumping or another attempt.")
parser.add_argument("--crowd-during-curl", action="store_true")
parser.add_argument("--supervised-greedy", action="store_true")
parser.add_argument("--low-apron-entry", action="store_true",
    help="Probe a smaller cutting-edge clearance after entering the rising apron.")
parser.add_argument("--match-apron-pitch", action="store_true",
    help="Match the measured cutting plate more closely to the slope during low insertion.")
parser.add_argument("--raised-pickup-apron", action="store_true",
    help="Use a raised flat pickup deck with the original rear feeder; requires a saved state.")
parser.add_argument("--transfer-apron", action="store_true",
    help="Use the 2-degree pickup apron, continuous feeder and central initial bank.")
parser.add_argument("--steeper-transfer-apron", action="store_true",
    help="Use the 4/14/24-degree transfer scene and track the local slope during insertion.")
parser.add_argument("--gravity-funnel-apron", action="store_true",
    help="Use heavy particles with a near-level centre, 32/42-degree feed and 55-degree sides.")
parser.add_argument("--fixed-source-return", action="store_true",
    help="Finish the source return on a fixed open-yard approach line.")
parser.add_argument("--first-trip-video", type=Path,
    help="Stream one headless RGB camera into an MP4 through the first verified unload.")
parser.add_argument("--thin-wedge-probe", action="store_true",
    help="Compare the cutting plate against its baseline in a saved before-scoop state.")
parser.add_argument("--local-scoop-only", action="store_true",
    help="Verify payload after withdrawal and lifting, then stop before starting the route.")
parser.add_argument("--maximum-cut-x", type=float,
    help="Optional conservative depth cap; by default use material extent and physical rear-wall clearance.")
parser.add_argument("--no-delivery-seconds", type=float, default=180.0)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, enable_cameras=False, device="cuda:0", livestream=0)
args = parser.parse_args()
if args.gravity_funnel_apron:
    args.steeper_transfer_apron = True
if args.steeper_transfer_apron:
    args.transfer_apron = True
if args.fixed_source_return and not args.transfer_apron:
    parser.error("Fixed source return is available on the transfer apron layouts.")
if args.first_trip_video:
    if args.checkpoint or args.local_scoop_only or args.forward_probe:
        parser.error("A first-transfer video starts from reset and includes the first verified unload.")
    args.enable_cameras = True
if args.supervised_greedy:
    args.prepare_source_entry = args.clear_entry_path = args.approach_material_face = True
    args.match_required_load = args.distance_aware_cut = args.crowd_during_curl = True
    args.entry_layout = "flared"
if args.transfer_apron:
    if args.raised_pickup_apron or args.thin_wedge_probe:
        parser.error("The transfer apron keeps the original bucket and uses its own deck geometry.")
    args.prepare_source_entry = args.clear_entry_path = args.approach_material_face = True
    args.match_required_load = args.distance_aware_cut = True
if args.raised_pickup_apron and (not args.checkpoint or args.match_apron_pitch):
    parser.error("A raised deck probe requires a checkpoint and uses flat-deck insertion.")
if args.thin_wedge_probe and (not args.supervised_greedy or not args.checkpoint or args.raised_pickup_apron):
    parser.error("The wedge comparison requires a supervised before-scoop checkpoint on the original apron.")
if args.match_apron_pitch or args.raised_pickup_apron:
    args.low_apron_entry = True
if ((args.low_apron_entry and not args.supervised_greedy)
        or (args.local_scoop_only and not (args.supervised_greedy or args.transfer_apron))):
    parser.error("Local apron probes require --supervised-greedy.")
if (not args.headless or (args.enable_cameras and not args.first_trip_video)
        or args.livestream or not 60 <= args.max_seconds <= (3600 if args.supervised_greedy else 900)):
    parser.error("Use one bounded headless experiment. The camera is only enabled for a first-transfer clip.")
if (args.maximum_cut_x is not None and not 8.1 <= args.maximum_cut_x <= 10.64) or args.no_delivery_seconds <= 0:
    parser.error("Invalid supervised depth or stagnation limit.")
if args.clear_entry_path and not args.prepare_source_entry:
    parser.error("--clear-entry-path requires --prepare-source-entry.")
if args.approach_material_face and not args.clear_entry_path:
    parser.error("--approach-material-face requires --clear-entry-path.")
if args.distance_aware_cut and not args.match_required_load:
    parser.error("--distance-aware-cut requires --match-required-load.")
if args.crowd_during_curl and not args.match_required_load:
    parser.error("--crowd-during-curl requires --match-required-load.")
if args.align_source_envelope and not args.approach_material_face:
    parser.error("--align-source-envelope requires --approach-material-face.")
if args.realign_checkpoint and (args.checkpoint is None or not args.repeat_source_alignment):
    parser.error("Checkpoint realignment requires a checkpoint and --repeat-source-alignment.")
simulation_app = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab.utils.math import quat_apply

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
from audit_granular_asset_geometry import audit
from wheel_loader_task import WHOLE_PILE_TRANSFER_TASK_ID
from wheel_loader_task.event_driven_scoop_expert import EventDrivenScoopExpert
from wheel_loader_task.granular_multicycle_layout import (
    RESEARCH_BUCKET_WIDTH_M, RAISED_PICKUP_FRONT_X, RAISED_PICKUP_DECK_END_X, PICKUP_APRON_SIZE,
)
from wheel_loader_task.single_scoop_snapshot import read_snapshot, restore_snapshot, save_snapshot, write_snapshot
from wheel_loader_task.source_recovery_setup import SourceRecoverySetup
from wheel_loader_task.required_load_scoop_expert import RequiredLoadScoopExpert
from wheel_loader_task.greedy_scoop_expert import GreedyScoopExpert
from wheel_loader_task.fixed_source_return import FixedSourceReturn
from wheel_loader_task.greedy_scoop_planner import source_entry_ready
from wheel_loader_task.pile_cut_selection import raised_pickup_support_height, source_support_height
from wheel_loader_task import transfer_apron_layout
from wheel_loader_task.whole_pile_transfer_env import WholePileContinuation160EnvCfg


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def adapt_checkpoint_to_raised_apron(snapshot):
    """Lift only the undelivered material in the changed footprint by its support change."""
    compatibility = snapshot["compatibility"]
    if compatibility.get("raised_pickup_apron", False):
        return None
    tensors = snapshot["task_tensors"]
    if int(tensors["_expert_phase"][0]) != 2:
        raise ValueError("Use a saved before-scoop checkpoint to change the deck.")
    poses = snapshot["physics"]["particle_pose"][0]
    local = poses[:, :3] - compatibility["env_origins"][0]
    inactive = tensors["_credited_delivery"][0] | tensors["_in_hopper"][0]
    adjustments = []
    for index, (x, y, _) in enumerate(local.tolist()):
        if inactive[index] or not RAISED_PICKUP_FRONT_X <= x <= RAISED_PICKUP_DECK_END_X:
            continue
        if abs(y) > PICKUP_APRON_SIZE[1] / 2:
            continue
        rise = raised_pickup_support_height(x) - source_support_height(x)
        if abs(rise) > 1e-6:
            poses[index, 2] += rise
            adjustments.append({"particle_id": index, "support_height_change_m": rise})
    compatibility["raised_pickup_apron"] = True
    return adjustments


def thin_wedge_manifest(loader_path):
    root = loader_path.parents[2]
    manifest = json.loads((root / "thin_wedge_manifest.json").read_text())
    baseline = root.parent / manifest["baseline_digest"] / loader_path.relative_to(root)
    if (manifest["schema"] != "wheel_loader_thin_wedge_probe_v1"
            or manifest["variant_digest"] != root.name
            or manifest["loader_usd_sha256"] != sha(loader_path)
            or manifest["baseline_loader_usd_sha256"] != sha(baseline)):
        raise ValueError("Invalid cutting wedge asset identity.")
    return manifest


def transfer_bank_summary(task):
    """Measure the material that physics actually left in the working area."""
    positions = (task.cubes.data.body_pos_w.torch[0] - task.scene.env_origins[0]).tolist()
    speed = task.cubes.data.body_lin_vel_w.torch[0].norm(dim=-1).tolist()
    apron = transfer_apron_layout
    support = apron.support_for(task.cfg)
    central = [index for index, (x, y, z) in enumerate(positions)
        if apron.DECK_START_M <= x <= apron.DECK_END_M and abs(y) <= 1.15
        and z >= support(x, y)]
    settled = [index for index in central if speed[index] <= 0.05]
    upper = [index for index in settled
        if positions[index][2] - support(*positions[index][:2]) >= 0.25]
    front = [index for index in settled if positions[index][0] < 7.15]
    return {"step": int(task.episode_length_buf[0]), "central_deck_particles": len(central),
        "settled_central_deck_particles": len(settled), "settled_upper_layer_particles": len(upper),
        "settled_front_half_particles": len(front),
        "settled_front_half_upper_layer_particles": sum(index in front for index in upper),
        "feeder_particles": sum(apron.FEED_START_M <= x <= apron.BACK_FACE_M and abs(y) <= 1.9
            for x, y, _ in positions)}


def main():
    cfg = WholePileContinuation160EnvCfg()
    cfg.seed = 42
    cfg.scene.num_envs = 1
    cfg.sim.device = args.device
    cfg.episode_length_s = max(1000, args.max_seconds + 60)
    cfg.expert_later_retry_entry_offset_m = -.20
    cfg.expert_stage_later_load = True
    cfg.expert_lift_before_curl = True
    cfg.expert_later_cleanup_scoops = True
    cfg.expert_repeat_source_alignment = args.repeat_source_alignment
    cfg.transfer_apron_v1 = args.transfer_apron
    cfg.steeper_transfer_apron = args.steeper_transfer_apron
    cfg.gravity_funnel_apron = args.gravity_funnel_apron
    scene_variant = {"schema": "wheel_loader_legacy_entry_v1"}
    if cfg.transfer_apron_v1:
        from wheel_loader_task.wheel_loader_granular_multicycle_scene_cfg import apply_transfer_apron
        scene_variant = apply_transfer_apron(cfg.scene, steeper=cfg.steeper_transfer_apron,
            funnel=cfg.gravity_funnel_apron)
        if cfg.gravity_funnel_apron:
            cfg.particle_mass_kg = transfer_apron_layout.FUNNEL_PARTICLE_MASS_KG
    elif args.entry_layout == "flared":
        from wheel_loader_task.wheel_loader_granular_multicycle_scene_cfg import apply_flared_entry
        scene_variant = apply_flared_entry(cfg.scene)
    cfg.raised_pickup_apron = args.raised_pickup_apron
    if cfg.raised_pickup_apron:
        from wheel_loader_task.wheel_loader_granular_multicycle_scene_cfg import apply_raised_pickup_apron
        scene_variant["pickup_apron"] = apply_raised_pickup_apron(cfg.scene)
    if args.first_trip_video:
        from transfer_clip import FirstTransferClip, camera_cfg
        cfg.scene.first_transfer_camera = camera_cfg()
        cfg.sim.render_interval = 100000
    loader_path = Path(cfg.scene.loader.spawn.usd_path)
    geometry = audit(loader_path, RESEARCH_BUCKET_WIDTH_M)
    if not geometry["passed"]:
        raise ValueError("The fresh task requires collision geometry matching the declared scene.")
    wedge = thin_wedge_manifest(loader_path) if args.thin_wedge_probe else None
    if wedge and not any(row["path"].endswith("/thin_cutting_wedge") for row in geometry["bucket_collisions"]):
        raise ValueError("The thin cutting wedge is missing from the composed collision geometry.")
    def expert_factory(task):
        if args.supervised_greedy:
            return GreedyScoopExpert(task, maximum_cut_x_m=args.maximum_cut_x,
                low_apron_entry=args.low_apron_entry, match_apron_pitch=args.match_apron_pitch)
        if args.match_required_load:
            return RequiredLoadScoopExpert(task, distance_aware_insertion=args.distance_aware_cut,
                crowd_during_curl=args.crowd_during_curl)
        return EventDrivenScoopExpert(task)
    source_paths = sorted((PROJECT_ROOT / "isaaclab/wheel_loader_task").glob("*.py")) + [
        Path(__file__), Path(__file__).with_name("audit_granular_asset_geometry.py")]
    if wedge:
        source_paths.append(Path(__file__).with_name("build_thin_wedge_probe_asset.py"))
    if args.first_trip_video:
        source_paths.append(Path(__file__).with_name("transfer_clip.py"))
    source_hashes = {str(p.relative_to(PROJECT_ROOT)): sha(p) for p in source_paths}
    for path in source_paths:
        frozen = args.report.parent / "source_snapshot" / path.relative_to(PROJECT_ROOT)
        frozen.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, frozen)
    env = gym.make(WHOLE_PILE_TRANSFER_TASK_ID, cfg=cfg)
    task = env.unwrapped
    observed_particle_mass = task.cubes.data.body_mass.torch
    if cfg.gravity_funnel_apron and not torch.allclose(observed_particle_mass,
            torch.full_like(observed_particle_mass, cfg.particle_mass_kg), atol=1.0e-5, rtol=0):
        raise ValueError("The gravity funnel particle mass override did not reach PhysX.")
    scene_variant["observed_particle_mass_kg"] = float(observed_particle_mass[0, 0])
    scene_variant["observed_total_particle_mass_kg"] = float(observed_particle_mass.sum(dim=1)[0])
    task.render_enabled = False
    before_reset = {}
    original_reset_hook = task._reset_envs_from_buffer

    def capture_done_state():
        if bool(task.reset_buf[0]):
            done_path = args.report.parent / "before_auto_reset.pt"
            write_snapshot(done_path, save_snapshot(task))
            before_reset.update(path=str(done_path.resolve()), sha256=sha(done_path),
                stable_ids=task.extras["whole_pile"]["stable_in_receiver"][0].nonzero().flatten().tolist(),
                completed_cycles=int(task._cycle_count[0]), phase=int(task._expert_phase[0]),
                success=bool(task._episode_succeeded[0]),
                alignment_failed=bool(task._second_one_pass_failed[0]),
                safety={key: bool(task.extras["task_metrics"][key][0]) for key in (
                    "wheel_material_contact_violation", "hopper_safety_violation", "out_of_bounds")})
        return original_reset_hook()

    task._reset_envs_from_buffer = capture_done_state
    expert = None
    setup = None
    setup_start = 0
    setup_history = []
    start = 0
    handoff = None
    handoffs, completions = [], []
    stable = set()
    previous_ids = set()
    required_delivery = None
    flags = {k: False for k in ("wheel_material_contact_violation", "hopper_safety_violation", "out_of_bounds")}
    reason = "bounded_run_limit"
    auto_reset = False
    action_hash = hashlib.sha256()
    executed_steps = 0
    initial_cycles = 0
    initial_stable = 0
    input_checkpoint_sha256 = sha(args.checkpoint) if args.checkpoint else None
    route_trace = []
    previous_route_phase = None
    forward_gate_trace = []
    forward_start_x = None
    forward_motion_samples = 0
    forward_result = None
    entry_ready_samples = 0
    entry_pose_handoffs = []
    round_plans = []
    all_seen_deliveries = set()
    last_new_delivery_step = 0
    last_round_checkpoint = None
    deck_adjustments = None
    opening_bank = None
    first_cut_bank = None
    cut_banks = []
    fixed_return = None
    fixed_returns = []
    clip = None
    clip_result = None
    progress_path = args.report.parent / "progress.json"

    def progress(status):
        value = {"schema": "wheel_loader_supervised_transfer_progress_v1", "status": status,
            "seed": 42, "num_envs": 1, "training_started": False,
            "completed_trips": initial_cycles + len(completions), "run_completed_trips": len(completions),
            "stable_delivered_particles": len(stable), "remaining_particles": 160-len(stable),
            "simulated_seconds": executed_steps * task.step_dt, "round_plans": round_plans,
            "completions": completions, "last_completed_round_checkpoint": last_round_checkpoint}
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = progress_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        temporary.replace(progress_path)
        with (args.report.parent / "rounds.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["trip", "new_delivered", "certified_delivered", "cumulative", "elapsed_seconds", "planned_cut_x", "actual_cut_x", "cut_stop_reason"])
            for row in completions:
                writer.writerow([row["trip"], len(row["new_delivered_ids"]), len(row["certified_delivered_ids"]),
                    row["cumulative_stable_delivered"], row["steps"] * task.step_dt,
                    row.get("planned_cut_x_m"), row.get("actual_cut_x_m"), row.get("cut_stop_reason")])
    radius = max(math.sqrt(sum(max(abs(lo), abs(hi)) ** 2 for lo, hi in zip(
        row["minimum_xyz_m"], row["maximum_xyz_m"]))) for row in geometry["bucket_collisions"])
    collision_corners = torch.tensor([p for row in geometry["bucket_collisions"] for p in
        itertools.product(*zip(row["minimum_xyz_m"], row["maximum_xyz_m"]))], device=task.device)
    try:
        with torch.inference_mode():
            env.reset(seed=42)
            if args.first_trip_video:
                clip = FirstTransferClip(task, args.first_trip_video)
                clip.capture(0)
            if args.checkpoint:
                env.step(task.state_feedback_expert_action())
                checkpoint_state = read_snapshot(args.checkpoint)
                if cfg.raised_pickup_apron:
                    deck_adjustments = adapt_checkpoint_to_raised_apron(checkpoint_state)
                if wedge:
                    compatibility = checkpoint_state["compatibility"]
                    if (compatibility.get("granular_asset_digest") != wedge["baseline_digest"]
                            or int(checkpoint_state["task_tensors"]["_expert_phase"][0]) != 2):
                        raise ValueError("The wedge probe requires a before-scoop state from its baseline loader.")
                    # Only the two cutoff colliders differ. Keep the observable
                    # joint, chassis and particle state for this comparison.
                    compatibility["granular_asset_digest"] = wedge["variant_digest"]
                restore_snapshot(task, checkpoint_state)
                if int(task._expert_phase[0]) != 2 and not (args.supervised_greedy or args.fixed_source_return):
                    raise ValueError("Resume only a saved before-entry checkpoint.")
                initial_cycles = int(task._cycle_count[0])
                stable = set(task.extras["whole_pile"]["stable_in_receiver"][0].nonzero().flatten().tolist())
                initial_stable = len(stable)
                if args.realign_checkpoint:
                    task._advance_expert_phase(task._cycle_count == initial_cycles, 15, task.episode_length_buf)
            all_seen_deliveries = stable.copy()
            progress("running")
            for step in range(round(args.max_seconds / task.step_dt)):
                if expert is None and setup is None:
                    use_fixed_return = args.fixed_source_return and (
                        fixed_return is not None or int(task._expert_phase[0]) == 16)
                    if (not use_fixed_return and (args.supervised_greedy or args.transfer_apron)
                            and int(task._cycle_count[0]) > 0 and int(task._expert_phase[0]) in (0, 1, 16)):
                        axis = task.actions.new_tensor([[1.0, 0.0, 0.0]])
                        rear = quat_apply(task.loader.data.root_quat_w.torch, axis)[0]
                        front = quat_apply(task.loader.data.body_quat_w.torch[:, task.front_chassis_body_id], axis)[0]
                        bucket_quat = task.loader.data.body_quat_w.torch[0, task.bucket_body_id]
                        bucket_pos = task.loader.data.body_pos_w.torch[0, task.bucket_body_id] - task.scene.env_origins[0]
                        corners = quat_apply(bucket_quat.expand(len(collision_corners), -1), collision_corners) + bucket_pos
                        x = float(task.loader.data.root_pos_w.torch[0, 0] - task.scene.env_origins[0, 0])
                        r = math.atan2(float(rear[1]), float(rear[0]))
                        f = math.atan2(float(front[1]), float(front[0]))
                        s = float(task.loader.data.joint_pos.torch[0, task.steering_joint_ids[0]])
                        y_min, y_max = float(corners[:, 1].min()), float(corners[:, 1].max())
                        ready = source_entry_ready(x, r, f, s, y_min, y_max)
                        entry_ready_samples = entry_ready_samples + 1 if ready else 0
                        if entry_ready_samples >= 3:
                            entry_pose_handoffs.append({"trip": int(task._cycle_count[0])+1, "step": executed_steps,
                                "root_x_m": x, "rear_heading_rad": r, "front_heading_rad": f,
                                "steering_rad": s, "bucket_y_bounds_m": [y_min, y_max]})
                            task._expert_retry_count.zero_()
                            task._dump_retry_count.zero_()
                            task._second_capture_latched.zero_()
                            task._second_source_straightened.zero_()
                            task._second_entry_straightening.zero_()
                            task._second_entry_rear_aligned.zero_()
                            task._advance_expert_phase(task._cycle_count == int(task._cycle_count[0]), 2, task.episode_length_buf)
                            entry_ready_samples = 0
                            print("Physical source entry pose verified; handing off to preparation.", flush=True)
                    phase_before = int(task._expert_phase[0])
                    if use_fixed_return:
                        if fixed_return is None:
                            fixed_return = FixedSourceReturn(task, collision_corners)
                            print("Starting fixed source return in the clear yard.", flush=True)
                        action = fixed_return.action()
                        if action is None:
                            trip = int(task._cycle_count[0]) + 1
                            result = fixed_return.result
                            fixed_returns.append({"trip": trip, **result, "trace": fixed_return.trace})
                            fixed_return = None
                            if not result["ready"]:
                                reason = result["reason"]
                                break
                            task._expert_retry_count.zero_()
                            task._dump_retry_count.zero_()
                            task._advance_expert_phase(task._cycle_count == trip - 1, 2, task.episode_length_buf)
                            print("Fixed source return verified; handing off to preparation.", flush=True)
                    else:
                        action = task.state_feedback_expert_action()
                    if (cfg.transfer_apron_v1 and int(task._cycle_count[0]) > 0
                            and phase_before == 1 and int(task._expert_phase[0]) == 1
                            and int(task.episode_length_buf[0] - task._expert_phase_start_step[0])
                            >= round(cfg.expert_depleted_approach_timeout_s / task.step_dt)):
                        reason = "source_entry_pose_not_reached"
                        break
                    if cfg.transfer_apron_v1 and phase_before == 0 and int(task._expert_phase[0]) != 0:
                        opening_bank = opening_bank or transfer_bank_summary(task)
                        if int(task._cycle_count[0]) == 0:
                            # The legacy approach moves its raised cutting
                            # edge into the new front bank before lowering.
                            # Prepare directly from the straight reset lane.
                            task._advance_expert_phase(
                                task._cycle_count == 0, 2, task.episode_length_buf)
                    if int(task._expert_phase[0]) == 2:
                        trip = int(task._cycle_count[0]) + 1
                        checkpoint = args.report.parent / "checkpoints" / f"before_trip_{trip}.pt"
                        write_snapshot(checkpoint, save_snapshot(task))
                        start = step
                        required_delivery = int(task._cycle_contract_value(cfg.cycle_minimum_delivered_cubes)[0])
                        previous_ids = stable.copy()
                        if args.prepare_source_entry:
                            try:
                                setup = SourceRecoverySetup(task, 7.56,
                                    bucket_radius_m=radius if args.clear_entry_path else None,
                                    approach_material_face=args.approach_material_face,
                                    bucket_collisions=geometry["bucket_collisions"] if args.align_source_envelope else None,
                                    maximum_retreat_m=4.0 if args.supervised_greedy or args.transfer_apron else 2.5)
                            except ValueError as error:
                                setup_history.append({"trip": trip, "ready": False, "reason": str(error)})
                                reason = "entry_geometry_infeasible"
                                break
                            setup_start = step
                            print(f"Physical entry preparation starts trip {trip} at step {step}", flush=True)
                        else:
                            expert = expert_factory(task)
                            print(f"Unified local expert starts trip {trip} at step {step}", flush=True)
                if setup is not None:
                    action = setup.action(step - setup_start)
                    setup_budget = 30 if args.supervised_greedy or args.transfer_apron else (20 if args.clear_entry_path else 13)
                    if action is None or (step - setup_start) * task.step_dt >= setup_budget:
                        setup_result = setup.result or {"ready": False, "reason": "preparation_budget_exhausted"}
                        setup_history.append({"trip": int(task._cycle_count[0]) + 1, **setup_result})
                        if not setup_result["ready"]:
                            reason = "physical_entry_preparation_rejected"
                            break
                        setup = None
                        try:
                            expert = expert_factory(task)
                        except ValueError as error:
                            reason = "source_plan_infeasible: " + str(error)
                            break
                        if cfg.transfer_apron_v1:
                            bank = transfer_bank_summary(task)
                            first_cut_bank = first_cut_bank or bank
                            cut_banks.append({"trip": int(task._cycle_count[0]) + 1, **bank})
                        round_plans.append({"trip": int(task._cycle_count[0]) + 1, "plan": expert.selection})
                        progress("running")
                        print(json.dumps(round_plans[-1]), flush=True)
                        start = step
                        print(f"Unified local expert starts after physical entry preparation at step {step}", flush=True)
                if expert is not None:
                    action = expert.action(step - start)
                    if action is None:
                        handoff = expert.result
                        handoffs.append({"trip": int(task._cycle_count[0]) + 1, "result": handoff})
                        if args.forward_probe:
                            reason = "forward_entry_not_verified"
                            break
                        if not handoff["accepted"]:
                            reason = "certified_local_load_rejected"
                            break
                        if args.local_scoop_only:
                            reason = "local_payload_verified"
                            break
                        task.seam_roll_result = {"trip": int(task._cycle_count[0]) + 1,
                            "dump_clearance_m": float(cfg.expert_receiver_clearance_dump_m)}
                        task._advance_expert_phase(task._cycle_count == int(task._cycle_count[0]), 8, task.episode_length_buf)
                        expert = None
                        action = task.state_feedback_expert_action()
                if args.forward_probe and expert is not None and expert.controller.stage == "insert" and forward_start_x is None:
                    forward_start_x = float(task.loader.data.root_pos_w.torch[0, 0])
                if args.forward_probe and forward_start_x is not None and expert is not None and expert.controller.stage != "insert":
                    reason = "forward_entry_not_verified"
                    break
                phase = int(task._expert_phase[0])
                if args.trace_forward_gates and expert is not None and expert.controller.stage in ("insert", "floor_rollback") and step % 6 == 0:
                    control = expert.controller
                    clamp = lambda value: max(0.0, min(1.0, value))
                    lo, hi = cfg.wheel_target_range
                    forward_gate_trace.append({"step": executed_steps, "stage": control.stage,
                        "root_xyz_m": (task.loader.data.root_pos_w.torch[0] - task.scene.env_origins[0]).tolist(),
                        "lip_x_m": control.lip_x, "lip_clearance_m": control.lip_clearance_m,
                        "floor_clearance_m": control.floor_clearance_m,
                        "plate_pitch_rad": control.plate_pitch_rad,
                        "local_surface_pitch_rad": control.surface_pitch_rad,
                        "inboard_count": control.inboard_count,
                        "wheel_clearance_ahead_m": control.wheel_clearance_ahead_m,
                        "tire_factor": clamp((control.wheel_clearance_ahead_m - .095) / .15),
                        "lip_factor": clamp((control.lip_clearance_m + .004) / .025),
                        "floor_factor": clamp((control.floor_clearance_m + .007) / .020),
                        "command_wheel_rad_s": lo + .5 * (float(action[0, 0]) + 1) * (hi - lo),
                        "measured_wheel_rad_s": task.loader.data.joint_vel.torch[0, task.wheel_joint_ids].tolist(),
                        "root_velocity_x_m_s": float(task.loader.data.root_lin_vel_w.torch[0, 0])})
                on_return = phase in (14, 15, 16) or (
                    cfg.transfer_apron_v1 and int(task._cycle_count[0]) > 0 and phase in (0, 1))
                if on_return and (step % 15 == 0 or phase != previous_route_phase):
                    axis = action.new_tensor([[1.0, 0.0, 0.0]])
                    rear = quat_apply(task.loader.data.root_quat_w.torch, axis)[0]
                    front = quat_apply(task.loader.data.body_quat_w.torch[:, task.front_chassis_body_id], axis)[0]
                    route_trace.append({"step": executed_steps, "episode_step": int(task.episode_length_buf[0]),
                        "phase": phase, "root_xyz_m": (task.loader.data.root_pos_w.torch[0] - task.scene.env_origins[0]).tolist(),
                        "bucket_body_y_m": float(task.loader.data.body_pos_w.torch[0, task.bucket_body_id, 1] - task.scene.env_origins[0, 1]),
                        "rear_heading_rad": math.atan2(float(rear[1]), float(rear[0])),
                        "front_heading_rad": math.atan2(float(front[1]), float(front[0])),
                        "steering_rad": float(task.loader.data.joint_pos.torch[0, task.steering_joint_ids[0]]),
                        "action": action[0].tolist(),
                        "source_straightened": bool(task._second_source_straightened[0]),
                        "entry_straightening": bool(task._second_entry_straightening[0]),
                        "entry_rear_aligned": bool(task._second_entry_rear_aligned[0])})
                    previous_route_phase = phase
                # Native alignment failure is decided while computing the
                # action. Stop before stepping so Same-Step autoreset cannot
                # erase the failed pose or its diagnostic snapshot.
                if bool(task._second_one_pass_failed[0]):
                    reason = "source_return_alignment_rejected"
                    break
                action_hash.update(action[0].cpu().numpy().tobytes())
                _, _, terminated, truncated, extras = env.step(action)
                executed_steps += 1
                if clip is not None:
                    clip.capture(executed_steps)
                for key in flags:
                    flags[key] |= bool(extras["task_metrics"][key][0])
                if bool((terminated | truncated)[0]):
                    auto_reset = True
                    if before_reset:
                        stable = set(before_reset["stable_ids"])
                        for key in flags:
                            flags[key] |= before_reset["safety"][key]
                    if args.supervised_greedy and before_reset.get("success") and len(stable) == 160 and not any(flags.values()):
                        if handoff is not None and before_reset["completed_cycles"] > initial_cycles + len(completions):
                            certified = set(handoff["transport_retained_ids"]) & (stable - previous_ids)
                            completions.append({"trip": before_reset["completed_cycles"],
                                "new_delivered_ids": sorted(stable-previous_ids), "certified_delivered_ids": sorted(certified),
                                "required_delivery": required_delivery, "previous_delivery_preserved": previous_ids <= stable,
                                "cumulative_stable_delivered": len(stable), "steps": executed_steps,
                                "action_prefix_sha256": action_hash.hexdigest()})
                        reason = "whole_pile_transfer_complete"
                    else:
                        reason = "source_return_alignment_rejected" if before_reset.get("alignment_failed") else "environment_terminated"
                    break
                stable = set(extras["whole_pile"]["stable_in_receiver"][0].nonzero().flatten().tolist())
                new_deliveries = stable - all_seen_deliveries
                if new_deliveries:
                    all_seen_deliveries |= new_deliveries
                    last_new_delivery_step = executed_steps
                if args.supervised_greedy and executed_steps - last_new_delivery_step >= round(args.no_delivery_seconds / task.step_dt):
                    reason = "no_new_delivery_timeout"
                    break
                if any(flags.values()):
                    reason = "physical_safety_violation"
                    break
                if args.forward_probe and forward_start_x is not None:
                    root_x = float(task.loader.data.root_pos_w.torch[0, 0])
                    speed_x = float(task.loader.data.root_lin_vel_w.torch[0, 0])
                    crossed = root_x - forward_start_x >= .60 and expert.controller.lip_x >= 6.80 and speed_x > .05
                    forward_motion_samples = forward_motion_samples + 1 if crossed else 0
                    if forward_motion_samples >= 3:
                        forward_result = {"passed": True, "root_advance_m": root_x - forward_start_x,
                            "lip_x_m": expert.controller.lip_x, "root_velocity_x_m_s": speed_x,
                            "sustained_samples": forward_motion_samples}
                        reason = "forward_entry_verified"
                        break
                if bool(task._second_one_pass_failed[0]):
                    reason = "source_return_alignment_rejected"
                    break
                if handoff is not None and int(task._cycle_count[0]) > initial_cycles + len(completions):
                    certified = set(handoff["transport_retained_ids"]) & (stable - previous_ids)
                    completion = {"trip": int(task._cycle_count[0]), "new_delivered_ids": sorted(stable - previous_ids),
                        "certified_delivered_ids": sorted(certified), "required_delivery": required_delivery,
                        "previous_delivery_preserved": previous_ids <= stable,
                        "cumulative_stable_delivered": len(stable), "steps": executed_steps,
                        "action_prefix_sha256": action_hash.hexdigest()}
                    completion.update(planned_cut_x_m=handoff.get("cut_target_x_m"),
                        actual_cut_x_m=handoff.get("achieved_lip_x_m"), cut_stop_reason=handoff.get("cut_stop_reason"))
                    completions.append(completion)
                    if args.supervised_greedy or args.transfer_apron:
                        after_round = args.report.parent / "checkpoints" / f"after_trip_{completion['trip']}.pt"
                        write_snapshot(after_round, save_snapshot(task))
                        last_round_checkpoint = {"path": str(after_round.resolve()), "sha256": sha(after_round)}
                        progress("running")
                    handoff = None
                    print(f"Trip {completion['trip']} delivered {len(certified)} certified particles; cumulative={len(stable)}", flush=True)
                    if len(certified) < required_delivery or not completion["previous_delivery_preserved"]:
                        reason = "delivery_certificate_rejected"
                        break
                    if clip is not None and completion["trip"] == 1:
                        clip_result = clip.finish(completion)
                    if (initial_cycles + len(completions) if args.supervised_greedy else len(completions)) >= args.max_trips:
                        reason = "requested_canary_trips_verified"
                        break
                if step % 600 == 0:
                    if args.supervised_greedy or args.transfer_apron:
                        progress("running")
                    print(f"Fresh task step={step} phase={int(task._expert_phase[0])} stable={len(stable)}", flush=True)
            if source_hashes != {str(p.relative_to(PROJECT_ROOT)): sha(p) for p in source_paths}:
                raise RuntimeError("Source changed during the fresh expert verification.")
            if args.checkpoint and sha(args.checkpoint) != input_checkpoint_sha256:
                raise RuntimeError("The source checkpoint changed during execution.")
            verified_trips = sum(row["previous_delivery_preserved"]
                and len(row["certified_delivered_ids"]) >= row["required_delivery"] for row in completions)
            if args.transfer_apron and reason == "bounded_run_limit":
                reason = "transfer_time_budget_elapsed"
            passed = (reason in ("requested_canary_trips_verified", "forward_entry_verified",
                "local_payload_verified", "whole_pile_transfer_complete")
                or (reason == "transfer_time_budget_elapsed" and verified_trips >= 2)) and not any(flags.values()) and (
                not auto_reset or reason == "whole_pile_transfer_complete")
            terminal_snapshot = None
            if auto_reset and before_reset:
                terminal_snapshot = {key: before_reset[key] for key in ("path", "sha256")}
            elif not auto_reset:
                terminal = args.report.parent / "terminal_state.pt"
                write_snapshot(terminal, save_snapshot(task))
                terminal_snapshot = {"path": str(terminal.resolve()), "sha256": sha(terminal)}
            report = {"schema": "wheel_loader_current_geometry_expert_canary_v1", "passed": passed,
                "from_initial_reset": args.checkpoint is None, "seed": 42, "num_envs": 1, "headless": True,
                "input_checkpoint": None if args.checkpoint is None else str(args.checkpoint.resolve()),
                "input_checkpoint_sha256": input_checkpoint_sha256,
                "initial_completed_cycles": initial_cycles, "initial_stable_delivered_particles": initial_stable,
                "contact_warm_start_restored": False,
                "cameras_enabled": bool(args.first_trip_video), "training_started": False,
                "asset_geometry_audit": geometry, "first_trip_video": clip_result,
                "scene_variant": scene_variant, "forward_probe": args.forward_probe,
                "transfer_apron_opening_bank": opening_bank, "transfer_apron_first_cut_bank": first_cut_bank,
                "transfer_apron_cut_banks": cut_banks,
                "supervised_greedy": args.supervised_greedy, "round_plans": round_plans,
                "low_apron_entry": args.low_apron_entry, "local_scoop_only": args.local_scoop_only,
                "match_apron_pitch": args.match_apron_pitch,
                "raised_deck_checkpoint_adjustments": deck_adjustments,
                "thin_wedge_asset_comparison": wedge,
                "entry_pose_handoffs": entry_pose_handoffs,
                "fixed_source_returns": fixed_returns,
                "crowd_during_curl": args.crowd_during_curl,
                "forward_motion_result": forward_result,
                "requested_canary_trips": args.max_trips, "completed_canary_trips": len(completions),
                "verified_delivery_trips": verified_trips, "met_two_delivery_trips": verified_trips >= 2,
                "stop_reason": reason, "steps": executed_steps, "simulated_seconds": executed_steps * task.step_dt,
                "stable_delivered_particles": len(stable), "initial_particles": 160,
                "whole_pile_success": len(stable) == 160 and not any(flags.values()) and (
                    before_reset.get("success", False) if auto_reset else bool(task._episode_succeeded[0])),
                "success_scope": ("forward entry only" if args.forward_probe else "local payload only"
                    if args.local_scoop_only else "requested bounded trips only; whole-pile criterion remains all 160"),
                "local_handoffs": handoffs, "completions": completions, "safety": flags,
                "prepare_source_entry": args.prepare_source_entry, "entry_preparations": setup_history,
                "clear_entry_path": args.clear_entry_path, "terminal_snapshot": terminal_snapshot,
                "approach_material_face": args.approach_material_face,
                "match_required_load": args.match_required_load,
                "distance_aware_cut": args.distance_aware_cut,
                "align_source_envelope": args.align_source_envelope,
                "repeat_source_alignment": args.repeat_source_alignment,
                "realign_checkpoint": args.realign_checkpoint,
                "source_return_trace": route_trace,
                "forward_gate_trace": forward_gate_trace,
                "terminal_snapshot_after_auto_reset": auto_reset and not bool(before_reset),
                "episode_auto_reset_occurred": auto_reset,
                "final_phase": before_reset["phase"] if auto_reset and before_reset else int(task._expert_phase[0]), "executed_action_sha256": action_hash.hexdigest(),
                "source_sha256": source_hashes}
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + "\n")
            progress(reason)
            print(json.dumps({k: report[k] for k in ("passed", "stop_reason", "completed_canary_trips",
                "stable_delivered_particles", "whole_pile_success")}), flush=True)
    finally:
        if clip is not None:
            clip.close()
        env.close()


try:
    main()
except Exception as error:
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"passed": False, "error": str(error), "traceback": traceback.format_exc()}) + "\n")
    raise
finally:
    simulation_app.close()
