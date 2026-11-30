#!/usr/bin/env python3
"""Replay a training-case failure and record a state-triggered expert intervention."""

import argparse
import hashlib
import json
import signal
from pathlib import Path
import sys
import time
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--fixture", type=Path, required=True)
parser.add_argument("--failed-evaluation", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--randomization", type=Path)
parser.add_argument("--adaptive-loading", action="store_true", default=True)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=True, livestream=0)
args = parser.parse_args()
if not args.headless or not args.enable_cameras or args.livestream:
    parser.error("Use one headless environment and one camera.")
simulation_app = AppLauncher(args).app


def interrupted(signum, _frame):
    raise RuntimeError(f"Local collection interrupted by signal {signum}.")


signal.signal(signal.SIGTERM, interrupted)

import gymnasium as gym
import imageio_ffmpeg
import numpy as np
from PIL import Image
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
from lerobot_bridge.granular_contract import (FEATURES, FPS, IMAGE_KEY, LOCAL_RECORDING_SCOPE,
    LOCAL_STAGING_SCHEMA, build_dataset_contract, load_staged_episode)
from lerobot_bridge.staging import sha256_file
from lerobot_bridge.granular_randomization import perturb_vehicle_entry, validate_spec
from wheel_loader_task import WHOLE_PILE_TRANSFER_TASK_ID
from wheel_loader_task.granular_asset_paths import loader_usd_path, granule_usd_path
from wheel_loader_task.event_driven_scoop_expert import EventDrivenScoopExpert
from wheel_loader_task.single_scoop_snapshot import read_snapshot, restore_snapshot, save_snapshot, write_snapshot
from wheel_loader_task.whole_pile_transfer_env import WholePileContinuation160EnvCfg
from wheel_loader_task.whole_pile_vision_env import WholePileVisionSceneCfg
from wheel_loader_task.whole_pile_vision_contract import build_whole_pile_vision_contract


def main():
    args.output_dir.mkdir(parents=True, exist_ok=False)
    input_fixture_sha256 = sha256_file(args.fixture)
    if args.randomization is not None:
        raise ValueError("Interventions restore the already randomized source state without perturbing it again.")
    failed_path = args.failed_evaluation / "report.json"
    failure = json.loads(failed_path.read_text())
    if (not failure.get("evaluation_completed") or failure.get("passed") or failure.get("actor") != "act"
        or failure.get("development_split") != "train" or any(failure["hard_safety_violations"].values())):
        raise ValueError("Use a measured, nonhazardous ACT failure from a training condition only.")
    if (input_fixture_sha256 != failure["initial_state_sha256"]
        or sha256_file(args.fixture.parent / "manifest.json") != failure["source_manifest_sha256"]):
        raise ValueError("The initial state is not the one used by the failed policy.")
    with np.load(args.failed_evaluation / "artifacts/trajectory.npz") as history:
        prefix_actions = history["action"].copy()
        prefix_states = history["state"].copy()
    if (prefix_actions.shape != (540, 4) or prefix_states.shape != (540, 23)
        or hashlib.sha256(prefix_actions.tobytes()).hexdigest() != failure["action_sha256"]):
        raise ValueError("The complete failed local action prefix is required.")
    source_paths = sorted((PROJECT_ROOT / "isaaclab/wheel_loader_task").glob("*.py")) + [
        Path(__file__), PROJECT_ROOT / "isaaclab/lerobot_bridge/granular_contract.py",
        PROJECT_ROOT / "isaaclab/lerobot_bridge/granular_randomization.py"]
    source_hashes = {str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in source_paths}
    cfg = WholePileContinuation160EnvCfg()
    cfg.seed = 42
    cfg.sim.device = args.device
    cfg.scene = WholePileVisionSceneCfg(num_envs=1, env_spacing=24.0, replicate_physics=True, clone_in_fabric=True)
    cfg.expert_later_retry_entry_offset_m = -0.20
    cfg.expert_stage_later_load = True
    cfg.expert_lift_before_curl = True
    cfg.expert_later_cleanup_scoops = True
    # Keep the original task type and tensor buffers for strict checkpoint
    # compatibility. The mounted camera adapter reads robot-only observations.
    env = gym.make(WHOLE_PILE_TRANSFER_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = True
    camera = task.scene["policy_camera"]
    writer = imageio_ffmpeg.write_frames(str(args.output_dir / "policy_camera.mp4"), (320, 240),
        fps=FPS, codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=8,
        macro_block_size=1, output_params=["-movflags", "+faststart", "-preset", "veryfast", "-threads", "2"],
        ffmpeg_log_level="warning")
    writer.send(None)
    columns = {key: [] for key in FEATURES if key != IMAGE_KEY}
    action_hasher = hashlib.sha256()
    local_action_hasher = hashlib.sha256()
    process = psutil.Process()
    peak_rss, started = process.memory_info().rss, time.perf_counter()
    milestone, handoff, completion = False, None, None
    stop_reason = "local_delivery_budget_exhausted"
    last_frame = None
    try:
        with torch.inference_mode():
            env.reset(seed=42)
            # Populate the simulator's step-only buffers before strict restore.
            env.step(task.state_feedback_expert_action())
            snapshot = read_snapshot(args.fixture)
            randomization = None
            if args.randomization is not None:
                randomization = json.loads(args.randomization.read_text())
                validate_spec(randomization)
                if randomization["fixture_sha256"] != input_fixture_sha256:
                    raise ValueError("Randomization references a different source fixture.")
                snapshot = perturb_vehicle_entry(snapshot, randomization)
            restore_snapshot(task, snapshot)
            if randomization is not None:
                task._compute_task_state()
                task._compute_feed_state()
                task._compute_hopper_state()
                task._compute_hopper_clearance()
                task._compute_wheel_material_state()
                if bool(task._wheel_material_contact_violation[0] | task._hopper_safety_violation[0]):
                    raise ValueError("Randomized initial pose violates physical clearance.")
            replay_max_error = 0.0
            for tick, (command, recorded_state) in enumerate(zip(prefix_actions, prefix_states, strict=True)):
                current = task._get_state_observation()[0, 3:26].cpu().numpy()
                error = float(np.abs(current - recorded_state).max())
                replay_max_error = max(replay_max_error, error)
                if error > 1e-3:
                    raise ValueError(f"Learner prefix replay drifted at tick {tick}: {error}")
                action = torch.as_tensor(command, device=task.device).reshape(1, 4)
                task._expert_actions.copy_(action)
                _, _, terminated, truncated, extras = env.step(action)
                if bool((terminated | truncated)[0]) or any(bool(extras["task_metrics"][key][0]) for key in
                    ("wheel_material_contact_violation", "hopper_safety_violation", "out_of_bounds")):
                    raise ValueError("The failed learner prefix could not be safely reproduced.")
            origin = int(task.episode_length_buf[0])
            previous_cycles = int(task._cycle_count[0])
            if previous_cycles != 2 or origin != 7708:
                raise ValueError("Intervention requires the 18-second failed prefix after two unloads.")
            initial_delivery = task.extras["whole_pile"]["stable_in_receiver"][0].clone()
            initial_ids = set(initial_delivery.nonzero().flatten().tolist())
            task._advance_expert_phase(task._cycle_count == previous_cycles, 2, task.episode_length_buf)
            write_snapshot(args.output_dir / "initial_state.pt", save_snapshot(task))
            intervention_state_sha256 = sha256_file(args.output_dir / "initial_state.pt")
            expert = EventDrivenScoopExpert(task)
            task.sim.render()
            local_steps = expert.scoop_steps + expert.lift_steps
            for index in range(round(80 / task.step_dt)):
                camera_data = camera.data
                frame = int(camera.frame.torch[0])
                if last_frame is not None and frame != last_frame + 1:
                    raise RuntimeError(f"A repeated camera frame occurred at local row {index}.")
                last_frame = frame
                rgb = camera_data.output["rgb"].torch[0].cpu().numpy()
                if rgb.shape != (240, 320, 3) or rgb.dtype != np.uint8:
                    raise ValueError("Local camera dimensions drifted.")
                raw = task._get_state_observation()[0].cpu().numpy()
                if index < local_steps:
                    action = expert.action(index)
                    if action is None:
                        handoff = expert.result
                        stop_reason = "event_expert_rejected_before_local_window_end"
                        break
                    local_action_hasher.update(action[0].cpu().numpy().tobytes())
                else:
                    if handoff is None:
                        assert expert.action(index) is None
                        handoff = expert.result
                        if not handoff["accepted"]:
                            stop_reason = "local_scoop_rejected"
                            break
                        task.seam_roll_result = {"trip": previous_cycles + 1,
                            "dump_clearance_m": float(cfg.expert_receiver_clearance_dump_m)}
                        task._advance_expert_phase(task._cycle_count == previous_cycles, 8, task.episode_length_buf)
                    action = task.state_feedback_expert_action()
                if index in (0, 90, local_steps - 1):
                    Image.fromarray(rgb).save(args.output_dir / f"local_{index:04d}.png")
                action_array = action[0].cpu().numpy()
                writer.send(np.ascontiguousarray(rgb))
                action_hasher.update(action_array.tobytes())
                row = {
                    "observation.state": raw[3:26], "action": action_array, "sim.privileged_state": raw,
                    "sim.timestamp_s": [(origin + index) / FPS], "sim.camera_frame": [frame],
                    "sim.camera_intrinsics": camera_data.intrinsic_matrices.torch[0].cpu().numpy().reshape(-1),
                    "sim.camera_pose": torch.cat((camera_data.pos_w.torch[0], camera_data.quat_w_world.torch[0])).cpu().numpy(),
                    "sim.expert_phase": [int(task._expert_phase[0])],
                    "sim.completed_cycles": [int(task._cycle_count[0])],
                }
                _, reward, terminated, truncated, extras = env.step(action)
                safety, pile = extras["task_metrics"], extras["whole_pile"]
                stable_ids = set(pile["stable_in_receiver"][0].nonzero().flatten().tolist())
                completed = int(safety["completed_cycles"][0])
                flags = {key: bool(safety[key][0]) for key in
                         ("wheel_material_contact_violation", "hopper_safety_violation", "out_of_bounds")}
                if completed > previous_cycles:
                    confirmed = set(handoff["transport_retained_ids"]).intersection(stable_ids - initial_ids)
                    milestone = (initial_ids.issubset(stable_ids) and not any(flags.values())
                                 and len(confirmed) >= handoff["required_particles"])
                    completion = {"cycle": completed, "step": origin + index + 1,
                                  "stable_delivered": len(stable_ids), "new_ids": sorted(stable_ids - initial_ids),
                                  "lost_ids": sorted(initial_ids - stable_ids)}
                    stop_reason = "local_skill_and_delivery_verified" if milestone else "delivery_certificate_failed"
                done = bool((terminated | truncated)[0]) or completion is not None
                row.update({"next.reward": [float(reward[0])], "next.done": [done],
                    "next.truncated": [bool(truncated[0]) or completion is not None],
                    "next.success": [bool(safety["success"][0])], "sim.milestone_success": [milestone],
                    "next.stable_delivered": [len(stable_ids)]})
                for key, value in row.items():
                    columns[key].append(np.asarray(value, dtype=FEATURES[key]["dtype"]).reshape(FEATURES[key]["shape"]))
                peak_rss = max(peak_rss, process.memory_info().rss)
                if index % 300 == 0:
                    print(f"Local RGB row={index} cut={expert.target_x_m:.3f} stable_delivered={len(stable_ids)}", flush=True)
                    (args.output_dir / "progress.json").write_text(json.dumps({
                        "status": "running", "samples": index + 1, "completed_cycles": completed,
                        "stable_delivered": len(stable_ids), "process_rss_gib": process.memory_info().rss / 1024**3,
                        "wall_seconds": time.perf_counter() - started,
                    }) + "\n")
                if done:
                    break
    finally:
        # Interrupted recordings remain diagnostic-only, with their last
        # completed numeric rows available for investigating the interruption.
        completed_rows = min(map(len, columns.values()))
        if completed_rows:
            np.savez_compressed(args.output_dir / "partial.npz",
                                **{key: np.stack(value[:completed_rows]) for key, value in columns.items()})
        writer.close()
        env.close()
    arrays = {key: np.stack(value) for key, value in columns.items()}
    np.savez_compressed(args.output_dir / "episode.npz", **arrays)
    interface = build_whole_pile_vision_contract()
    contract = build_dataset_contract(WHOLE_PILE_TRANSFER_TASK_ID, interface,
        sha256_file(loader_usd_path()), sha256_file(granule_usd_path()), recording_scope=LOCAL_RECORDING_SCOPE)
    manifest = {
        "schema": LOCAL_STAGING_SCHEMA, "status": "complete" if milestone else "failed",
        "dataset_contract": contract, "samples": len(arrays["action"]), "fps": FPS,
        "recording_origin_step": origin, "from_initial_reset": False, "checkpoint_sha256": intervention_state_sha256,
        "checkpoint_path": str((args.output_dir / "initial_state.pt").resolve()), "restore_scope": "observable_physics_controller_buffers_and_rng",
        "randomization": randomization,
        "teacher_profile": "withdrawal_triggered_lift_v3",
        "initial_state_sha256": intervention_state_sha256,
        "intervention_provenance": {"failed_evaluation_report": str(failed_path.resolve()),
            "failed_evaluation_report_sha256": sha256_file(failed_path),
            "parent_initial_state_sha256": input_fixture_sha256,
            "learner_prefix_action_sha256": failure["action_sha256"], "learner_prefix_steps": 540,
            "learner_prefix_robot_state_max_error": replay_max_error,
            "replay_observation_scope": "robot_state_only_with_full_initial_checkpoint_and_exact_action_prefix",
            "source_split": "train", "expert_source": "scripted_privileged_feedback_controller",
            "human_intervention": False, "failed_policy_frames_exported_as_expert": False},
        "contact_warm_start_restored": False, "seed": 42, "camera_count": 1, "headless": True,
        "cycles": [completion] if completion else [], "scoops": {str(previous_cycles + 1): {
            "trip": previous_cycles + 1, "start_step": origin, "stop_step": origin + local_steps,
            "handoff": "reverse_clear" if handoff and handoff["accepted"] else "reverse_retry",
            "pile_selected_local_expert": handoff}},
        "whole_pile_completed": bool(arrays["next.success"][-1, 0]), "recording_truncated": True,
        "milestone_success": milestone, "stop_reason": stop_reason,
        "action_sha256": action_hasher.hexdigest(), "local_action_sha256": local_action_hasher.hexdigest(),
        "artifacts": {name: {"sha256": sha256_file(args.output_dir / name), "bytes": (args.output_dir / name).stat().st_size}
                      for name in ("episode.npz", "policy_camera.mp4")},
        "source_sha256": source_hashes,
        "resources": {"peak_process_rss_gib": round(peak_rss / 1024**3, 3),
                      "wall_seconds": round(time.perf_counter() - started, 3)}, "training_started": False,
    }
    if any(sha256_file(PROJECT_ROOT / name) != digest for name, digest in source_hashes.items()):
        raise RuntimeError("Collection source changed during the recorded rollout.")
    if sha256_file(args.fixture) != input_fixture_sha256:
        raise RuntimeError("Source fixture changed during the recorded rollout.")
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    (args.output_dir / "partial.npz").unlink(missing_ok=True)
    (args.output_dir / "progress.json").write_text(json.dumps({
        "status": "finished", "samples": manifest["samples"], "passed": milestone, "stop_reason": stop_reason,
    }) + "\n")
    if milestone:
        load_staged_episode(args.output_dir)
    report = {"passed": milestone, "staging_dir": str(args.output_dir.resolve()), "samples": manifest["samples"],
              "stop_reason": stop_reason, "cut_target_x_m": expert.target_x_m,
              "from_initial_reset": False, "local_handoff": handoff, "completion": completion,
              "resources": manifest["resources"], "training_started": False}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not milestone:
        raise RuntimeError(f"Local camera canary failed: {stop_reason}")


try:
    main()
except Exception as error:
    args.report.parent.mkdir(parents=True, exist_ok=True)
    failure = json.loads(args.report.read_text()) if args.report.exists() else {"passed": False}
    failure.update(error=str(error), traceback=traceback.format_exc())
    args.report.write_text(json.dumps(failure, indent=2, allow_nan=False) + "\n")
    traceback.print_exc()
    raise
finally:
    simulation_app.close()
