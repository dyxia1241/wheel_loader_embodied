#!/usr/bin/env python3
"""Evaluate one local ACT skill followed by the unchanged transport supervisor."""

import argparse
import hashlib
import json
from pathlib import Path
import signal
import socket
import sys
import time
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--staging-dir", type=Path, required=True)
parser.add_argument("--actor", choices=("act", "expert_control"), default="act")
parser.add_argument("--socket", type=Path)
parser.add_argument("--training-report", type=Path)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--prepare-entry", action="store_true")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=True, livestream=0)
args = parser.parse_args()
if not args.headless or not args.enable_cameras or args.livestream:
    parser.error("Use one headless environment with one camera.")
if args.actor == "act" and (args.socket is None or args.training_report is None):
    parser.error("ACT evaluation needs its trained report and local policy socket.")
simulation_app = AppLauncher(args).app

import gymnasium as gym
import imageio_ffmpeg
import numpy as np
from PIL import Image
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
from closed_loop.granular_evaluation import LocalScoopEvaluator
from closed_loop.entry_preparation import StationaryBladePreparation
from lerobot_bridge.act_ipc import request
from lerobot_bridge.granular_contract import FPS, load_staged_episode
from lerobot_bridge.staging import sha256_file
from wheel_loader_task import WHOLE_PILE_TRANSFER_TASK_ID
from wheel_loader_task.pile_scoop_expert import PileScoopExpert
from wheel_loader_task.single_scoop_metrics import ScoopMetrics
from wheel_loader_task.single_scoop_snapshot import read_snapshot, restore_snapshot
from wheel_loader_task.whole_pile_transfer_env import WholePileContinuation160EnvCfg
from wheel_loader_task.whole_pile_vision_env import WholePileVisionSceneCfg


def interrupt(signum, _frame):
    raise RuntimeError(f"Deployment interrupted by signal {signum}.")


signal.signal(signal.SIGTERM, interrupt)


def main():
    manifest, _ = load_staged_episode(args.staging_dir)
    initial = args.staging_dir / "initial_state.pt"
    if not initial.exists() or sha256_file(initial) != manifest.get("initial_state_sha256"):
        raise ValueError("Evaluation requires the exact recorded randomized initial state.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cfg = WholePileContinuation160EnvCfg()
    cfg.seed = 42
    cfg.sim.device = args.device
    cfg.scene = WholePileVisionSceneCfg(num_envs=1, env_spacing=24., replicate_physics=True, clone_in_fabric=True)
    cfg.expert_later_retry_entry_offset_m = -.20
    cfg.expert_stage_later_load = True
    cfg.expert_lift_before_curl = True
    cfg.expert_later_cleanup_scoops = True
    env = gym.make(WHOLE_PILE_TRANSFER_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = True
    camera = task.scene["policy_camera"]
    process = psutil.Process()
    started, peak_rss = time.perf_counter(), process.memory_info().rss
    writer, connection = None, None
    hello, handoff, completion = None, None, None
    passed, reason = False, "evaluation_budget_exhausted"
    rows, clipped_rows, last_frame = [], 0, None
    action_hash = hashlib.sha256()
    preparation, prep_report = None, None
    local_start = 0
    flags = {name: False for name in ("wheel_material_contact_violation", "hopper_safety_violation", "out_of_bounds")}
    try:
        with torch.inference_mode():
            env.reset(seed=42)
            env.step(task.state_feedback_expert_action())
            restore_snapshot(task, read_snapshot(initial))
            origin = int(task.episode_length_buf[0])
            previous_cycles = int(task._cycle_count[0])
            if origin != manifest["recording_origin_step"] or previous_cycles != 2:
                raise ValueError("Restored evaluation origin differs from its source recording.")
            initial_ids = set(task.extras["whole_pile"]["stable_in_receiver"][0].nonzero().flatten().tolist())
            task._advance_expert_phase(task._cycle_count == previous_cycles, 2, task.episode_length_buf)
            preparation = StationaryBladePreparation(task) if args.prepare_entry else None
            prep_metrics = ScoopMetrics(task) if preparation is not None else None
            evaluator, teacher = None, None
            if args.actor == "act":
                training = json.loads(args.training_report.read_text())
                connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                connection.settimeout(30)
                connection.connect(str(args.socket))
                hello = request(connection, {"command": "hello"})
                if (hello.get("checkpoint_sha256") != training["checkpoint_sha256"] or hello.get("mode") != training["mode"]
                    or hello.get("state_dim") != 23 or hello.get("action_dim") != 4 or hello.get("device") != "cpu"):
                    raise ValueError("The connected policy differs from the declared trained checkpoint.")
                request(connection, {"command": "reset"})
            writer = imageio_ffmpeg.write_frames(str(args.output_dir / "episode.mp4"), (320, 240), fps=FPS,
                codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=8, macro_block_size=1,
                output_params=["-movflags", "+faststart", "-preset", "veryfast", "-threads", "2"], ffmpeg_log_level="warning")
            writer.send(None)
            task.sim.render()
            for index in range(round(80 / task.step_dt)):
                camera_data = camera.data
                frame = int(camera.frame.torch[0])
                if last_frame is not None and frame != last_frame + 1:
                    raise RuntimeError("Live camera did not advance exactly once per control tick.")
                last_frame = frame
                rgb = camera_data.output["rgb"].torch[0].cpu().numpy()
                raw = task._get_state_observation()[0].cpu().numpy()
                preparing = False
                if preparation is not None and prep_report is None:
                    prep_metrics.update("stationary_preparation")
                    action = preparation.action()
                    if action is None:
                        prep_report = preparation.summary()
                        checked = prep_metrics.summary()
                        prep_report["qualified_lift_peak_count"] = checked["qualified_lift_peak_count"]
                        if checked["qualified_lift_peak_count"] != 0:
                            raise RuntimeError("Preparation picked up material before ACT; refuse learned-skill credit.")
                        local_start = index
                    else:
                        preparing = True
                        raw_action = action[0].cpu().numpy()
                        task._expert_actions.copy_(action)
                local_index = index - local_start
                if not preparing and evaluator is None:
                    evaluator = LocalScoopEvaluator(task)
                    teacher = PileScoopExpert(task, adaptive_loading=True) if args.actor == "expert_control" else None
                if not preparing and local_index < evaluator.local_steps:
                    evaluator.before_action(local_index)
                    if teacher is not None:
                        action = teacher.action(local_index)
                        raw_action = action[0].cpu().numpy()
                    else:
                        response = request(connection, {"command": "act", "state": raw[3:26], "rgb": rgb})
                        if response.get("source") != "trained_act":
                            raise ValueError("Policy response was not produced by the trained ACT.")
                        raw_action = np.asarray(response["action"], dtype=np.float32)
                        if raw_action.shape != (4,) or not np.isfinite(raw_action).all():
                            raise ValueError("Invalid policy action.")
                        clipped_rows += int(bool(np.any(np.abs(raw_action) > 1)))
                        action = torch.as_tensor(np.clip(raw_action, -1, 1), device=task.device).reshape(1, 4)
                    evaluator.observe_executed_action(action)
                    task._expert_actions.copy_(action)
                elif not preparing:
                    if handoff is None:
                        handoff = evaluator.finish()
                        if teacher is not None:
                            assert teacher.action(local_index) is None
                            native = teacher.result
                            consistent = (handoff["accepted"] == native["accepted"]
                                and handoff["transport_retained_ids"] == native["transport_retained_ids"])
                            handoff["expert_control_reference"] = {"accepted": native["accepted"],
                                "transport_retained_ids": native["transport_retained_ids"], "grader_consistent": consistent}
                            if not consistent:
                                raise RuntimeError("Independent local grader disagrees with the scripted expert.")
                        if connection is not None:
                            request(connection, {"command": "shutdown"})
                            connection.close()
                            connection = None
                        if not handoff["accepted"]:
                            reason = "learned_local_scoop_rejected" if teacher is None else "control_local_scoop_rejected"
                            break
                        task.seam_roll_result = {"trip": previous_cycles + 1,
                            "dump_clearance_m": float(cfg.expert_receiver_clearance_dump_m)}
                        task._advance_expert_phase(task._cycle_count == previous_cycles, 8, task.episode_length_buf)
                    action = task.state_feedback_expert_action()
                    raw_action = action[0].cpu().numpy()
                if index == 0 or (not preparing and local_index in (0, 90, evaluator.local_steps - 1)):
                    Image.fromarray(rgb).save(args.output_dir / f"frame_{index:04d}.png")
                writer.send(np.ascontiguousarray(rgb))
                commanded = action[0].cpu().numpy().copy()
                action_hash.update(commanded.tobytes())
                rows.append((raw[3:26].copy(), raw_action.copy(), commanded, frame,
                    0 if preparing else 1 if local_index < evaluator.local_steps else 2))
                _, _, terminated, truncated, extras = env.step(action)
                safety = extras["task_metrics"]
                for key in flags:
                    flags[key] |= bool(safety[key][0])
                stable_ids = set(extras["whole_pile"]["stable_in_receiver"][0].nonzero().flatten().tolist())
                completed = int(safety["completed_cycles"][0])
                if any(flags.values()):
                    reason = "physical_safety_violation"
                    break
                if completed > previous_cycles:
                    certified = set(handoff["transport_retained_ids"]).intersection(stable_ids - initial_ids)
                    passed = initial_ids.issubset(stable_ids) and len(certified) >= handoff["required_particles"]
                    completion = {"cycle": completed, "new_ids": sorted(stable_ids - initial_ids),
                        "certified_delivered_ids": sorted(certified), "lost_ids": sorted(initial_ids - stable_ids)}
                    reason = "local_skill_and_delivery_verified" if passed else "delivery_certificate_failed"
                    break
                if bool((terminated | truncated)[0]):
                    reason = "environment_terminated_before_verified_delivery"
                    break
                peak_rss = max(peak_rss, process.memory_info().rss)
                if index % 300 == 0:
                    print(f"Local evaluation actor={args.actor} row={index} delivered={len(stable_ids)}", flush=True)
    finally:
        if preparation is not None:
            (args.output_dir / "preparation_diagnostics.json").write_text(
                json.dumps(preparation.summary(), indent=2, allow_nan=False) + "\n")
        if connection is not None:
            try:
                request(connection, {"command": "shutdown"})
            except (OSError, EOFError):
                pass
            connection.close()
        if writer is not None:
            writer.close()
        env.close()
    if rows:
        np.savez_compressed(args.output_dir / "trajectory.npz", state=np.stack([row[0] for row in rows]),
            raw_action=np.stack([row[1] for row in rows]), action=np.stack([row[2] for row in rows]),
            camera_frame=np.asarray([row[3] for row in rows]),
            controller=np.asarray([row[4] for row in rows], dtype=np.uint8))
    result = {"schema": "wheel_loader_granular_local_act_evaluation_v1", "passed": passed,
        "evaluation_completed": True, "actor": args.actor, "stop_reason": reason,
        "source_manifest_sha256": sha256_file(args.staging_dir / "manifest.json"),
        "initial_state_sha256": sha256_file(initial), "policy": hello,
        "local_handoff": handoff, "completion": completion, "samples": len(rows),
        "entry_preparation": prep_report, "prepare_entry_requested": args.prepare_entry,
        "local_start_frame": local_start, "local_policy_control_steps": min(max(len(rows) - local_start, 0), 540),
        "controller_names": {"0": "stationary_preparation", "1": args.actor, "2": "scripted_route"},
        "clipped_local_action_rows": clipped_rows, "action_sha256": action_hash.hexdigest(),
        "hard_safety_violations": flags, "expert_fallback_used": False,
        "local_actor_inputs": ["observation.state", "observation.images.policy_camera"],
        "privileged_state_sent_to_actor": False, "route_policy": "unchanged_state_feedback_supervisor",
        "from_initial_reset": False, "whole_pile_success": False, "seed": 42, "num_envs": 1,
        "resources": {"wall_seconds": time.perf_counter() - started, "peak_process_rss_gib": peak_rss / 1024**3},
        "source_sha256": {str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in
            (Path(__file__), PROJECT_ROOT / "isaaclab/closed_loop/granular_evaluation.py",
             PROJECT_ROOT / "isaaclab/closed_loop/entry_preparation.py")}}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"evaluation_completed": True, "passed": passed, "stop_reason": reason}))


try:
    main()
except Exception as error:
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"passed": False, "evaluation_completed": False,
        "error": str(error), "traceback": traceback.format_exc()}, indent=2) + "\n")
    raise
finally:
    simulation_app.close()
