#!/usr/bin/env python3
"""Record one four-trip granular rollout with streamed RGB and bounded host arrays."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=True, livestream=0)
args = parser.parse_args()
if not args.headless or not args.enable_cameras or args.livestream:
    parser.error("Granular collection requires headless rendering and one camera.")
simulation_app = AppLauncher(args).app

import gymnasium as gym
import imageio_ffmpeg
import numpy as np
from PIL import Image
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
from lerobot_bridge.granular_contract import FEATURES, FPS, IMAGE_KEY, STAGING_SCHEMA, build_dataset_contract
from lerobot_bridge.staging import sha256_file
from wheel_loader_task import WHOLE_PILE_VISION_TASK_ID
from wheel_loader_task.granular_asset_paths import loader_usd_path, granule_usd_path
from wheel_loader_task.whole_pile_vision_env import WholePileVisionEnvCfg
from wheel_loader_task.whole_pile_vision_contract import build_whole_pile_vision_contract


def main():
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    cfg = WholePileVisionEnvCfg()
    cfg.seed = 42
    cfg.sim.device = args.device
    interface = build_whole_pile_vision_contract()
    ranges = [list(cfg.wheel_target_range), list(cfg.steering_target_range),
              list(cfg.boom_target_range), list(cfg.bucket_target_range)]
    if ranges != interface["physical_action_ranges"]:
        raise ValueError("Runtime action ranges differ from the visual data contract.")
    contract = build_dataset_contract(WHOLE_PILE_VISION_TASK_ID, interface,
                                      sha256_file(loader_usd_path()), sha256_file(granule_usd_path()))
    columns = {key: [] for key in FEATURES if key != IMAGE_KEY}
    env = gym.make(WHOLE_PILE_VISION_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = True
    encoder = imageio_ffmpeg.write_frames(
        str(output / "policy_camera.mp4"), (320, 240), fps=FPS, codec="libx264",
        pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=8, macro_block_size=1,
        output_params=["-movflags", "+faststart", "-preset", "veryfast", "-threads", "2"],
        ffmpeg_log_level="warning",
    )
    encoder.send(None)
    started = time.perf_counter()
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    action_hash = hashlib.sha256()
    cycles = []
    scoops = {}
    previous_delivery = set()
    previewed = set()
    stop_reason = "control_step_limit"
    milestone = False
    previous_camera_frame = None
    previous_camera_time = None
    try:
        np.random.seed(42)
        torch.manual_seed(42)
        observation, extras = env.reset(seed=42)
        with torch.inference_mode():
            for step in range(1, 14401):
                policy = observation["policy"]
                rgb = policy["rgb"][0].cpu().numpy()
                metadata = extras["sensor_metadata"]["policy_camera"]
                camera_frame = int(metadata["frame"][0])
                camera_time = float(metadata["timestamp_s"][0])
                if previous_camera_frame is not None and (
                    camera_frame != previous_camera_frame + 1
                    or abs(camera_time - previous_camera_time - 1 / FPS) > 1e-3
                ):
                    raise RuntimeError(f"Camera/control synchronization failed at sample {step - 1}.")
                previous_camera_frame, previous_camera_time = camera_frame, camera_time
                state = policy["state"][0].cpu().numpy()
                raw = task._get_state_observation()[0].cpu().numpy()
                np.testing.assert_array_equal(state, raw[3:26])
                action = task.state_feedback_expert_action()
                phase = int(task._expert_phase[0])
                trip = int(task._cycle_count[0]) + 1
                if phase == 2 and trip not in previewed:
                    Image.fromarray(rgb).save(output / f"trip_{trip}_source.png")
                    previewed.add(trip)
                if task.seam_roll_result is not None:
                    result = task.seam_roll_result
                    scoops.setdefault(str(result["trip"]), result)
                encoder.send(np.ascontiguousarray(rgb))
                action_array = action[0].cpu().numpy()
                action_hash.update(action_array.tobytes())
                row = {
                    "observation.state": state, "action": action_array, "sim.privileged_state": raw,
                    "sim.timestamp_s": [float(metadata["timestamp_s"][0])],
                    "sim.camera_frame": [int(metadata["frame"][0])],
                    "sim.camera_intrinsics": metadata["intrinsic_matrix"][0].cpu().numpy().reshape(-1),
                    "sim.camera_pose": torch.cat((metadata["position_w"][0], metadata["quaternion_xyzw_w"][0])).cpu().numpy(),
                    "sim.expert_phase": [phase], "sim.completed_cycles": [trip - 1],
                }
                observation, reward, terminated, truncated, extras = env.step(action)
                safety = extras["task_metrics"]
                stable = extras["whole_pile"]["stable_in_receiver"][0]
                completed = int(safety["completed_cycles"][0])
                done = bool((terminated | truncated)[0])
                if completed > len(cycles):
                    delivered = set(stable.nonzero().flatten().tolist())
                    cycles.append({"cycle": completed, "step": step, "stable_delivered": len(delivered),
                                   "new_ids": sorted(delivered - previous_delivery),
                                   "lost_ids": sorted(previous_delivery - delivered)})
                    previous_delivery = delivered
                    print(f"RGB collection step {step}: trip {completed}, stable delivered {len(delivered)}", flush=True)
                flags = [bool(safety[key][0]) for key in (
                    "wheel_material_contact_violation", "hopper_safety_violation", "out_of_bounds"
                )]
                if completed == 4:
                    fourth = scoops.get("4", {}).get("pile_selected_local_expert", {})
                    matched = set(fourth.get("transport_retained_ids", [])).intersection(cycles[3]["new_ids"])
                    milestone = (len(matched) >= fourth.get("required_particles", 2)
                                 and not any(flags) and not any(cycle["lost_ids"] for cycle in cycles))
                    stop_reason = "four_trip_recording_boundary" if milestone else "milestone_validation_failed"
                row.update({
                    "next.reward": [float(reward[0])], "next.done": [done or completed == 4],
                    "next.truncated": [bool(truncated[0]) or completed == 4],
                    "next.success": [bool(safety["success"][0])],
                    "sim.milestone_success": [milestone], "next.stable_delivered": [int(stable.sum())],
                })
                for key, value in row.items():
                    feature = FEATURES[key]
                    columns[key].append(np.asarray(value, dtype=feature["dtype"]).reshape(feature["shape"]))
                peak_rss = max(peak_rss, process.memory_info().rss)
                if step % 900 == 0:
                    print(f"RGB collection step {step}: phase {phase}, trips {completed}", flush=True)
                if done or completed == 4:
                    if done:
                        stop_reason = "environment_termination"
                    break
    finally:
        encoder.close()
        env.close()

    arrays = {key: np.stack(values) for key, values in columns.items()}
    np.savez_compressed(output / "episode.npz", **arrays)
    samples = len(arrays["action"])
    source_files = (
        "wheel_loader_task/whole_pile_transfer_env.py", "wheel_loader_task/whole_pile_vision_env.py",
        "wheel_loader_task/pile_scoop_expert.py", "wheel_loader_task/pile_cut_selection.py",
        "wheel_loader_task/single_scoop_controller.py", "wheel_loader_task/single_scoop_metrics.py",
        "wheel_loader_task/wheel_loader_granular_multicycle_env.py",
        "wheel_loader_task/wheel_loader_granular_multicycle_env_cfg.py",
        "wheel_loader_task/wheel_loader_granular_multicycle_scene_cfg.py",
    )
    manifest = {
        "schema": STAGING_SCHEMA, "status": "complete" if milestone else "failed",
        "dataset_contract": contract, "samples": samples, "fps": FPS,
        "seed": 42, "headless": True, "camera_count": 1, "cycles": cycles, "scoops": scoops,
        "whole_pile_completed": bool(arrays["next.success"][-1, 0]),
        "recording_truncated": True, "milestone_success": milestone, "stop_reason": stop_reason,
        "action_sha256": action_hash.hexdigest(),
        "artifacts": {name: {"sha256": sha256_file(output / name), "bytes": (output / name).stat().st_size}
                      for name in ("episode.npz", "policy_camera.mp4")},
        "source_sha256": {name: sha256_file(PROJECT_ROOT / "isaaclab" / name) for name in source_files},
        "resources": {"peak_process_rss_gib": round(peak_rss / 1024**3, 3),
                      "wall_seconds": round(time.perf_counter() - started, 3)},
        "training_started": False,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    report = {"passed": milestone, "staging_dir": str(output), "samples": samples,
              "cycles": cycles, "stop_reason": stop_reason, "resources": manifest["resources"],
              "training_started": False}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    if not milestone:
        raise RuntimeError(f"Granular recording failed: {stop_reason}.")


try:
    main()
except Exception as error:
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"passed": False, "error": str(error), "resources": {}}) + "\n")
    traceback.print_exc()
    raise
finally:
    simulation_app.close()
