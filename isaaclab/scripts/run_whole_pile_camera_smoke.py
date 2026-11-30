#!/usr/bin/env python3
"""Check the granular RGB observation interface with bounded diagnostic output."""

import argparse
import json
from pathlib import Path
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--sensor-clock-origin", type=float, default=0.0)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=True, livestream=0)
args = parser.parse_args()
if not args.headless or not args.enable_cameras or args.livestream:
    parser.error("Camera smoke requires headless rendering and one camera.")
simulation_app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
from PIL import Image
import torch
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wheel_loader_task import WHOLE_PILE_VISION_TASK_ID
from wheel_loader_task.whole_pile_vision_env import WholePileVisionEnvCfg
from wheel_loader_task.whole_pile_vision_contract import build_whole_pile_vision_contract


def main():
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cfg = WholePileVisionEnvCfg()
    cfg.seed = 42
    cfg.sim.device = args.device
    env = gym.make(WHOLE_PILE_VISION_TASK_ID, cfg=cfg)
    task = env.unwrapped
    states, privileged, actions, camera_frames, timestamps = [], [], [], [], []
    image_std_min = float("inf")
    previews = []
    try:
        observation, extras = env.reset(seed=42)
        if args.sensor_clock_origin:
            # Exercise long-uptime float32 scheduling without advancing the
            # physical scene for hundreds of seconds during a sensor test.
            wp.to_torch(task.policy_camera._timestamp).fill_(args.sensor_clock_origin)
            wp.to_torch(task.policy_camera._timestamp_last_update).fill_(args.sensor_clock_origin)
            task.common_step_counter = round(args.sensor_clock_origin / task.step_dt)
            task._last_camera_frame.fill_(-1)
            observation = task._get_observations()
            extras = task.extras
        with torch.inference_mode():
            for step in range(180):
                policy = observation["policy"]
                assert policy["state"].shape == (1, 23)
                assert policy["rgb"].shape == (1, 240, 320, 3)
                assert policy["rgb"].dtype == torch.uint8
                raw = task._get_state_observation()
                torch.testing.assert_close(policy["state"], raw[:, 3:26], rtol=0, atol=0)
                assert raw.shape == (1, 996)
                image = policy["rgb"][0].cpu().numpy()
                image_std_min = min(image_std_min, float(image.std()))
                if step in (0, 75, 179):
                    path = args.output_dir / f"policy_view_step_{step:03d}.png"
                    Image.fromarray(image).save(path)
                    previews.append(str(path))
                metadata = extras["sensor_metadata"]["policy_camera"]
                action = task.state_feedback_expert_action()
                states.append(policy["state"][0].cpu().numpy())
                privileged.append(raw[0].cpu().numpy())
                actions.append(action[0].cpu().numpy())
                camera_frames.append(int(metadata["frame"][0]))
                timestamps.append(float(metadata["timestamp_s"][0]))
                observation, _, terminated, truncated, extras = env.step(action)
                if bool((terminated | truncated)[0]):
                    raise RuntimeError("Camera smoke terminated before its bounded sensor check finished.")
    finally:
        env.close()
    if not np.all(np.diff(camera_frames) == 1):
        raise RuntimeError("The policy camera did not deliver one fresh frame per control tick.")
    if not np.allclose(np.diff(timestamps), 1 / 30, atol=1e-4):
        raise RuntimeError("The policy camera timestamp rate drifted.")
    if image_std_min < 5.0:
        raise RuntimeError("The policy camera produced a nearly uniform image.")
    np.savez_compressed(
        args.output_dir / "diagnostic_samples.npz",
        actor_state=np.stack(states), privileged_qa=np.stack(privileged), action=np.stack(actions),
        camera_frame=np.asarray(camera_frames), timestamp_s=np.asarray(timestamps),
    )
    report = {
        "schema": "wheel_loader_granular_camera_smoke_v1", "passed": True,
        "task_id": WHOLE_PILE_VISION_TASK_ID, "seed": 42, "samples": len(states),
        "scope": "six_second_sensor_smoke", "complete_task_episode": False,
        "sensor_clock_origin_s": args.sensor_clock_origin,
        "headless": True, "camera_count": 1, "camera_hz": 30,
        "rgb_shape": [240, 320, 3], "actor_state_dim": 23, "privileged_qa_dim": 996,
        "proprio_matches_robot_only_projection": True,
        "minimum_image_std": image_std_min,
        "contract": build_whole_pile_vision_contract(), "previews": previews,
        "training_started": False, "resources": {},
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Granular camera smoke passed with {len(states)} fresh RGB/state/action samples", flush=True)


try:
    main()
finally:
    simulation_app.close()
