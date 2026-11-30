#!/usr/bin/env python3
"""Render the repaired granular scoop-analysis scene with one bounded env."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--settle-steps", type=int, default=60)
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--single-view", action="store_true")
parser.add_argument("--entry-layout", choices=("legacy", "flared", "transfer-apron",
    "steeper-transfer-apron", "gravity-funnel-apron"),
    help="Scene layout. Transfer-apron snapshots select their own layout by default.")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=True)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import psutil
import torch
from PIL import Image

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from wheel_loader_task import GRANULAR_MULTICYCLE_TASK_ID  # noqa: E402
from wheel_loader_task.granular_multicycle_layout import (  # noqa: E402
    COMPACT_HOPPER_CENTER_XY,
    RESEARCH_BUCKET_WIDTH_M,
    SOURCE_PICKUP_CENTER_XY,
    SOURCE_TO_COMPACT_HOPPER_M,
)
from wheel_loader_task.wheel_loader_granular_multicycle_env_cfg import (  # noqa: E402
    WheelLoaderGranularMultiCycleEnvCfg,
)


def camera_config() -> CameraCfg:
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/ResearchSceneCamera",
        update_period=0.0,
        height=720,
        width=1280,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=28.0,
            focus_distance=18.0,
            horizontal_aperture=24.0,
            clipping_range=(0.1, 1000.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            convention="world",
        ),
    )


def rgb_frame(camera) -> np.ndarray:
    output = camera.data.output["rgb"]
    tensor = output.torch if hasattr(output, "torch") else output
    rgb = tensor[0, ..., :3].detach().cpu().numpy()
    if rgb.dtype != np.uint8:
        if float(np.nanmax(rgb)) <= 1.0:
            rgb = rgb * 255.0
        rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(rgb)


def main() -> None:
    if args.settle_steps < 1 or args.settle_steps > 75:
        raise ValueError("--settle-steps must lie in [1, 75].")
    task_id = GRANULAR_MULTICYCLE_TASK_ID
    saved = None
    if args.checkpoint:
        from wheel_loader_task import WHOLE_PILE_TRANSFER_TASK_ID
        from wheel_loader_task.whole_pile_transfer_env import WholePileContinuation160EnvCfg
        from wheel_loader_task.single_scoop_snapshot import read_snapshot, restore_snapshot
        cfg = WholePileContinuation160EnvCfg()
        task_id = WHOLE_PILE_TRANSFER_TASK_ID
        saved = read_snapshot(args.checkpoint)
    else:
        cfg = WheelLoaderGranularMultiCycleEnvCfg()
    cfg.seed = 42
    cfg.scene.num_envs = 1
    cfg.scene.replicate_physics = False
    cfg.scene.clone_in_fabric = False
    cfg.sim.device = args.device
    layout = args.entry_layout
    if layout is None:
        compatibility = saved["compatibility"] if saved else {}
        if compatibility.get("gravity_funnel_apron"):
            layout = "gravity-funnel-apron"
        elif compatibility.get("steeper_transfer_apron"):
            layout = "steeper-transfer-apron"
        else:
            layout = "transfer-apron" if compatibility.get("transfer_apron_v1") else "legacy"
    if layout in ("transfer-apron", "steeper-transfer-apron", "gravity-funnel-apron"):
        from wheel_loader_task.wheel_loader_granular_multicycle_scene_cfg import apply_transfer_apron
        from wheel_loader_task import transfer_apron_layout
        cfg.transfer_apron_v1 = True
        cfg.gravity_funnel_apron = layout == "gravity-funnel-apron"
        cfg.steeper_transfer_apron = layout in ("steeper-transfer-apron", "gravity-funnel-apron")
        apply_transfer_apron(cfg.scene, steeper=cfg.steeper_transfer_apron,
            funnel=cfg.gravity_funnel_apron)
        if cfg.gravity_funnel_apron:
            cfg.particle_mass_kg = transfer_apron_layout.FUNNEL_PARTICLE_MASS_KG
    elif layout == "flared":
        from wheel_loader_task.wheel_loader_granular_multicycle_scene_cfg import apply_flared_entry
        apply_flared_entry(cfg.scene)
    cfg.sim.render_interval = 100000
    cfg.scene.research_scene_camera = camera_config()

    process = psutil.Process()
    peak_rss = process.memory_info().rss
    started = time.perf_counter()
    env = gym.make(task_id, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = True
    camera = task.scene["research_scene_camera"]
    observation, _ = env.reset(seed=42)
    if observation["policy"].shape != (1, cfg.state_observation_dim):
        raise RuntimeError("Unexpected observation shape during scene rendering.")

    extras = {}
    try:
        with torch.inference_mode():
            if args.checkpoint:
                env.step(task.state_feedback_expert_action())
                restore_snapshot(task, saved)
                extras = task.extras
            for _ in range(0 if args.checkpoint else args.settle_steps):
                action = task.state_feedback_expert_action()
                _, _, terminated, truncated, extras = env.step(action)
                peak_rss = max(peak_rss, process.memory_info().rss)
                if bool(terminated[0].item()) or bool(truncated[0].item()):
                    raise RuntimeError("Scene terminated during bounded settling.")

        metrics = extras.get("task_metrics", {})
        wheel_contact = bool(
            metrics.get(
                "wheel_material_contact_violation",
                torch.ones(1, dtype=torch.bool, device=task.device),
            )[0].item()
        )
        if wheel_contact:
            raise RuntimeError("Wheel-material hard gate failed before rendering.")

        args.output_dir.mkdir(parents=True, exist_ok=True)
        views = {
            "granular_research_scene.png": (
                (17.0, -16.0, 13.0),
                (4.8, -2.8, 0.55),
            ),
            "granular_source_clearance.png": (
                (12.5, -8.5, 6.5),
                (3.9, 0.0, 0.55),
            ),
        }
        if args.single_view:
            overview = ((19.0, -18.0, 16.0), (4.2, -2.4, 0.60)) if layout.endswith("transfer-apron") else views[
                "granular_research_scene.png"]
            views = {"loader_current_episode.png": overview}
        image_paths: list[str] = []
        for filename, (eye, target) in views.items():
            camera.set_world_poses_from_view(
                eyes=torch.tensor([eye], device=task.device),
                targets=torch.tensor([target], device=task.device),
            )
            for _ in range(4):
                task.sim.render()
                task.scene.update(0.0)
            frame = rgb_frame(camera)
            if frame.shape != (720, 1280, 3) or float(frame.std()) < 8.0:
                raise RuntimeError(f"Invalid rendered frame for {filename}.")
            path = args.output_dir / filename
            Image.fromarray(frame, mode="RGB").save(path, format="PNG", optimize=True)
            image_paths.append(str(path.resolve()))

        if args.checkpoint:
            torch.testing.assert_close(task.loader.data.root_link_pose_w.torch.cpu(), saved["physics"]["root_pose"], atol=1e-5, rtol=0)
            torch.testing.assert_close(task.cubes.data.body_link_pose_w.torch.cpu(), saved["physics"]["particle_pose"], atol=1e-5, rtol=0)

        report = {
            "schema": "wheel_loader_granular_research_scene_render_v1",
            "entry_layout": layout,
            "status": "passed",
            "task_id": task_id,
            "checkpoint": None if args.checkpoint is None else str(args.checkpoint.resolve()),
            "episode_step": int(task.episode_length_buf[0]),
            "completed_cycles": int(task._cycle_count[0]),
            "render_did_not_advance_checkpoint_physics": bool(args.checkpoint),
            "headless": True,
            "camera_count": 1,
            "resolution": [1280, 720],
            "settle_steps": 0 if args.checkpoint else args.settle_steps,
            "simulated_seconds": round(int(task.episode_length_buf[0]) * task.step_dt, 4),
            "particle_count": int(cfg.particle_count),
            "particle_mass_kg": float(cfg.particle_mass_kg),
            "total_particle_mass_kg": float(cfg.particle_count * cfg.particle_mass_kg),
            "research_bucket_width_m": RESEARCH_BUCKET_WIDTH_M,
            "source_center_xy": SOURCE_PICKUP_CENTER_XY,
            "receiver_center_xy": COMPACT_HOPPER_CENTER_XY,
            "source_to_receiver_m": round(SOURCE_TO_COMPACT_HOPPER_M, 4),
            "wheel_material_contact_violation": wheel_contact,
            "minimum_wheel_material_clearance_m": round(
                float(metrics["minimum_wheel_material_clearance_m"][0].item()), 4
            ),
            "images": image_paths,
            "peak_process_rss_gib": round(peak_rss / 1024**3, 3),
            "wall_seconds": round(time.perf_counter() - started, 3),
            "training_started": False,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.report.with_suffix(args.report.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.report)
        print("GRANULAR_RESEARCH_SCENE_RENDER_PASS " + json.dumps(report))
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
