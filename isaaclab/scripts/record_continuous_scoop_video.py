#!/usr/bin/env python3
"""Record a crisp 720p MP4 video of continuous multi-scoop loading in the V6 quarry scene.

Streams RGB frames directly to libx264 via imageio_ffmpeg (constant low RAM).
For target cycles > 2, uses a local recording subclass and recording-only trip
contract without modifying the frozen two-scoop benchmark contract.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import sys
import time

from isaaclab.app import AppLauncher

ISAACLAB_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ISAACLAB_DIR.parent
if str(ISAACLAB_DIR) not in sys.path:
    sys.path.insert(0, str(ISAACLAB_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cycles", type=int, default=4, help="Number of consecutive scoop-dump cycles to record.")
    parser.add_argument(
        "--episode-length-s",
        type=float,
        default=460.0,
        help="Simulation time budget in seconds for the recording run.",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--capture-every",
        type=int,
        default=4,
        help="Capture 1 video frame every N sim steps (at 30 Hz sim & 30 fps output, N=4 yields 4x playback).",
    )
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--no-hud", action="store_true", help="Disable the subtle top-left telemetry HUD.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "docs" / "pics" / "two_scoop_v6_continuous_loading.mp4",
    )
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(headless=True, device="cuda:0", enable_cameras=True, livestream=0)
    return parser.parse_args()


_STAGE_LABELS = {
    "settle": "SETTLE PILE",
    "prepare_source_entry": "ALIGN TO CHUTE",
    "execute_scoop_skill": "LOCAL SCOOP",
    "reverse_clear": "REVERSE CLEAR",
    "transit_to_receiver": "HAUL TO HOPPER",
    "dump_and_verify": "DUMP & VERIFY",
    "return_to_source": "RETURN TO CHUTE",
    "complete": "COMPLETE",
    "failed": "FAILED",
}


def _camera_cfg(width: int, height: int):
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/RecordingCamera",
        update_period=0.0,
        height=height,
        width=width,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=28.0,
            focus_distance=16.0,
            horizontal_aperture=24.0,
            clipping_range=(0.1, 1000.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(0.0, 0.0, 0.0, 1.0),
            convention="world",
        ),
    )


def _draw_hud(frame, *, cycle: int, total_cycles: int, stage: str, bucket: int, delivered: int, total_particles: int, sim_s: float, speedup: float):
    import cv2

    overlay = frame.copy()
    x0, y0, x1, y1 = 18, 16, 650, 96
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (16, 20, 24), -1)
    cv2.addWeighted(overlay, 0.76, frame, 0.24, 0.0, frame)
    border_color = (70, 210, 120) if stage == "complete" else (235, 185, 45)
    cv2.rectangle(frame, (x0, y0), (x1, y1), border_color, 2)

    stage_text = _STAGE_LABELS.get(stage, stage.upper())
    title_color = (110, 235, 150) if stage == "complete" else (252, 212, 72)
    line1 = f"Cycle {min(cycle, total_cycles)}/{total_cycles}   |   {stage_text}"
    line2 = f"Bucket: {bucket:2d}   |   Delivered: {delivered:3d}/{total_particles}   |   Sim: {sim_s:5.1f}s ({speedup:.0f}x)"
    cv2.putText(frame, line1, (x0 + 16, y0 + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.74, title_color, 2, cv2.LINE_AA)
    cv2.putText(frame, line2, (x0 + 16, y0 + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (238, 240, 242), 1, cv2.LINE_AA)
    return frame


def main() -> None:
    args = parse_args()
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    writer = None
    env = None
    try:
        import imageio_ffmpeg
        import numpy as np
        import torch

        from scripts.build_two_scoop_assets import audit_two_scoop_assets
        import wheel_loader_task.hierarchical_transfer_planner as htp
        from wheel_loader_task.hierarchical_transfer_planner import (
            FixedPlannerConfig,
            FixedTransferPlanner,
        )
        from wheel_loader_task.scoop_skill_interface import ExpertScoopSkillAdapter
        from wheel_loader_task.two_scoop_asset_paths import (
            require_two_scoop_granule_asset,
            require_two_scoop_loader_asset,
        )
        from wheel_loader_task.two_scoop_transfer_contract import TripContract
        from wheel_loader_task.two_scoop_transfer_env_cfg import TwoScoopTransferEnvCfg
        from wheel_loader_task.wheel_loader_granular_multicycle_env import (
            WheelLoaderGranularMultiCycleEnv,
        )

        class _ContinuousRecordEnv(WheelLoaderGranularMultiCycleEnv):
            supported_cycle_slots = tuple(range(1, max(10, args.cycles + 2)))

        # Recording-only multi-cycle trip contract (frozen repo contract untouched).
        def _record_trip_contract(trip_index: int) -> TripContract:
            if trip_index == 1:
                return TripContract(trip=1, min_loaded=6, min_delivered_same_id=5, max_residual=4)
            return TripContract(trip=trip_index, min_loaded=4, min_delivered_same_id=2, max_residual=2)

        htp.trip_contract = _record_trip_contract

        loader_usd = require_two_scoop_loader_asset()
        granule_usd = require_two_scoop_granule_asset()
        asset_audit = audit_two_scoop_assets(loader_usd, granule_usd)
        if not asset_audit["passed"]:
            raise RuntimeError("V6 assets failed composed geometry audit.")

        bucket_collisions = asset_audit["bucket_audit"]["bucket_collisions"]
        bucket_radius_m = max(
            math.sqrt(
                sum(
                    max(abs(lo), abs(hi)) ** 2
                    for lo, hi in zip(row["minimum_xyz_m"], row["maximum_xyz_m"])
                )
            )
            for row in bucket_collisions
        )

        cfg = TwoScoopTransferEnvCfg()
        cfg.seed = args.seed
        cfg.target_cycles = args.cycles
        cfg.episode_length_s = args.episode_length_s
        cfg.scene.num_envs = 1
        cfg.scene.replicate_physics = False
        cfg.scene.clone_in_fabric = False
        cfg.sim.device = args.device
        cfg.sim.render_interval = 100000
        cfg.scene.recording_camera = _camera_cfg(args.width, args.height)

        env = _ContinuousRecordEnv(cfg=cfg)
        task = env
        task.render_enabled = True
        camera = task.scene["recording_camera"]

        bucket_corners = torch.tensor(
            [
                point
                for row in bucket_collisions
                for point in itertools.product(
                    *zip(row["minimum_xyz_m"], row["maximum_xyz_m"])
                )
            ],
            device=task.device,
        )

        skill = ExpertScoopSkillAdapter(task, low_apron_entry=True)
        planner = FixedTransferPlanner(
            task,
            skill,
            config=FixedPlannerConfig(
                target_cycles=args.cycles,
                episode_budget_s=args.episode_length_s,
                max_scoop_attempts_per_trip=3,
            ),
            bucket_collisions=bucket_collisions,
            bucket_radius_m=bucket_radius_m,
            bucket_corners=bucket_corners,
        )

        args.output.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio_ffmpeg.write_frames(
            str(args.output),
            (args.width, args.height),
            fps=args.fps,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            quality=8,
            macro_block_size=1,
            output_params=["-movflags", "+faststart", "-preset", "veryfast", "-threads", "2"],
            ffmpeg_log_level="warning",
        )
        writer.send(None)

        eye = (18.0, -16.4, 12.6)
        target = (3.7, -2.6, 0.70)

        def _total_unique_delivered() -> int:
            return len(
                {
                    int(pid)
                    for rec in planner.trip_records
                    for pid in rec.get("new_delivered_ids", ())
                }
            )

        t0 = time.perf_counter()
        frames_written = 0
        last_logged = 0
        last_raw_frame = None
        last_delivered = 0

        def render_raw_frame():
            task.sim.render()
            task.scene.update(0.0)
            out = camera.data.output["rgb"]
            tensor = out.torch if hasattr(out, "torch") else out
            rgb = tensor[0, ..., :3].detach().cpu().numpy()
            if rgb.dtype != np.uint8:
                if float(np.nanmax(rgb)) <= 1.0:
                    rgb = rgb * 255.0
                rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
            return np.ascontiguousarray(rgb)

        def write_frame(raw_rgb, stage: str, cycle: int, bucket: int, delivered: int, sim_s: float) -> None:
            frame = raw_rgb.copy()
            if not args.no_hud:
                speedup = args.capture_every * (args.fps * float(task.step_dt))
                frame = _draw_hud(
                    frame,
                    cycle=cycle,
                    total_cycles=args.cycles,
                    stage=stage,
                    bucket=bucket,
                    delivered=delivered,
                    total_particles=int(cfg.particle_count),
                    sim_s=sim_s,
                    speedup=speedup,
                )
            writer.send(frame)

        with torch.inference_mode():
            env.reset(seed=args.seed)
            camera.set_world_poses_from_view(
                eyes=torch.tensor([eye], device=task.device),
                targets=torch.tensor([target], device=task.device),
            )
            # Warm up renderer pipeline so the very first frame is crisp.
            for _ in range(6):
                task.sim.render()
                task.scene.update(0.0)

            while not planner.is_done:
                action = planner.step()
                while last_logged < len(planner.stage_history):
                    entry = planner.stage_history[last_logged]
                    snap = planner.accessor.read_snapshot()
                    print(
                        f"[t={entry['elapsed_s']:6.1f}s trip={entry['trip']}] "
                        f"{entry['from']} -> {entry['to']} ({entry['note']}) "
                        f"bucket={len(snap.contained_ids)} deliv={len(snap.stable_delivered_ids)}",
                        flush=True,
                    )
                    last_logged += 1

                if planner.total_steps % args.capture_every == 0:
                    snap = planner.accessor.read_snapshot()
                    last_delivered = max(last_delivered, len(snap.stable_delivered_ids), _total_unique_delivered())
                    last_raw_frame = render_raw_frame()
                    write_frame(
                        last_raw_frame,
                        stage=planner.stage.value,
                        cycle=planner.trip_index,
                        bucket=len(snap.contained_ids),
                        delivered=last_delivered,
                        sim_s=planner.elapsed_s,
                    )
                    frames_written += 1

                if action is None:
                    final_delivered = max(last_delivered, _total_unique_delivered())
                    if last_raw_frame is not None:
                        for _ in range(int(args.fps * 1.5)):
                            write_frame(
                                last_raw_frame,
                                stage=planner.stage.value,
                                cycle=max(1, len(planner.trip_records)),
                                bucket=0,
                                delivered=final_delivered,
                                sim_s=planner.elapsed_s,
                            )
                            frames_written += 1
                    break

                _, _, terminated, truncated, _ = env.step(action)
                if bool(terminated[0]) or bool(truncated[0]):
                    planner.step()
                    final_delivered = max(last_delivered, _total_unique_delivered())
                    if last_raw_frame is not None:
                        # Hold the pre-reset final visual frame briefly with completed telemetry.
                        for _ in range(int(args.fps * 1.5)):
                            write_frame(
                                last_raw_frame,
                                stage=planner.stage.value,
                                cycle=max(1, len(planner.trip_records)),
                                bucket=0,
                                delivered=final_delivered,
                                sim_s=planner.elapsed_s,
                            )
                            frames_written += 1
                    break

        summary = planner.summary()
        wall_s = time.perf_counter() - t0
        result = {
            "output_mp4": str(args.output),
            "seed": args.seed,
            "target_cycles": args.cycles,
            "completed_cycles": len(summary["trip_records"]),
            "total_unique_delivered": max(last_delivered, _total_unique_delivered()),
            "sim_elapsed_s": round(summary["elapsed_s"], 2),
            "frames_written": frames_written,
            "video_duration_s": round(frames_written / max(1, args.fps), 2),
            "wall_s": round(wall_s, 1),
            "safety_flags": summary["safety_flags"],
            "stage": summary["stage"],
        }
        print("\n=== VIDEO RECORDING SUMMARY ===", flush=True)
        print(json.dumps(result, indent=2), flush=True)
    finally:
        if writer is not None:
            writer.close()
        if env is not None:
            env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
