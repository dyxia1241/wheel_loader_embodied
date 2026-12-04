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
        "--act-socket",
        type=Path,
        default=None,
        help="Optional Unix socket of serve_two_scoop_act.py to record the pure onboard-vision ACT student with PiP camera.",
    )
    parser.add_argument("--lift-boom-threshold-rad", type=float, default=0.28)
    parser.add_argument("--stable-hold-s", type=float, default=0.50)
    parser.add_argument(
        "--max-scoop-attempts",
        type=int,
        default=2,
        help="Maximum local scoop attempts per cycle (default 2, matching frozen contract).",
    )
    parser.add_argument("--no-pip", action="store_true", help="Disable top-right onboard camera PiP overlay.")
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to save the recording summary JSON.",
    )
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


def _draw_hud(
    frame,
    *,
    cycle: int,
    total_cycles: int,
    stage: str,
    bucket: int,
    delivered: int,
    total_particles: int,
    sim_s: float,
    speedup: float,
    vision_policy: bool = False,
    pip_rgb=None,
):
    import cv2

    overlay = frame.copy()
    x0, y0, x1, y1 = 18, 16, 700, 102
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (16, 20, 24), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0.0, frame)
    is_scoop = stage == "execute_scoop_skill"
    if stage == "complete":
        border_color = (70, 210, 120)
        title_color = (110, 235, 150)
    elif vision_policy and is_scoop:
        border_color = (45, 220, 235)
        title_color = (90, 240, 255)
    else:
        border_color = (235, 185, 45)
        title_color = (252, 212, 72)
    cv2.rectangle(frame, (x0, y0), (x1, y1), border_color, 2)

    stage_text = _STAGE_LABELS.get(stage, stage.upper())
    if vision_policy:
        stage_text = (
            "LOCAL SCOOP (ONBOARD VISION ACT)"
            if is_scoop
            else f"{stage_text} (FIXED PLANNER)"
        )
    line1 = f"Cycle {min(cycle, total_cycles)}/{total_cycles}  |  {stage_text}"
    line2 = f"Bucket: {bucket:2d}  |  Delivered: {delivered:3d}/{total_particles}  |  Sim: {sim_s:5.1f}s ({speedup:.0f}x)"
    cv2.putText(frame, line1, (x0 + 16, y0 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.68, title_color, 2, cv2.LINE_AA)
    cv2.putText(frame, line2, (x0 + 16, y0 + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (238, 240, 242), 1, cv2.LINE_AA)

    if pip_rgb is not None:
        ph, pw = 216, 288
        pip = cv2.resize(pip_rgb, (pw, ph), interpolation=cv2.INTER_AREA)
        h_f, w_f = frame.shape[:2]
        px1 = w_f - 18
        px0 = px1 - pw
        py0 = 16
        py1 = py0 + ph
        # Header bar above PiP
        bar_h = 26
        cv2.rectangle(frame, (px0, py0), (px1, py0 + bar_h), (16, 20, 24), -1)
        frame[py0 + bar_h : py1 + bar_h, px0:px1] = pip
        pip_border = (45, 220, 235) if (vision_policy and is_scoop) else (130, 140, 150)
        cv2.rectangle(frame, (px0, py0), (px1, py1 + bar_h), pip_border, 2)
        pip_label = (
            "ONBOARD CAM  [VISION ACT ACTIVE]"
            if (vision_policy and is_scoop)
            else "ONBOARD CAM  [STANDBY]"
        )
        lbl_color = (90, 240, 255) if (vision_policy and is_scoop) else (200, 206, 212)
        cv2.putText(
            frame,
            pip_label,
            (px0 + 8, py0 + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            lbl_color,
            1,
            cv2.LINE_AA,
        )
    return frame


def main() -> None:
    args = parse_args()
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    writer = None
    env = None
    conn = None
    try:
        import imageio_ffmpeg
        import numpy as np
        import socket
        import torch

        from lerobot_bridge.act_ipc import request as ipc_request
        from scripts.build_two_scoop_assets import audit_two_scoop_assets
        from two_scoop_act import EntryLocalOdometryTracker, STATE_LAYOUT_V1, STATE_LAYOUT_V2
        import wheel_loader_task.hierarchical_transfer_planner as htp
        from wheel_loader_task.hierarchical_transfer_planner import (
            FixedPlannerConfig,
            FixedTransferPlanner,
        )
        from wheel_loader_task.scoop_skill_interface import (
            ExpertScoopSkillAdapter,
            LearnedScoopSkillAdapter,
            ScoopSkillContext,
        )
        from wheel_loader_task.two_scoop_asset_paths import (
            require_two_scoop_granule_asset,
            require_two_scoop_loader_asset,
        )
        from wheel_loader_task.two_scoop_transfer_contract import TripContract
        from wheel_loader_task.two_scoop_transfer_env_cfg import TwoScoopTransferEnvCfg
        from wheel_loader_task.two_scoop_vision_env import TwoScoopVisionEnv, TwoScoopVisionEnvCfg
        from wheel_loader_task.wheel_loader_granular_multicycle_env import (
            WheelLoaderGranularMultiCycleEnv,
        )

        class _ContinuousRecordEnv(WheelLoaderGranularMultiCycleEnv):
            supported_cycle_slots = tuple(range(1, max(10, args.cycles + 2)))

        class _ContinuousVisionRecordEnv(TwoScoopVisionEnv):
            supported_cycle_slots = tuple(range(1, max(12, args.cycles + 2)))

            def __init__(self, cfg: TwoScoopVisionEnvCfg, **kwargs) -> None:
                WheelLoaderGranularMultiCycleEnv.__init__(self, cfg, **kwargs)
                self._stable_delivery_steps = torch.zeros_like(self._delivered, dtype=torch.long)
                self.policy_camera = self.scene["policy_camera"]
                self._last_camera_frame = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
                self._camera_timestamp_s = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        # Recording-only multi-cycle trip contract (frozen repo contract untouched).
        def _record_trip_contract(trip_index: int) -> TripContract:
            if trip_index == 1:
                return TripContract(trip=1, min_loaded=6, min_delivered_same_id=5, max_residual=4)
            return TripContract(trip=trip_index, min_loaded=4, min_delivered_same_id=2, max_residual=2)

        htp.trip_contract = _record_trip_contract

        use_vision_act = args.act_socket is not None
        policy_mode = "rule_expert"
        state_layout = STATE_LAYOUT_V1
        if use_vision_act:
            conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            conn.settimeout(120.0)
            conn.connect(str(args.act_socket.resolve()))
            hello = ipc_request(conn, {"command": "hello"})
            policy_mode = str(hello["mode"])
            state_layout = str(hello.get("state_layout", STATE_LAYOUT_V1))
            print(
                f"[record] connected to ACT server mode={policy_mode} layout={state_layout} "
                f"ckpt={hello['checkpoint_sha256'][:12]}",
                flush=True,
            )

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

        if use_vision_act:
            cfg = TwoScoopVisionEnvCfg()
            cfg.seed = args.seed
            cfg.target_cycles = args.cycles
            cfg.episode_length_s = args.episode_length_s
            cfg.scene.num_envs = 1
            cfg.sim.device = args.device
            cfg.scene.recording_camera = _camera_cfg(args.width, args.height)
            env = _ContinuousVisionRecordEnv(cfg=cfg)
        else:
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

        latest_obs: dict[str, object] = {"policy": None}
        scoop_attempts_log: list[dict[str, object]] = []
        if use_vision_act:
            act_low = torch.full((4,), -1.0, dtype=torch.float32, device=task.device)
            act_high = torch.full((4,), 1.0, dtype=torch.float32, device=task.device)
            odom_tracker = EntryLocalOdometryTracker()
            current_ctx: dict[str, int] = {}

            def _root_xy() -> tuple[float, float]:
                pos = task.loader.data.root_pos_w.torch[0] - task.scene.env_origins[0]
                return (float(pos[0]), float(pos[1]))

            def _policy_reset(ctx: ScoopSkillContext) -> None:
                fresh = task.sync_policy_camera()
                latest_obs["policy"] = fresh["policy"]
                if state_layout == STATE_LAYOUT_V2:
                    raw0 = latest_obs["policy"]["state"][0].detach().cpu().numpy().astype(np.float32, copy=True)
                    odom_tracker.reset(_root_xy(), (float(raw0[6]), float(raw0[7])))
                current_ctx["trip"] = int(ctx.trip_index)
                current_ctx["attempt"] = int(ctx.attempt_index)
                ipc_request(conn, {"command": "reset"})

            def _obs_fn(_task, _ctx: ScoopSkillContext, _step: int):
                pol = latest_obs["policy"]
                if pol is None:
                    pol = task._get_observations()["policy"]
                return pol

            def _policy_fn(obs) -> torch.Tensor:
                raw_state = obs["state"][0].detach().cpu().numpy().astype(np.float32, copy=True)
                if state_layout == STATE_LAYOUT_V2:
                    state_np = odom_tracker.build_v2_state(raw_state, _root_xy())
                else:
                    state_np = raw_state
                rgb_np = obs["rgb"][0].detach().cpu().numpy().astype(np.uint8, copy=True)
                resp = ipc_request(conn, {"command": "act", "state": state_np, "rgb": rgb_np})
                raw = torch.as_tensor(resp["action"], dtype=torch.float32, device=task.device)
                return torch.clamp(raw, min=act_low, max=act_high).unsqueeze(0)

            skill = LearnedScoopSkillAdapter(
                task,
                _policy_fn,
                skill_name=f"act_{policy_mode}",
                observation_fn=_obs_fn,
                policy_reset_fn=_policy_reset,
                lift_boom_threshold_rad=float(args.lift_boom_threshold_rad),
                stable_hold_s=float(args.stable_hold_s),
            )
            orig_step = skill.step

            def _wrapped_step(step_index: int):
                action, result = orig_step(step_index)
                if result is not None:
                    task.render_enabled = False
                    scoop_attempts_log.append(
                        {
                            "trip": int(current_ctx.get("trip", 0)),
                            "attempt": int(current_ctx.get("attempt", 0)),
                            "accepted": bool(result.accepted),
                            "reason": str(result.reason),
                            "loaded_count": int(len(result.loaded_particle_ids)),
                            "duration_s": round(float(result.duration_s), 2),
                        }
                    )
                return action, result

            skill.step = _wrapped_step  # type: ignore[method-assign]
        else:
            skill = ExpertScoopSkillAdapter(task, low_apron_entry=True)

        planner = FixedTransferPlanner(
            task,
            skill,
            config=FixedPlannerConfig(
                target_cycles=args.cycles,
                episode_budget_s=args.episode_length_s,
                max_scoop_attempts_per_trip=int(args.max_scoop_attempts),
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

        def _read_camera_rgb(cam):
            out = cam.data.output["rgb"]
            tensor = out.torch if hasattr(out, "torch") else out
            rgb = tensor[0, ..., :3].detach().cpu().numpy()
            if rgb.dtype != np.uint8:
                if float(np.nanmax(rgb)) <= 1.0:
                    rgb = rgb * 255.0
                rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
            return np.ascontiguousarray(rgb)

        def render_raw_frames():
            if not task.render_enabled:
                task.sim.render()
            task.scene.update(0.0)
            main_rgb = _read_camera_rgb(camera)
            pip_rgb = None
            if use_vision_act and not args.no_pip:
                pip_rgb = _read_camera_rgb(task.policy_camera)
            return main_rgb, pip_rgb

        def write_frame(raw_rgb, pip_rgb, stage: str, cycle: int, bucket: int, delivered: int, sim_s: float) -> None:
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
                    vision_policy=use_vision_act,
                    pip_rgb=pip_rgb,
                )
            writer.send(frame)

        # Read-only spy around task._get_dones to capture pre-auto-reset safety flags.
        orig_get_dones = task._get_dones
        pre_reset_done: dict[str, object] = {}

        def _spy_get_dones():
            term, trunc = orig_get_dones()
            if (bool(term[0]) or bool(trunc[0])) and not pre_reset_done:
                pre_reset_done.update(
                    {
                        "terminated": bool(term[0]),
                        "truncated": bool(trunc[0]),
                        "stage": str(planner.stage.value),
                        "wheel_material_contact_violation": bool(
                            task._wheel_material_contact_violation[0]
                        ),
                        "hopper_safety_violation": bool(
                            task._hopper_safety_violation[0]
                        ),
                        "out_of_bounds": bool(task._out_of_bounds[0]),
                    }
                )
            return term, trunc

        task._get_dones = _spy_get_dones  # type: ignore[method-assign]
        last_pip_frame = None
        try:
            with torch.inference_mode():
                obs, _ = env.reset(seed=args.seed)
                if use_vision_act:
                    latest_obs["policy"] = obs["policy"]
                camera.set_world_poses_from_view(
                    eyes=torch.tensor([eye], device=task.device),
                    targets=torch.tensor([target], device=task.device),
                )
                # Warm up renderer pipeline so the very first frame is crisp.
                for _ in range(6):
                    task.sim.render()
                    task.scene.update(0.0)
                if use_vision_act:
                    task.render_enabled = False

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
                        last_raw_frame, last_pip_frame = render_raw_frames()
                        write_frame(
                            last_raw_frame,
                            last_pip_frame,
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
                                    last_pip_frame,
                                    stage=planner.stage.value,
                                    cycle=max(1, len(planner.trip_records)),
                                    bucket=0,
                                    delivered=final_delivered,
                                    sim_s=planner.elapsed_s,
                                )
                                frames_written += 1
                        break

                    obs, _, terminated, truncated, _ = env.step(action)
                    if use_vision_act:
                        latest_obs["policy"] = obs["policy"]
                    if bool(terminated[0]) or bool(truncated[0]):
                        planner.step()
                        final_delivered = max(last_delivered, _total_unique_delivered())
                        if last_raw_frame is not None:
                            for _ in range(int(args.fps * 1.5)):
                                write_frame(
                                    last_raw_frame,
                                    last_pip_frame,
                                    stage=planner.stage.value,
                                    cycle=max(1, len(planner.trip_records)),
                                    bucket=0,
                                    delivered=final_delivered,
                                    sim_s=planner.elapsed_s,
                                )
                                frames_written += 1
                        break
        finally:
            task._get_dones = orig_get_dones  # type: ignore[method-assign]

        summary = planner.summary()
        safety_flags = dict(summary["safety_flags"])
        for k in ("wheel_material_contact_violation", "hopper_safety_violation", "out_of_bounds"):
            if pre_reset_done.get(k):
                safety_flags[k] = True
        wall_s = time.perf_counter() - t0
        result = {
            "output_mp4": str(args.output),
            "policy_mode": policy_mode,
            "seed": args.seed,
            "target_cycles": args.cycles,
            "completed_cycles": len(summary["trip_records"]),
            "total_unique_delivered": max(last_delivered, _total_unique_delivered()),
            "sim_elapsed_s": round(summary["elapsed_s"], 2),
            "frames_written": frames_written,
            "video_duration_s": round(frames_written / max(1, args.fps), 2),
            "wall_s": round(wall_s, 1),
            "safety_flags": safety_flags,
            "stage": summary["stage"],
            "failure_reason": summary.get("failure_reason") or (
                f"safety@{pre_reset_done.get('stage')}" if any(safety_flags.values()) else None
            ),
            "scoop_attempts": scoop_attempts_log,
            "trip_records": [
                {
                    "trip": int(r["trip"]),
                    "loaded_count": int(len(r["loaded_particle_ids"])),
                    "new_delivered_count": int(len(r["new_delivered_ids"])),
                    "residual_count": int(r["residual_count"]),
                    "scoop_attempts": int(r["scoop_attempts"]),
                    "redump_attempts": int(r["redump_attempts"]),
                    "trip_seconds": round(float(r["trip_seconds"]), 2),
                }
                for r in summary.get("trip_records", [])
            ],
        }
        if args.report_json is not None:
            args.report_json.parent.mkdir(parents=True, exist_ok=True)
            args.report_json.write_text(json.dumps(result, indent=2) + "\n")
        print("\n=== VIDEO RECORDING SUMMARY ===", flush=True)
        print(json.dumps(result, indent=2), flush=True)
        if conn is not None:
            ipc_request(conn, {"command": "shutdown"})
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        if writer is not None:
            writer.close()
        if env is not None:
            env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
