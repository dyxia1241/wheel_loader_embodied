#!/usr/bin/env python3
"""Evaluate a served V7 Wide-Yard Vision ACT / Blind ACT / Single-Step BC policy on the EXACT pre-locked W2 held-out benchmark.

Protocol 1:1 identical to `eval_wide_yard_v7_rl.py`:
- Settled multi-mode pile bank built with `seed=10000` (strictly forbidden during training!)
- Identical pre-locked held-out apron spawns across all policies:
    (-3.10, 0.00, 0.00), (-3.30, +0.35, -0.05), (-2.90, -0.35, +0.05), (-3.20, +0.20, +0.04)
- Strictly deployable zero-privileged observations sent over IPC:
    ONLY 18-D onboard proprioception/entry-local odom + 240x320x3 uint8 cab-roof RGB.
- Supports optional 720p overview + live cab-roof RGB Picture-in-Picture (PiP) video rendering
  AND zero-shot 2,000-rock stress testing (`--particles 2000`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import socket
import sys
import time

from isaaclab.app import AppLauncher


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True, help="/tmp/wheel_loader_v7_act_*.sock")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--particles", type=int, default=1600)
    parser.add_argument("--episodes-per-mode", type=int, default=4)
    parser.add_argument("--modes", nargs="*", default=None)
    parser.add_argument("--render-dir", type=Path, default=None, help="Optional dir for 720p + cab-roof PiP MP4s/PNGs.")
    parser.add_argument("--reset-flush-frames", type=int, default=12)
    parser.add_argument("--shutdown-server", action="store_true", default=True)
    parser.add_argument("--keep-server", dest="shutdown_server", action="store_false")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    args.enable_cameras = True
    return args


def _make_eval_camera():
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/EvalCamera",
        update_period=0.0,
        height=720,
        width=1280,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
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


def _capture_overview_rgb(camera, eye, target, sim):
    import numpy as np
    import torch

    eye_t = torch.tensor([eye], device=sim.device, dtype=torch.float32)
    target_t = torch.tensor([target], device=sim.device, dtype=torch.float32)
    camera.set_world_poses_from_view(eye_t, target_t)
    sim.render()
    camera.update(dt=0.0, force_recompute=True)
    out = camera.data.output["rgb"]
    tensor = out.torch if hasattr(out, "torch") else out
    rgb = tensor[0, ..., :3].detach().cpu().numpy()
    if rgb.dtype != np.uint8:
        if float(np.nanmax(rgb)) <= 1.5:
            rgb = rgb * 255.0
        rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(rgb)


def _compose_pip_frame(overview_rgb, cab_rgb, *, mode_name: str, arm_label: str, step_i: int, mass_kg: float, steer_deg: float):
    import numpy as np
    from PIL import Image, ImageDraw

    canvas = Image.fromarray(overview_rgb).copy()
    pip = Image.fromarray(cab_rgb).resize((336, 252), Image.Resampling.BILINEAR)

    draw = ImageDraw.Draw(canvas)
    # Place PiP cleanly in top-right corner with subtle white frame + label strip.
    px0, py0 = 1280 - 336 - 18, 18
    draw.rectangle([px0 - 4, py0 - 4, px0 + 336 + 4, py0 + 252 + 28], fill=(15, 23, 42))
    canvas.paste(pip, (px0, py0))
    draw.text((px0 + 8, py0 + 256), "Onboard Cab-Roof RGB (240x320 Input)", fill=(226, 232, 240))

    # Non-overlapping bottom telemetry caption bar.
    draw.rectangle([0, 682, 1280, 720], fill=(15, 23, 42))
    policy_title = "V7 Blind ACT (RGB Masked)" if "blind" in arm_label else f"V7 Pure-Vision ACT ({arm_label})"
    draw.text(
        (16, 694),
        f"{policy_title} | Mode: {mode_name} | t={step_i * 0.1:4.1f}s | "
        f"Steer: {steer_deg:+5.1f} deg | Bucket Load: {mass_kg:5.0f} kg | ZERO Privileged Inputs",
        fill=(248, 250, 252),
    )
    return np.asarray(canvas, dtype=np.uint8)


def main() -> None:
    args = _parse_args()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    if args.render_dir is not None:
        args.render_dir.mkdir(parents=True, exist_ok=True)

    isaaclab_dir = Path(__file__).resolve().parents[1]
    if str(isaaclab_dir) not in sys.path:
        sys.path.insert(0, str(isaaclab_dir))

    from lerobot_bridge.act_ipc import request as ipc_request
    from wide_yard_v7_act import build_v7_vision_contract

    # Connect to the CPU V7 ACT server before spinning up Isaac Sim so errors fail fast!
    sock_addr = str(args.socket.resolve())
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    deadline = time.perf_counter() + 60.0
    while True:
        try:
            conn.connect(sock_addr)
            break
        except (FileNotFoundError, ConnectionRefusedError):
            if time.perf_counter() > deadline:
                raise RuntimeError(f"Timed out waiting for V7 ACT server socket {sock_addr}")
            time.sleep(0.25)
    conn.settimeout(300.0)

    hello = ipc_request(conn, {"command": "hello"})
    expected_contract = build_v7_vision_contract()
    if hello.get("vision_contract_sha256") != expected_contract["sha256"]:
        raise ValueError(
            f"Vision contract SHA256 mismatch: server={hello.get('vision_contract_sha256')} "
            f"local={expected_contract['sha256']}"
        )
    arm_label = str(hello.get("arm_label", "unknown"))
    print(
        f"[v7_eval] connected to server arm={arm_label} mode={hello['mode']} "
        f"chunk={hello['chunk_size']} n_act={hello['n_action_steps']} vae={hello['use_vae']} "
        f"ckpt={hello['checkpoint_sha256'][:12]}",
        flush=True,
    )

    launcher = AppLauncher(args)
    simulation_app = launcher.app

    import gymnasium as gym
    import numpy as np
    from PIL import Image
    import torch

    from wheel_loader_task.wide_yard_v7_layout import ALL_PILE_MODES
    from wheel_loader_task.wide_yard_v7_rl_env import register_wide_yard_v7_rl_task
    from wheel_loader_task.wide_yard_v7_rl_env_cfg import make_wide_yard_v7_rl_env_cfg
    from wheel_loader_task.wide_yard_v7_vision_contract import V7EntryLocalOdomTracker
    from wheel_loader_task.wide_yard_v7_vision_scene_cfg import (
        capture_v7_camera_rgb,
        extract_v7_onboard_state,
        make_v7_policy_camera_cfg,
    )

    eval_modes = tuple(args.modes) if args.modes else ALL_PILE_MODES
    task_id = register_wide_yard_v7_rl_task()

    # EXACT pre-locked W2 held-out settled pile bank (`seed=10000`, strictly forbidden in training!).
    env_cfg = make_wide_yard_v7_rl_env_cfg(
        num_envs=1,
        particle_count=int(args.particles),
        seed=10000,
        device="cuda:0",
        fixed_pile_mode=None,
        eval_deterministic_reset=True,
        enable_y_flip_augmentation=False,
    )
    env_cfg.scene.policy_camera = make_v7_policy_camera_cfg()
    if args.render_dir is not None:
        env_cfg.scene.eval_camera = _make_eval_camera()

    raw_env = gym.make(task_id, cfg=env_cfg)
    env = raw_env.unwrapped
    eval_cam = env.scene["eval_camera"] if args.render_dir is not None else None
    odom = V7EntryLocalOdomTracker()

    # Pre-locked held-out initial apron offsets (1:1 identical to eval_wide_yard_v7_rl.py!).
    heldout_spawns = [
        (-3.10, 0.00, 0.00),
        (-3.30, 0.35, -0.05),
        (-2.90, -0.35, 0.05),
        (-3.20, 0.20, 0.04),
        (-3.00, -0.20, -0.04),
    ]

    all_episodes: list[dict] = []
    per_mode_summary: dict[str, dict] = {}
    t_start = time.perf_counter()

    try:
        with torch.inference_mode():
            for mode_name in eval_modes:
                mode_idx = ALL_PILE_MODES.index(mode_name)
                matching_slots = (env._pile_bank_mode_ids == mode_idx).nonzero(as_tuple=False).flatten()
                if matching_slots.numel() == 0:
                    raise RuntimeError(f"Mode {mode_name} missing from settled pile bank.")
                bank_slot = int(matching_slots[0].item())

                mode_records: list[dict] = []
                for ep_i in range(int(args.episodes_per_mode)):
                    raw_env.reset()
                    ipc_request(conn, {"command": "reset"})

                    sx, sy, syaw = heldout_spawns[ep_i % len(heldout_spawns)]
                    env_ids = torch.tensor([0], dtype=torch.long, device=env.device)
                    rock_poses = env._pile_bank_poses[bank_slot : bank_slot + 1].clone()
                    rock_poses[..., :3] += env.scene.env_origins[env_ids].unsqueeze(1)
                    env.gravel.write_body_pose_to_sim_index(body_poses=rock_poses, env_ids=env_ids)
                    env.gravel.write_body_com_velocity_to_sim_index(
                        body_velocities=torch.zeros((1, env.num_rocks, 6), dtype=torch.float32, device=env.device),
                        env_ids=env_ids,
                    )
                    root_pose = env.loader.data.default_root_pose.torch[env_ids].clone()
                    root_pose[0, 0] = sx + env.scene.env_origins[0, 0]
                    root_pose[0, 1] = sy + env.scene.env_origins[0, 1]
                    root_pose[0, 2] = env.cfg.loader_spawn_z + env.scene.env_origins[0, 2]
                    root_pose[0, 3] = 0.0
                    root_pose[0, 4] = 0.0
                    root_pose[0, 5] = math.sin(0.5 * syaw)
                    root_pose[0, 6] = math.cos(0.5 * syaw)
                    env.loader.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
                    env.loader.write_root_velocity_to_sim_index(
                        root_velocity=torch.zeros((1, 6), device=env.device), env_ids=env_ids
                    )
                    env._env_mode_id[0] = mode_idx
                    env.scene.write_data_to_sim()
                    env.scene.update(dt=0.0)
                    env._compute_task_state()
                    env._min_dist_to_dense_m[0] = env._dist_to_dense_m[0]
                    env._prev_contained_mass_kg[0] = env._contained_mass_kg[0]

                    capture_this = (eval_cam is not None) and (ep_i == 0)
                    frames: list[np.ndarray] = []
                    peak_frame: np.ndarray | None = None
                    best_frame_mass = -1.0

                    ep_steps = 0
                    succeeded = False
                    unsafe = False
                    final_mass_kg = 0.0
                    max_mass_kg = 0.0
                    peak_abs_steer_rad = 0.0
                    cut_lip_y_m = 0.0
                    min_wall_clr_m = 5.0

                    for step_i in range(int(env.max_episode_length)):
                        state_18 = extract_v7_onboard_state(
                            env, odom, env_index=0, reset_odom=(step_i == 0)
                        )
                        cab_rgb = capture_v7_camera_rgb(
                            env,
                            camera_name="policy_camera",
                            env_index=0,
                            flush_frames=int(args.reset_flush_frames) if step_i == 0 else 0,
                        )

                        # Capture 720p overview + PiP BEFORE stepping so final frame never shows post-reset pose!
                        if capture_this:
                            cur_mass_pre = float(env._contained_mass_kg[0].item())
                            cur_steer_deg = math.degrees(
                                float(env.loader.data.joint_pos.torch[0, env.steering_joint_ids[0]].item())
                            )
                            ov = _capture_overview_rgb(
                                eval_cam, (-6.2, -9.8, 7.8), (6.5, 0.0, 0.9), env.sim
                            )
                            pip_frame = _compose_pip_frame(
                                ov,
                                cab_rgb,
                                mode_name=mode_name,
                                arm_label=arm_label,
                                step_i=step_i,
                                mass_kg=cur_mass_pre,
                                steer_deg=cur_steer_deg,
                            )
                            frames.append(pip_frame)
                            if cur_mass_pre > best_frame_mass:
                                best_frame_mass = cur_mass_pre
                                peak_frame = pip_frame

                        reply = ipc_request(
                            conn,
                            {"command": "act", "state": state_18, "rgb": cab_rgb},
                        )
                        act_np = np.asarray(reply["action"], dtype=np.float32)
                        act_t = torch.tensor([act_np], dtype=torch.float32, device=env.device).clamp(-1.0, 1.0)

                        _, _, term, trunc, _ = raw_env.step(act_t)
                        ep_steps = step_i + 1

                        m = env.extras.get("v7_metrics", {})
                        if m:
                            final_mass_kg = float(m["contained_mass_kg"][0].item())
                            max_mass_kg = max(max_mass_kg, float(m["max_contained_mass_kg"][0].item()))
                            peak_abs_steer_rad = max(
                                peak_abs_steer_rad, float(m["peak_abs_steer_ep"][0].item())
                            )
                            cut_lip_y_m = float(m["cut_lip_y_at_fill"][0].item())
                            min_wall_clr_m = min(
                                min_wall_clr_m, float(m["min_wall_clearance_ep"][0].item())
                            )
                            succeeded = bool(m["succeeded"][0].item())
                            unsafe = bool(m["unsafe"][0].item())

                        if bool(term[0].item()) or bool(trunc[0].item()):
                            break

                    if capture_this and frames and args.render_dir is not None:
                        if peak_frame is not None:
                            Image.fromarray(peak_frame).save(
                                args.render_dir / f"v7_{arm_label}_{mode_name}_peak.png"
                            )
                        Image.fromarray(frames[-1]).save(
                            args.render_dir / f"v7_{arm_label}_{mode_name}_final.png"
                        )
                        try:
                            import imageio.v2 as imageio

                            mp4_path = args.render_dir / f"v7_{arm_label}_{mode_name}.mp4"
                            with imageio.get_writer(
                                mp4_path, fps=10, codec="libx264", quality=8
                            ) as writer:
                                for fr in frames:
                                    writer.append_data(fr)
                        except Exception as exc:
                            print(f"[warn] MP4 export failed for {mode_name}: {exc}", flush=True)

                    rec = {
                        "mode": mode_name,
                        "episode_idx": ep_i,
                        "spawn": [sx, sy, syaw],
                        "steps": ep_steps,
                        "succeeded": succeeded,
                        "unsafe": unsafe,
                        "final_mass_kg": round(final_mass_kg, 2),
                        "max_mass_kg": round(max_mass_kg, 2),
                        "peak_abs_steer_deg": round(math.degrees(peak_abs_steer_rad), 2),
                        "cut_lip_y_m": round(cut_lip_y_m, 3),
                        "min_wall_clearance_m": round(min_wall_clr_m, 3),
                        "wall_safe": bool(min_wall_clr_m >= 0.0),
                    }
                    mode_records.append(rec)
                    all_episodes.append(rec)
                    print(
                        f"[{arm_label:15s} | {mode_name:18s} ep{ep_i}] "
                        f"succ={int(succeeded)} mass={final_mass_kg:6.1f}kg (max={max_mass_kg:6.1f}) "
                        f"steer={math.degrees(peak_abs_steer_rad):4.1f}deg cut_y={cut_lip_y_m:+.2f}m "
                        f"wall_clr={min_wall_clr_m:+.2f}m steps={ep_steps}",
                        flush=True,
                    )

                per_mode_summary[mode_name] = {
                    "episodes": len(mode_records),
                    "success_rate": round(float(np.mean([r["succeeded"] for r in mode_records])), 4),
                    "mean_final_mass_kg": round(float(np.mean([r["final_mass_kg"] for r in mode_records])), 2),
                    "mean_max_mass_kg": round(float(np.mean([r["max_mass_kg"] for r in mode_records])), 2),
                    "mean_peak_steer_deg": round(float(np.mean([r["peak_abs_steer_deg"] for r in mode_records])), 2),
                    "mean_cut_lip_y_m": round(float(np.mean([r["cut_lip_y_m"] for r in mode_records])), 3),
                    "min_wall_clearance_m": round(float(np.min([r["min_wall_clearance_m"] for r in mode_records])), 3),
                    "wall_safe_rate": round(float(np.mean([r["wall_safe"] for r in mode_records])), 4),
                }
    finally:
        if args.shutdown_server:
            try:
                ipc_request(conn, {"command": "shutdown"})
            except Exception:
                pass
        conn.close()

    overall = {
        "schema": "wheel_loader_wide_yard_v7_vision_eval_v1",
        "arm_label": arm_label,
        "mode": hello["mode"],
        "chunk_size": hello["chunk_size"],
        "n_action_steps": hello["n_action_steps"],
        "use_vae": hello["use_vae"],
        "checkpoint_sha256": hello["checkpoint_sha256"],
        "plan_sha256": hello["plan_sha256"],
        "vision_contract_sha256": hello["vision_contract_sha256"],
        "privileged_features_used": False,
        "held_out_pile_bank_seed": 10000,
        "particles": int(args.particles),
        "episodes_per_mode": int(args.episodes_per_mode),
        "total_episodes": len(all_episodes),
        "overall_success_rate": round(float(np.mean([r["succeeded"] for r in all_episodes])), 4),
        "overall_mean_final_mass_kg": round(float(np.mean([r["final_mass_kg"] for r in all_episodes])), 2),
        "overall_mean_max_mass_kg": round(float(np.mean([r["max_mass_kg"] for r in all_episodes])), 2),
        "overall_mean_peak_steer_deg": round(float(np.mean([r["peak_abs_steer_deg"] for r in all_episodes])), 2),
        "overall_wall_safe_rate": round(float(np.mean([r["wall_safe"] for r in all_episodes])), 4),
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "per_mode": per_mode_summary,
        "episodes": all_episodes,
    }
    args.output_json.write_text(json.dumps(overall, indent=2, allow_nan=False) + "\n")
    print(
        f"[v7_eval DONE] arm={arm_label} succ={overall['overall_success_rate']*100:.1f}% "
        f"mass={overall['overall_mean_final_mass_kg']:.1f}kg "
        f"steer={overall['overall_mean_peak_steer_deg']:.1f}deg "
        f"wall_safe={overall['overall_wall_safe_rate']*100:.1f}% "
        f"wall={overall['wall_seconds']:.1f}s -> {args.output_json}",
        flush=True,
    )

    raw_env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
