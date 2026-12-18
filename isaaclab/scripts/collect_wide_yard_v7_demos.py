#!/usr/bin/env python3
"""Collect strictly onboard (18-D proprio + cab-roof RGB) V7 Wide-Yard demonstrations from W2 RL teacher(s).

Guarantees:
1. Pre-locked held-out seeds (9000..19999, including W2 eval seed=10000) are strictly rejected.
2. Uses multiple independent settled pile banks (`pile_bank_seeds`, e.g., 2001..2008) across
   all 6 pile modes with continuous random spawn poses so train/val/test never share piles
   and never overlap with held-out eval spawns.
3. Saves ONLY verified episodes passing ALL quality gates (`succeeded == True`,
   `wall_safe == True` when required, `not unsafe`, `final_mass_kg >= min_mass_kg`).
4. Flushes RTX/DLSS temporal history on every episode reset (`--reset-flush-frames 12`)
   so step-0 RGB frames never show ghosting from the previous episode's pile.
5. Saves strictly zero privileged observations (`state (T, 18)`, `action (T, 4)`, `rgb_jpeg (T,)`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

from isaaclab.app import AppLauncher


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True, help="Default W2 RL teacher actor .pt")
    parser.add_argument(
        "--twin-peak-teacher",
        type=Path,
        default=None,
        help="Optional mode-specific wall-safe teacher .pt for twin_peak_residual.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--particles", type=int, default=1600)
    parser.add_argument(
        "--pile-bank-seeds",
        type=int,
        nargs="+",
        default=[2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008],
        help="Disjoint settled pile bank seeds (strictly outside 9000..19999).",
    )
    parser.add_argument(
        "--episodes-per-mode-per-seed",
        type=int,
        default=3,
        help="Target verified episodes per (pile_bank_seed, pile_mode).",
    )
    parser.add_argument(
        "--max-attempts-multiplier",
        type=int,
        default=3,
        help="Max attempts per target episode before giving up on a (seed, mode) slot.",
    )
    parser.add_argument("--require-wall-safe", action="store_true", default=True)
    parser.add_argument("--allow-wall-graze", dest="require_wall_safe", action="store_false")
    parser.add_argument("--min-mass-kg", type=float, default=310.0)
    parser.add_argument("--reset-flush-frames", type=int, default=12)
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument("--spawn-rng-seed", type=int, default=20261219)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    args.enable_cameras = True
    return args


def _load_rl_actor(policy_path: Path, device: str):
    import torch
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    ckpt = torch.load(str(policy_path), map_location=device, weights_only=False)
    state_dict = ckpt.get("actor_state_dict") or ckpt.get("model_state_dict")
    if state_dict is None:
        raise KeyError(f"Checkpoint {policy_path} has neither actor_state_dict nor model_state_dict.")
    obs_dim = int(ckpt.get("obs_dim", 275))
    hidden_dims = list(ckpt.get("hidden_dims", [512, 256, 128]))
    activation = str(ckpt.get("activation", "elu"))
    obs_norm = bool(ckpt.get("obs_normalization", True))
    if "hidden_dims" not in ckpt:
        inferred = []
        idx = 0
        while f"mlp.{idx}.weight" in state_dict:
            w = state_dict[f"mlp.{idx}.weight"]
            inferred.append(int(w.shape[0]))
            idx += 2
        if len(inferred) >= 2:
            hidden_dims = inferred[:-1]

    sample_obs = TensorDict({"policy": torch.zeros((1, obs_dim), device=device)}, batch_size=[1])
    actor = MLPModel(
        obs=sample_obs,
        obs_groups={"actor": ["policy"]},
        obs_set="actor",
        output_dim=4,
        hidden_dims=hidden_dims,
        activation=activation,
        obs_normalization=obs_norm,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.1, "std_type": "scalar"},
    ).to(device)
    actor.load_state_dict(state_dict, strict=True)
    actor.eval()
    return actor


def main() -> None:
    args = _parse_args()
    isaaclab_dir = Path(__file__).resolve().parents[1]
    if str(isaaclab_dir) not in sys.path:
        sys.path.insert(0, str(isaaclab_dir))

    from wide_yard_v7_act import (
        ACTION_DIM,
        CONTROL_HZ,
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        STATE_DIM,
        V7_DEMO_SCHEMA,
        assert_not_held_out_seed,
        build_v7_vision_contract,
        encode_rgb_jpeg,
        sha256_file,
    )

    for s in args.pile_bank_seeds:
        assert_not_held_out_seed(int(s))

    out_dir = args.output_dir.resolve()
    ep_dir = out_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "preview_step0"
    preview_dir.mkdir(parents=True, exist_ok=True)

    launcher = AppLauncher(args)
    simulation_app = launcher.app

    import gymnasium as gym
    import numpy as np
    from PIL import Image
    import torch
    from tensordict import TensorDict

    from wheel_loader_task.wide_yard_v7_layout import ALL_PILE_MODES
    from wheel_loader_task.wide_yard_v7_rl_env import register_wide_yard_v7_rl_task
    from wheel_loader_task.wide_yard_v7_rl_env_cfg import make_wide_yard_v7_rl_env_cfg
    from wheel_loader_task.wide_yard_v7_vision_contract import V7EntryLocalOdomTracker
    from wheel_loader_task.wide_yard_v7_vision_scene_cfg import (
        capture_v7_camera_rgb,
        extract_v7_onboard_state,
        make_v7_policy_camera_cfg,
    )

    contract = build_v7_vision_contract()
    task_id = register_wide_yard_v7_rl_task()
    teacher_path = args.teacher.resolve()
    teacher_sha = sha256_file(teacher_path)
    default_actor = _load_rl_actor(teacher_path, device="cuda:0")

    twin_teacher_path = args.twin_peak_teacher.resolve() if args.twin_peak_teacher is not None else None
    twin_teacher_sha = sha256_file(twin_teacher_path) if twin_teacher_path is not None else teacher_sha
    twin_actor = _load_rl_actor(twin_teacher_path, device="cuda:0") if twin_teacher_path is not None else default_actor

    first_seed = int(args.pile_bank_seeds[0])
    env_cfg = make_wide_yard_v7_rl_env_cfg(
        num_envs=1,
        particle_count=int(args.particles),
        seed=first_seed,
        device="cuda:0",
        fixed_pile_mode=None,
        eval_deterministic_reset=True,
        enable_y_flip_augmentation=False,
    )
    env_cfg.scene.policy_camera = make_v7_policy_camera_cfg()

    raw_env = gym.make(task_id, cfg=env_cfg)
    env = raw_env.unwrapped
    rng = np.random.default_rng(int(args.spawn_rng_seed))
    odom = V7EntryLocalOdomTracker()

    episodes_meta: list[dict] = []
    attempts_total = 0
    rejected_total = 0
    t_start = time.perf_counter()
    saved_preview_modes: set[str] = set()

    with torch.inference_mode():
        for bank_idx, bank_seed in enumerate(args.pile_bank_seeds):
            bank_seed = int(bank_seed)
            if bank_idx > 0:
                env.cfg.seed = bank_seed
                env._build_settled_pile_bank()
            print(
                f"[collect] pile_bank_seed={bank_seed} ({bank_idx + 1}/{len(args.pile_bank_seeds)}) ready "
                f"elapsed={time.perf_counter() - t_start:.1f}s",
                flush=True,
            )

            for mode_name in ALL_PILE_MODES:
                mode_idx = ALL_PILE_MODES.index(mode_name)
                matching_slots = (env._pile_bank_mode_ids == mode_idx).nonzero(as_tuple=False).flatten()
                bank_slot = int(matching_slots[0].item())

                actor = twin_actor if mode_name == "twin_peak_residual" else default_actor
                used_teacher_sha = twin_teacher_sha if mode_name == "twin_peak_residual" else teacher_sha
                used_teacher_name = (
                    twin_teacher_path.name if (mode_name == "twin_peak_residual" and twin_teacher_path is not None)
                    else teacher_path.name
                )

                collected_here = 0
                max_attempts = int(args.episodes_per_mode_per_seed) * int(args.max_attempts_multiplier)
                attempt = 0

                while collected_here < int(args.episodes_per_mode_per_seed) and attempt < max_attempts:
                    attempt += 1
                    attempts_total += 1
                    obs_dict, _ = raw_env.reset()

                    # Continuous random apron spawn covering a wider interior than held-out eval.
                    sx = float(rng.uniform(-3.45, -2.75))
                    sy = float(rng.uniform(-0.48, 0.48))
                    syaw = float(rng.uniform(-0.08, 0.08))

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
                    obs_dict = env._get_observations()

                    states_buf: list[np.ndarray] = []
                    actions_buf: list[np.ndarray] = []
                    jpegs_buf: list[bytes] = []

                    ep_succeeded = False
                    ep_unsafe = False
                    final_mass_kg = 0.0
                    max_mass_kg = 0.0
                    peak_abs_steer_rad = 0.0
                    cut_lip_y_m = 0.0
                    min_wall_clr_m = 5.0

                    for step_i in range(int(env.max_episode_length)):
                        state_18 = extract_v7_onboard_state(
                            env, odom, env_index=0, reset_odom=(step_i == 0)
                        )
                        rgb = capture_v7_camera_rgb(
                            env,
                            camera_name="policy_camera",
                            env_index=0,
                            flush_frames=int(args.reset_flush_frames) if step_i == 0 else 0,
                        )
                        if step_i == 0 and mode_name not in saved_preview_modes:
                            Image.fromarray(rgb).save(preview_dir / f"step0_{mode_name}.png")
                            saved_preview_modes.add(mode_name)

                        td = TensorDict({"policy": obs_dict["policy"]}, batch_size=[1])
                        act = torch.clamp(actor(td, stochastic_output=False), -1.0, 1.0)
                        act_np = act[0].detach().cpu().numpy().astype(np.float32)

                        states_buf.append(state_18)
                        actions_buf.append(act_np)
                        jpegs_buf.append(encode_rgb_jpeg(rgb, quality=int(args.jpeg_quality)))

                        obs_dict, _, term, trunc, _ = raw_env.step(act)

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
                            ep_succeeded = bool(m["succeeded"][0].item())
                            ep_unsafe = bool(m["unsafe"][0].item())

                        if bool(term[0].item()) or bool(trunc[0].item()):
                            break

                    wall_safe = min_wall_clr_m >= 0.0
                    keep = (
                        ep_succeeded
                        and (not ep_unsafe)
                        and final_mass_kg >= float(args.min_mass_kg)
                        and ((not args.require_wall_safe) or wall_safe)
                    )
                    if not keep:
                        rejected_total += 1
                        continue

                    ep_idx = len(episodes_meta)
                    rel_file = f"episodes/ep_{ep_idx:04d}_{mode_name}_s{bank_seed}.npz"
                    np.savez_compressed(
                        out_dir / rel_file,
                        state=np.stack(states_buf, axis=0).astype(np.float32),
                        action=np.stack(actions_buf, axis=0).astype(np.float32),
                        rgb_jpeg=np.array(jpegs_buf, dtype=object),
                    )
                    episodes_meta.append(
                        {
                            "episode_index": ep_idx,
                            "file": rel_file,
                            "pile_bank_seed": bank_seed,
                            "pile_mode": mode_name,
                            "spawn_x": round(sx, 4),
                            "spawn_y": round(sy, 4),
                            "spawn_yaw": round(syaw, 4),
                            "frames": len(states_buf),
                            "succeeded": True,
                            "wall_safe": bool(wall_safe),
                            "final_mass_kg": round(final_mass_kg, 2),
                            "max_mass_kg": round(max_mass_kg, 2),
                            "peak_abs_steer_deg": round(math.degrees(peak_abs_steer_rad), 2),
                            "cut_lip_y_m": round(cut_lip_y_m, 3),
                            "min_wall_clearance_m": round(min_wall_clr_m, 3),
                            "teacher_name": used_teacher_name,
                            "teacher_sha256": used_teacher_sha,
                        }
                    )
                    collected_here += 1

                print(
                    f"  [seed={bank_seed} mode={mode_name:18s}] kept={collected_here}/{args.episodes_per_mode_per_seed} "
                    f"(attempts={attempt}, total_kept={len(episodes_meta)})",
                    flush=True,
                )

    total_frames = sum(int(ep["frames"]) for ep in episodes_meta)
    per_mode_summary = {}
    for mode_name in ALL_PILE_MODES:
        sub = [ep for ep in episodes_meta if ep["pile_mode"] == mode_name]
        per_mode_summary[mode_name] = {
            "episodes": len(sub),
            "frames": sum(int(ep["frames"]) for ep in sub),
            "mean_final_mass_kg": round(float(np.mean([ep["final_mass_kg"] for ep in sub])), 2) if sub else 0.0,
            "mean_peak_steer_deg": round(float(np.mean([ep["peak_abs_steer_deg"] for ep in sub])), 2) if sub else 0.0,
            "mean_cut_lip_y_m": round(float(np.mean([ep["cut_lip_y_m"] for ep in sub])), 3) if sub else 0.0,
            "wall_safe_rate": round(float(np.mean([ep["wall_safe"] for ep in sub])), 4) if sub else 0.0,
        }

    manifest = {
        "schema": V7_DEMO_SCHEMA,
        "vision_contract_sha256": contract["sha256"],
        "vision_contract": contract,
        "privileged_features": False,
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "image_height": IMAGE_HEIGHT,
        "image_width": IMAGE_WIDTH,
        "control_hz": CONTROL_HZ,
        "particles": int(args.particles),
        "pile_bank_seeds": [int(s) for s in args.pile_bank_seeds],
        "require_wall_safe": bool(args.require_wall_safe),
        "min_mass_kg": float(args.min_mass_kg),
        "reset_flush_frames": int(args.reset_flush_frames),
        "default_teacher": teacher_path.name,
        "default_teacher_sha256": teacher_sha,
        "twin_peak_teacher": twin_teacher_path.name if twin_teacher_path is not None else teacher_path.name,
        "twin_peak_teacher_sha256": twin_teacher_sha,
        "attempts_total": attempts_total,
        "rejected_total": rejected_total,
        "episodes_total": len(episodes_meta),
        "frames_total": total_frames,
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "per_mode_summary": per_mode_summary,
        "episodes": episodes_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(
        f"[collect DONE] episodes={len(episodes_meta)} frames={total_frames} "
        f"rejected={rejected_total}/{attempts_total} wall={manifest['wall_seconds']:.1f}s",
        flush=True,
    )

    raw_env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
