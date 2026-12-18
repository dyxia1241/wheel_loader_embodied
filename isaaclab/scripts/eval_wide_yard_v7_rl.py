"""Pre-locked 6-mode held-out evaluator for V7 Wide-Yard RL Teacher vs Straight Baseline.

Runs identical held-out seeds across all 6 pile geometries:
  center_mound, left_eccentric, right_eccentric, tall_steep, flat_spread, twin_peak_residual
and compares a fixed straight-line scooping controller against any trained V7 RL checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy",
        type=str,
        required=True,
        help="'straight_baseline' or path to actor_inference.pt / model_*.pt checkpoint.",
    )
    parser.add_argument("--particles", type=int, default=1600)
    parser.add_argument("--episodes-per-mode", type=int, default=2)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=None,
        help="Subset of pile modes to evaluate (defaults to all 6 modes).",
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument(
        "--render-dir",
        type=Path,
        default=None,
        help="Optional directory to save overview/front-bucket keyframes and MP4 clips.",
    )
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    args.enable_cameras = args.render_dir is not None
    return args


def _norm_cmd(val: float, bounds: tuple[float, float]) -> float:
    lo, hi = bounds
    return float(max(-1.0, min(1.0, 2.0 * (val - lo) / (hi - lo) - 1.0)))


class StraightLineScoopBaseline:
    """Non-adaptive straight-line scooping baseline (steer=0) to prove need for pile adaptation."""

    def __init__(self, env_cfg) -> None:
        self.cfg = env_cfg
        self.phase = "approach"
        self.phase_step = 0

    def reset(self) -> None:
        self.phase = "approach"
        self.phase_step = 0

    def act(self, env) -> list[float]:
        self.phase_step += 1
        lip_x = float(env._lip_pos_local[0, 0].item())
        root_x = float((env.loader.data.root_pos_w.torch[0, 0] - env.scene.env_origins[0, 0]).item())
        mass_kg = float(env._contained_mass_kg[0].item())
        bucket_rad = float(env.loader.data.joint_pos.torch[0, env.bucket_joint_ids[0]].item())

        if self.phase == "approach":
            wheel, steer, boom, bucket = 3.0, 0.0, -0.14, 0.50
            if lip_x >= 9.65 or mass_kg >= 680.0 or self.phase_step >= 78:
                self.phase = "curl"
                self.phase_step = 0
        elif self.phase == "curl":
            wheel, steer, boom, bucket = 0.8, 0.0, -0.05, -0.82
            if bucket_rad <= -0.68 or self.phase_step >= 26:
                self.phase = "lift_retract"
                self.phase_step = 0
        elif self.phase == "lift_retract":
            wheel, steer, boom, bucket = -2.4, 0.0, 0.40, -0.82
            if root_x <= 2.35 or self.phase_step >= 55:
                self.phase = "hold"
                self.phase_step = 0
        else:
            wheel, steer, boom, bucket = 0.0, 0.0, 0.40, -0.82

        return [
            _norm_cmd(wheel, self.cfg.wheel_target_range),
            _norm_cmd(steer, self.cfg.steering_target_range),
            _norm_cmd(boom, self.cfg.boom_target_range),
            _norm_cmd(bucket, self.cfg.bucket_target_range),
        ]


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
    # Infer hidden dims directly from state_dict if loading raw model_*.pt without metadata.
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


def _capture_rgb(camera, eye, target, sim):
    import numpy as np
    import torch

    eye_t = torch.tensor([eye], device=sim.device, dtype=torch.float32)
    target_t = torch.tensor([target], device=sim.device, dtype=torch.float32)
    camera.set_world_poses_from_view(eye_t, target_t)
    for _ in range(2):
        sim.render()
    camera.update(dt=0.0, force_recompute=True)
    out = camera.data.output["rgb"]
    tensor = out.torch if hasattr(out, "torch") else out
    rgb = tensor[0, ..., :3].detach().cpu().numpy()
    if rgb.dtype != np.uint8:
        if float(np.nanmax(rgb)) <= 1.0:
            rgb = rgb * 255.0
        rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(rgb)


def main() -> None:
    args = _parse_args()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    if args.render_dir is not None:
        args.render_dir.mkdir(parents=True, exist_ok=True)

    launcher = AppLauncher(args)
    simulation_app = launcher.app

    isaaclab_dir = Path(__file__).resolve().parents[1]
    if str(isaaclab_dir) not in sys.path:
        sys.path.insert(0, str(isaaclab_dir))

    import gymnasium as gym
    import numpy as np
    from PIL import Image
    import torch
    from tensordict import TensorDict

    from wheel_loader_task.wide_yard_v7_layout import ALL_PILE_MODES
    from wheel_loader_task.wide_yard_v7_rl_env import register_wide_yard_v7_rl_task
    from wheel_loader_task.wide_yard_v7_rl_env_cfg import make_wide_yard_v7_rl_env_cfg

    eval_modes = tuple(args.modes) if args.modes else ALL_PILE_MODES
    task_id = register_wide_yard_v7_rl_task()

    is_baseline = args.policy == "straight_baseline"
    rl_actor = None if is_baseline else _load_rl_actor(Path(args.policy), device="cuda:0")

    # Single reusable 1-env instance with all 6 settled pile modes in its GPU bank!
    env_cfg = make_wide_yard_v7_rl_env_cfg(
        num_envs=1,
        particle_count=int(args.particles),
        seed=10000,
        device="cuda:0",
        fixed_pile_mode=None,
        eval_deterministic_reset=True,
        enable_y_flip_augmentation=False,
    )
    if args.render_dir is not None:
        env_cfg.scene.eval_camera = _make_eval_camera()

    raw_env = gym.make(task_id, cfg=env_cfg)
    env = raw_env.unwrapped
    baseline = StraightLineScoopBaseline(env_cfg) if is_baseline else None
    eval_cam = env.scene["eval_camera"] if args.render_dir is not None else None

    # Pre-locked held-out initial apron offsets (identical across baseline and RL!).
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

    with torch.inference_mode():
        for mode_name in eval_modes:
            mode_idx = ALL_PILE_MODES.index(mode_name)
            # Locate bank slot for this mode.
            matching_slots = (env._pile_bank_mode_ids == mode_idx).nonzero(as_tuple=False).flatten()
            if matching_slots.numel() == 0:
                raise RuntimeError(f"Mode {mode_name} missing from settled pile bank.")
            bank_slot = int(matching_slots[0].item())

            mode_records: list[dict] = []
            for ep_i in range(int(args.episodes_per_mode)):
                obs_dict, _ = raw_env.reset()
                # Force exact mode slot & deterministic held-out spawn pose (identical across policies!).
                sx, sy, syaw = heldout_spawns[ep_i % len(heldout_spawns)]
                env_ids = torch.tensor([0], dtype=torch.long, device=env.device)
                rock_poses = env._pile_bank_poses[bank_slot : bank_slot + 1].clone()
                rock_poses[..., :3] += env.scene.env_origins[env_ids].unsqueeze(1)
                zero_rock_vel = torch.zeros(
                    (1, env.num_rocks, 6), dtype=torch.float32, device=env.device
                )
                env.gravel.write_body_pose_to_sim_index(body_poses=rock_poses, env_ids=env_ids)
                env.gravel.write_body_com_velocity_to_sim_index(
                    body_velocities=zero_rock_vel, env_ids=env_ids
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

                if baseline is not None:
                    baseline.reset()

                # Capture optional keyframes / MP4 frames on ep 0 of each mode.
                frames: list[np.ndarray] = []
                capture_this = (eval_cam is not None) and (ep_i == 0)
                best_frame_mass = -1.0
                peak_frame: np.ndarray | None = None

                ep_return = 0.0
                ep_steps = 0
                succeeded = False
                unsafe = False
                final_mass_kg = 0.0
                max_mass_kg = 0.0
                peak_abs_steer_rad = 0.0
                cut_lip_y_m = 0.0
                min_wall_clr_m = 5.0

                for step_i in range(int(env.max_episode_length)):
                    if baseline is not None:
                        act = torch.tensor([baseline.act(env)], dtype=torch.float32, device=env.device)
                    else:
                        td = TensorDict({"policy": obs_dict["policy"]}, batch_size=[1])
                        act = torch.clamp(rl_actor(td, stochastic_output=False), -1.0, 1.0)

                    obs_dict, rew, term, trunc, _ = raw_env.step(act)
                    ep_return += float(rew[0].item())
                    ep_steps = step_i + 1

                    # Snapshot metrics right before auto-reset wipes them on terminal step!
                    m = env.extras.get("v7_metrics", {})
                    if m:
                        cur_mass = float(m["contained_mass_kg"][0].item())
                        max_mass_kg = max(max_mass_kg, float(m["max_contained_mass_kg"][0].item()))
                        peak_abs_steer_rad = max(
                            peak_abs_steer_rad, float(m["peak_abs_steer_ep"][0].item())
                        )
                        cut_lip_y_m = float(m["cut_lip_y_at_fill"][0].item())
                        min_wall_clr_m = min(
                            min_wall_clr_m, float(m["min_wall_clearance_ep"][0].item())
                        )
                        final_mass_kg = cur_mass
                        succeeded = bool(m["succeeded"][0].item())
                        unsafe = bool(m["unsafe"][0].item())

                    done_now = bool(term[0].item()) or bool(trunc[0].item())
                    # Capture every 10 Hz step BEFORE auto-reset overwrites the terminal pose!
                    if capture_this and (not done_now):
                        rgb = _capture_rgb(
                            eval_cam, (-6.2, -9.8, 7.8), (6.5, 0.0, 0.9), env.sim
                        )
                        frames.append(rgb)
                        if final_mass_kg > best_frame_mass:
                            best_frame_mass = final_mass_kg
                            peak_frame = rgb

                    if done_now:
                        break

                if capture_this and frames and args.render_dir is not None:
                    tag = "baseline" if is_baseline else "rl_teacher"
                    if peak_frame is not None:
                        Image.fromarray(peak_frame).save(
                            args.render_dir / f"v7_{tag}_{mode_name}_peak.png"
                        )
                    Image.fromarray(frames[-1]).save(
                        args.render_dir / f"v7_{tag}_{mode_name}_final.png"
                    )
                    try:
                        import imageio.v2 as imageio

                        mp4_path = args.render_dir / f"v7_{tag}_{mode_name}.mp4"
                        with imageio.get_writer(
                            str(mp4_path), fps=10, codec="libx264", macro_block_size=1
                        ) as writer:
                            for fr in frames:
                                writer.append_data(fr)
                    except Exception as exc:
                        print(f"[WARN] Could not write MP4 for {mode_name}: {exc}", flush=True)

                rec = {
                    "mode": mode_name,
                    "episode": ep_i,
                    "spawn": [sx, sy, syaw],
                    "succeeded": succeeded,
                    "unsafe": unsafe,
                    "wall_safe": min_wall_clr_m > env_cfg.wall_hard_clearance_m,
                    "steps": ep_steps,
                    "lifted_mass_kg": round(final_mass_kg, 1),
                    "max_mass_kg": round(max_mass_kg, 1),
                    "peak_abs_steer_deg": round(math.degrees(peak_abs_steer_rad), 1),
                    "cut_lip_y_m": round(cut_lip_y_m, 2),
                    "min_wall_clearance_m": round(min_wall_clr_m, 3),
                    "return": round(ep_return, 1),
                }
                mode_records.append(rec)
                all_episodes.append(rec)
                print(
                    f"[{mode_name:18s} ep{ep_i}] succ={int(succeeded)} "
                    f"lifted={rec['lifted_mass_kg']:5.1f}kg max={rec['max_mass_kg']:5.1f}kg "
                    f"steer={rec['peak_abs_steer_deg']:4.1f}deg cut_y={rec['cut_lip_y_m']:+5.2f}m "
                    f"clr={rec['min_wall_clearance_m']:+5.2f}m steps={ep_steps}",
                    flush=True,
                )

            per_mode_summary[mode_name] = {
                "episodes": len(mode_records),
                "success_rate": round(
                    sum(1 for r in mode_records if r["succeeded"]) / len(mode_records), 3
                ),
                "wall_safe_rate": round(
                    sum(1 for r in mode_records if r["wall_safe"]) / len(mode_records), 3
                ),
                "mean_lifted_mass_kg": round(
                    float(np.mean([r["lifted_mass_kg"] for r in mode_records])), 1
                ),
                "mean_max_mass_kg": round(
                    float(np.mean([r["max_mass_kg"] for r in mode_records])), 1
                ),
                "mean_peak_abs_steer_deg": round(
                    float(np.mean([r["peak_abs_steer_deg"] for r in mode_records])), 1
                ),
                "mean_abs_cut_lip_y_m": round(
                    float(np.mean([abs(r["cut_lip_y_m"]) for r in mode_records])), 2
                ),
            }

    report = {
        "schema": "wheel_loader_wide_yard_v7_eval_v1",
        "policy": args.policy,
        "particles": int(args.particles),
        "episodes_per_mode": int(args.episodes_per_mode),
        "min_success_mass_kg": float(env_cfg.min_success_mass_kg),
        "wall_s": round(time.perf_counter() - t_start, 1),
        "aggregate": {
            "total_episodes": len(all_episodes),
            "success_rate": round(
                sum(1 for r in all_episodes if r["succeeded"]) / max(len(all_episodes), 1), 3
            ),
            "wall_safe_rate": round(
                sum(1 for r in all_episodes if r["wall_safe"]) / max(len(all_episodes), 1), 3
            ),
            "mean_lifted_mass_kg": round(
                float(np.mean([r["lifted_mass_kg"] for r in all_episodes])), 1
            ),
            "mean_max_mass_kg": round(
                float(np.mean([r["max_mass_kg"] for r in all_episodes])), 1
            ),
            "mean_peak_abs_steer_deg": round(
                float(np.mean([r["peak_abs_steer_deg"] for r in all_episodes])), 1
            ),
            "mean_abs_cut_lip_y_m": round(
                float(np.mean([abs(r["cut_lip_y_m"]) for r in all_episodes])), 2
            ),
        },
        "per_mode": per_mode_summary,
        "episodes": all_episodes,
    }
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["aggregate"], indent=2), flush=True)

    raw_env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
