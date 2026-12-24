"""Train V7 Wide-Yard 4-DoF Pile-Adaptive Privileged RL Teacher via RSL-RL PPO."""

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
    parser.add_argument("--particles", type=int, default=1600)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--max-iterations", type=int, default=300)
    parser.add_argument("--steps-per-env", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--desired-kl", type=float, default=0.015)
    parser.add_argument("--entropy-coef", type=float, default=0.006)
    parser.add_argument("--init-noise-std", type=float, default=0.55)
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[512, 256, 128])
    parser.add_argument("--save-interval", type=int, default=50)
    parser.add_argument("--fixed-pile-mode", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--warm-start", type=Path, default=None)
    parser.add_argument("--w4-smooth-hydraulics", action="store_true", default=False)
    parser.add_argument("--w4-residual-dr", action="store_true", default=False)
    parser.add_argument("--w4-physics-dr", action="store_true", default=False)
    parser.add_argument("--wall-penalty-scale", type=float, default=1.0)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    args.enable_cameras = False
    return args


def _build_train_cfg(args: argparse.Namespace) -> dict:
    return {
        "seed": int(args.seed),
        "device": "cuda:0",
        "num_steps_per_env": int(args.steps_per_env),
        "max_iterations": int(args.max_iterations),
        "save_interval": int(args.save_interval),
        "experiment_name": args.output_dir.name,
        "run_name": "",
        "logger": "tensorboard",
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "clip_actions": 1.0,
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": list(args.hidden_dims),
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": float(args.init_noise_std),
                "std_type": "scalar",
            },
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": list(args.hidden_dims),
            "activation": "elu",
            "obs_normalization": True,
        },
        "algorithm": {
            "class_name": "PPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": float(args.entropy_coef),
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": float(args.lr),
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": float(args.desired_kl),
            "max_grad_norm": 1.0,
            "optimizer": "adam",
            "normalize_advantage_per_mini_batch": False,
            "share_cnn_encoders": False,
        },
    }


def main() -> None:
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    launcher = AppLauncher(args)
    simulation_app = launcher.app

    isaaclab_dir = Path(__file__).resolve().parents[1]
    if str(isaaclab_dir) not in sys.path:
        sys.path.insert(0, str(isaaclab_dir))

    import gymnasium as gym
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    from wheel_loader_task.wide_yard_v7_obs import V7_PRIVILEGED_OBS_DIM
    from wheel_loader_task.wide_yard_v7_rl_env import register_wide_yard_v7_rl_task
    from wheel_loader_task.wide_yard_v7_rl_env_cfg import make_wide_yard_v7_rl_env_cfg

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    task_id = register_wide_yard_v7_rl_task()
    t_init = time.perf_counter()
    env_cfg = make_wide_yard_v7_rl_env_cfg(
        num_envs=int(args.num_envs),
        particle_count=int(args.particles),
        seed=int(args.seed),
        device="cuda:0",
        fixed_pile_mode=args.fixed_pile_mode,
        eval_deterministic_reset=False,
        enable_y_flip_augmentation=True,
        enable_smooth_hydraulics=bool(args.w4_smooth_hydraulics),
        enable_residual_depletion_dr=bool(args.w4_residual_dr),
        enable_physics_dr=bool(args.w4_physics_dr),
        wall_penalty_scale=float(args.wall_penalty_scale),
    )
    raw_env = gym.make(task_id, cfg=env_cfg)
    wrapped_env = RslRlVecEnvWrapper(raw_env, clip_actions=1.0)
    init_wall_s = time.perf_counter() - t_init
    print(
        f"[INFO] V7 RL env ready in {init_wall_s:.1f}s "
        f"(particles={args.particles}, num_envs={args.num_envs}, obs_dim={V7_PRIVILEGED_OBS_DIM})",
        flush=True,
    )

    train_cfg = _build_train_cfg(args)
    runner = OnPolicyRunner(wrapped_env, train_cfg, log_dir=str(args.output_dir), device="cuda:0")
    actor_mod = runner.alg.actor if hasattr(runner.alg, "actor") else runner.alg.policy

    if args.resume is not None:
        runner.load(str(args.resume))
        print(f"[INFO] Resumed full PPO runner from {args.resume}", flush=True)
    elif args.warm_start is not None:
        ckpt = torch.load(str(args.warm_start), map_location="cuda:0", weights_only=False)
        state_dict = ckpt.get("actor_state_dict") or ckpt.get("model_state_dict")
        if state_dict is None:
            raise KeyError(f"Warm-start checkpoint {args.warm_start} missing actor_state_dict.")
        actor_mod.load_state_dict(state_dict, strict=True)
        critic_mod = getattr(runner.alg, "critic", None)
        if (
            critic_mod is not None
            and hasattr(critic_mod, "obs_normalizer")
            and hasattr(actor_mod, "obs_normalizer")
        ):
            critic_mod.obs_normalizer.load_state_dict(
                actor_mod.obs_normalizer.state_dict(), strict=True
            )
        dist = getattr(actor_mod, "distribution", None)
        if dist is not None:
            with torch.no_grad():
                if hasattr(dist, "std_param"):
                    dist.std_param.fill_(float(args.init_noise_std))
                elif hasattr(dist, "log_std_param"):
                    dist.log_std_param.fill_(math.log(float(args.init_noise_std)))
        print(f"[INFO] Warm-started actor from {args.warm_start}", flush=True)
    else:
        # Neutral floor-skimming forward-approach initialization inside unsaturated range:
        # wheel=+0.40 (~1.56 rad/s), steer=0.0, boom=-0.55 (-0.03 rad), bucket=+0.25 (+0.05 rad).
        last_linear = None
        for mod in actor_mod.mlp.modules():
            if isinstance(mod, torch.nn.Linear):
                last_linear = mod
        if last_linear is not None and last_linear.bias is not None and last_linear.bias.numel() == 4:
            with torch.no_grad():
                last_linear.weight.mul_(0.08)
                last_linear.bias.copy_(
                    torch.tensor([0.40, 0.0, -0.55, 0.25], device=last_linear.bias.device)
                )

    meta = {
        "schema": "wheel_loader_wide_yard_v7_rl_v1",
        "task_id": task_id,
        "obs_dim": V7_PRIVILEGED_OBS_DIM,
        "action_dim": 4,
        "particles": int(args.particles),
        "num_envs": int(args.num_envs),
        "steps_per_env": int(args.steps_per_env),
        "max_iterations": int(args.max_iterations),
        "policy_control_hz": round(1.0 / float(raw_env.unwrapped.step_dt), 2),
        "seed": int(args.seed),
        "hidden_dims": list(args.hidden_dims),
        "activation": "elu",
        "obs_normalization": True,
        "init_noise_std": float(args.init_noise_std),
        "lr": float(args.lr),
        "entropy_coef": float(args.entropy_coef),
        "fixed_pile_mode": args.fixed_pile_mode,
        "min_success_mass_kg": float(env_cfg.min_success_mass_kg),
        "target_fill_mass_kg": float(env_cfg.target_fill_mass_kg),
        "steering_target_range": list(env_cfg.steering_target_range),
        "wheel_target_range": list(env_cfg.wheel_target_range),
        "boom_target_range": list(env_cfg.boom_target_range),
        "bucket_target_range": list(env_cfg.bucket_target_range),
        "init_wall_s": round(init_wall_s, 2),
        "train_cfg": train_cfg,
    }
    (args.output_dir / "train_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
    )

    t_train = time.perf_counter()
    runner.learn(num_learning_iterations=int(args.max_iterations), init_at_random_ep_len=True)
    train_wall_s = time.perf_counter() - t_train

    final_ckpt = args.output_dir / f"model_{args.max_iterations}.pt"
    if not final_ckpt.exists():
        runner.save(str(final_ckpt))

    actor_mod = runner.alg.actor if hasattr(runner.alg, "actor") else runner.alg.policy
    export_path = args.output_dir / "actor_inference.pt"
    torch.save(
        {
            "schema": "wheel_loader_wide_yard_v7_rl_actor_v1",
            "obs_dim": V7_PRIVILEGED_OBS_DIM,
            "action_dim": 4,
            "hidden_dims": list(args.hidden_dims),
            "activation": "elu",
            "obs_normalization": True,
            "particles_trained": int(args.particles),
            "checkpoint": str(final_ckpt),
            "actor_state_dict": actor_mod.state_dict(),
        },
        export_path,
    )

    total_env_steps = int(args.max_iterations) * int(args.num_envs) * int(args.steps_per_env)
    summary = {
        "schema": "wheel_loader_wide_yard_v7_rl_summary_v1",
        "particles": int(args.particles),
        "num_envs": int(args.num_envs),
        "max_iterations": int(args.max_iterations),
        "total_env_steps": total_env_steps,
        "init_wall_s": round(init_wall_s, 2),
        "train_wall_s": round(train_wall_s, 2),
        "env_steps_per_s": round(total_env_steps / max(train_wall_s, 1e-6), 2),
        "final_checkpoint": str(final_ckpt),
        "actor_inference": str(export_path),
        "final_log": {
            k: round(float(v), 4)
            for k, v in raw_env.unwrapped.extras.get("log", {}).items()
            if isinstance(v, (int, float))
        },
    }
    (args.output_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)

    wrapped_env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
