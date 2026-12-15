"""Train Stage-1 Privileged-State RL Local Scoop Teacher via RSL-RL PPO."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--max-iterations", type=int, default=400)
    parser.add_argument("--steps-per-env", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--desired-kl", type=float, default=0.015)
    parser.add_argument("--entropy-coef", type=float, default=0.008)
    parser.add_argument("--init-noise-std", type=float, default=0.6)
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[256, 256, 128])
    parser.add_argument("--save-interval", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--warm-start",
        type=Path,
        default=None,
        help="Warm-start actor weights + obs normalizer from a prior checkpoint with fresh critic/std.",
    )
    parser.add_argument(
        "--physics-dr",
        action="store_true",
        help="Enable Stage 3B stratified per-env granule mass & friction domain randomization.",
    )
    parser.add_argument(
        "--preserve-pile-face",
        action="store_true",
        help="Enable Stage 3B multi-cycle pile-face preservation shaping on full (Trip-1) piles.",
    )
    parser.add_argument(
        "--rim-safe-payload",
        action="store_true",
        help="Enable Stage 3B-v2 rim-safe payload ceiling (<=26 stones) and deep carry-curl shaping.",
    )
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
    import wheel_loader_task
    from wheel_loader_task.two_scoop_local_rl_env_cfg import (
        TwoScoopLocalRLEnvCfg,
        apply_rim_safe_payload_cfg,
    )
    from wheel_loader_task.two_scoop_local_rl_obs import PRIVILEGED_OBS_DIM
    from wheel_loader_task.two_scoop_transfer_contract import frozen_contract_sha256

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    env_cfg = TwoScoopLocalRLEnvCfg()
    env_cfg.seed = int(args.seed)
    env_cfg.scene.num_envs = int(args.num_envs)
    env_cfg.sim.device = "cuda:0"
    env_cfg.enable_physics_dr = bool(args.physics_dr)
    env_cfg.enable_pile_face_preserve = bool(args.preserve_pile_face)
    if bool(args.rim_safe_payload):
        apply_rim_safe_payload_cfg(env_cfg)

    raw_env = gym.make(wheel_loader_task.TWO_SCOOP_LOCAL_RL_TASK_ID, cfg=env_cfg)
    wrapped_env = RslRlVecEnvWrapper(raw_env, clip_actions=1.0)

    train_cfg = _build_train_cfg(args)
    runner = OnPolicyRunner(wrapped_env, train_cfg, log_dir=str(args.output_dir), device="cuda:0")
    if args.resume is not None:
        runner.load(str(args.resume))
    elif args.warm_start is not None:
        import math

        ckpt = torch.load(str(args.warm_start), map_location="cuda:0", weights_only=False)
        actor_mod = runner.alg.actor if hasattr(runner.alg, "actor") else runner.alg.policy
        state_dict = ckpt.get("actor_state_dict") or ckpt.get("model_state_dict")
        if state_dict is None:
            raise KeyError(f"Warm-start checkpoint {args.warm_start} missing actor_state_dict.")
        actor_mod.load_state_dict(state_dict, strict=True)
        # Share the converged observation normalizer with the fresh critic so value learning starts well-scaled.
        critic_mod = getattr(runner.alg, "critic", None)
        if critic_mod is not None and hasattr(critic_mod, "obs_normalizer") and hasattr(actor_mod, "obs_normalizer"):
            critic_mod.obs_normalizer.load_state_dict(actor_mod.obs_normalizer.state_dict(), strict=True)
        # Reset exploration std to init_noise_std while keeping learned actor & obs_normalizer.
        dist = getattr(actor_mod, "distribution", None)
        if dist is not None:
            with torch.no_grad():
                if hasattr(dist, "std_param"):
                    dist.std_param.fill_(float(args.init_noise_std))
                elif hasattr(dist, "log_std_param"):
                    dist.log_std_param.fill_(math.log(float(args.init_noise_std)))
        print(f"[INFO] Warm-started actor from {args.warm_start} with std={args.init_noise_std}")
    else:
        # Neutral physical initialization around low-blade forward scoop entry:
        # without this, action=0 lifts boom to +0.24 rad (mid-air) on step 0.
        actor_mod = runner.alg.actor if hasattr(runner.alg, "actor") else runner.alg.policy
        last_linear = None
        for m in actor_mod.mlp.modules():
            if isinstance(m, torch.nn.Linear):
                last_linear = m
        if last_linear is not None and last_linear.bias is not None and last_linear.bias.numel() == 4:
            with torch.no_grad():
                last_linear.weight.mul_(0.1)
                last_linear.bias.copy_(
                    torch.tensor([0.35, 0.0, -0.80, 0.20], device=last_linear.bias.device)
                )

    # Save exact training metadata for reproducibility and standalone policy loading.
    meta = {
        "schema": "wheel_loader_two_scoop_local_rl_v1",
        "task_id": wheel_loader_task.TWO_SCOOP_LOCAL_RL_TASK_ID,
        "frozen_contract_sha256": frozen_contract_sha256(),
        "obs_dim": PRIVILEGED_OBS_DIM,
        "action_dim": 4,
        "policy_control_hz": round(1.0 / float(raw_env.unwrapped.step_dt), 2),
        "action_repeat_at_30hz": max(1, int(round(float(raw_env.unwrapped.step_dt) * 30.0))),
        "policy_max_abs_steer_action": float(env_cfg.policy_max_abs_steer_action),
        "policy_min_boom_action": float(env_cfg.policy_min_boom_action),
        "policy_max_boom_action": float(env_cfg.policy_max_boom_action),
        "policy_min_bucket_action": float(env_cfg.policy_min_bucket_action),
        "policy_min_bucket_action_later": float(env_cfg.policy_min_bucket_action_later),
        "policy_max_bucket_action": float(env_cfg.policy_max_bucket_action),
        "num_envs": int(args.num_envs),
        "steps_per_env": int(args.steps_per_env),
        "max_iterations": int(args.max_iterations),
        "seed": int(args.seed),
        "hidden_dims": list(args.hidden_dims),
        "activation": "elu",
        "obs_normalization": True,
        "init_noise_std": float(args.init_noise_std),
        "lr": float(args.lr),
        "entropy_coef": float(args.entropy_coef),
        "warm_start": str(args.warm_start) if args.warm_start is not None else None,
        "enable_physics_dr": bool(args.physics_dr),
        "enable_pile_face_preserve": bool(args.preserve_pile_face),
        "enable_rim_safe_payload": bool(args.rim_safe_payload),
        "overheap_start_stones": int(env_cfg.overheap_start_stones),
        "handoff_clean_bucket_rad": float(env_cfg.handoff_clean_bucket_rad),
        "physics_dr_summary": getattr(raw_env.unwrapped, "physics_dr_summary", None),
        "train_cfg": train_cfg,
    }
    (args.output_dir / "train_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
    )

    t0 = time.perf_counter()
    runner.learn(num_learning_iterations=int(args.max_iterations), init_at_random_ep_len=True)
    wall_s = time.perf_counter() - t0

    # Save final checkpoint + standalone actor inference bundle (works cleanly on CPU/GPU).
    final_ckpt = args.output_dir / f"model_{args.max_iterations}.pt"
    if not final_ckpt.exists():
        runner.save(str(final_ckpt))
    inference_policy = runner.get_inference_policy(device="cpu")
    export_path = args.output_dir / "actor_inference.pt"
    torch.save(
        {
            "schema": "wheel_loader_two_scoop_local_rl_actor_v1",
            "obs_dim": PRIVILEGED_OBS_DIM,
            "action_dim": 4,
            "hidden_dims": list(args.hidden_dims),
            "activation": "elu",
            "obs_normalization": True,
            "checkpoint": str(final_ckpt),
            "actor_state_dict": runner.alg.policy.state_dict()
            if hasattr(runner.alg, "policy")
            else runner.alg.actor.state_dict(),
        },
        export_path,
    )
    # Also export TorchScript JIT policy for zero-dependency deployment in eval.
    jit_path = args.output_dir / "actor_jit.pt"
    try:
        from isaaclab_rl.rsl_rl import export_policy_as_jit

        policy_nn = runner.alg.policy if hasattr(runner.alg, "policy") else runner.alg.actor
        normalizer = getattr(runner, "obs_normalizer", None)
        export_policy_as_jit(
            policy_nn,
            normalizer=normalizer,
            path=str(args.output_dir),
            filename=jit_path.name,
        )
    except Exception as exc:
        print(f"[warn] export_policy_as_jit skipped ({exc}); checkpoint + actor_inference.pt saved.")

    # Quick sanity forward pass on dummy obs.
    with torch.no_grad():
        dummy = torch.zeros((1, PRIVILEGED_OBS_DIM), dtype=torch.float32)
        try:
            from tensordict import TensorDict

            sample_out = inference_policy(TensorDict({"policy": dummy}, batch_size=[1]))
        except Exception:
            sample_out = inference_policy(dummy)
        sample_finite = bool(torch.isfinite(sample_out).all().item())

    final_log = {
        str(k): (float(v.item()) if isinstance(v, torch.Tensor) and v.numel() == 1 else float(v) if isinstance(v, (int, float)) else str(v))
        for k, v in raw_env.unwrapped.extras.get("log", {}).items()
    }
    summary = {
        "schema": "wheel_loader_two_scoop_local_rl_train_summary_v1",
        "wall_time_s": round(wall_s, 2),
        "total_env_steps": int(args.num_envs) * int(args.steps_per_env) * int(args.max_iterations),
        "steps_per_sec": round(
            (int(args.num_envs) * int(args.steps_per_env) * int(args.max_iterations))
            / max(wall_s, 1e-6),
            1,
        ),
        "final_checkpoint": str(final_ckpt),
        "jit_policy": str(jit_path) if jit_path.exists() else None,
        "sample_inference_finite": sample_finite,
        "last_env_log": final_log,
    }
    (args.output_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)

    wrapped_env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
