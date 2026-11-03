#!/usr/bin/env python3
"""Guarded entry point for the future first ACT training run; disabled by default."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import psutil


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from act_pilot import ACT_PILOT_PLAN_SCHEMA, load_json, validate_act_pilot_config  # noqa: E402


def gpu_free_mib() -> int:
    value = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
            "-i",
            "0",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return int(value)


def active_isaac_processes() -> list[int]:
    blocked = (
        "isaac-sim",
        "isaaclab.sh",
        "omni.kit",
        "run_hopper_task.py",
        "collect_hopper_staged_episode.py",
    )
    return [
        process.pid
        for process in psutil.process_iter(("pid", "cmdline"))
        if process.pid != os.getpid()
        and any(token in " ".join(process.info.get("cmdline") or []) for token in blocked)
    ]


def cli_arguments(config: dict, plan: dict) -> list[str]:
    dataset = config["dataset"]
    policy = config["policy"]
    training = config["training"]
    return [
        f"--dataset.repo_id={dataset['repo_id']}",
        f"--dataset.root={plan['dataset']['directory']}",
        "--dataset.episodes=" + json.dumps(dataset["train_episodes"], separators=(",", ":")),
        f"--dataset.image_transforms.enable={str(training['image_transforms']).lower()}",
        "--policy.type=act",
        f"--policy.device={policy['device']}",
        f"--policy.use_amp={str(policy['use_amp']).lower()}",
        f"--policy.chunk_size={policy['chunk_size']}",
        f"--policy.n_action_steps={policy['n_action_steps']}",
        f"--policy.vision_backbone={policy['vision_backbone']}",
        f"--policy.pretrained_backbone_weights={policy['pretrained_backbone_weights']}",
        f"--policy.dim_model={policy['dim_model']}",
        f"--policy.n_heads={policy['n_heads']}",
        f"--policy.n_encoder_layers={policy['n_encoder_layers']}",
        f"--policy.n_decoder_layers={policy['n_decoder_layers']}",
        f"--policy.use_vae={str(policy['use_vae']).lower()}",
        f"--policy.kl_weight={policy['kl_weight']}",
        f"--policy.optimizer_lr={policy['optimizer_lr']}",
        f"--policy.optimizer_weight_decay={policy['optimizer_weight_decay']}",
        f"--policy.optimizer_lr_backbone={policy['optimizer_lr_backbone']}",
        f"--policy.push_to_hub={str(policy['push_to_hub']).lower()}",
        f"--seed={training['seed']}",
        f"--batch_size={training['batch_size']}",
        f"--steps={training['steps']}",
        f"--num_workers={training['num_workers']}",
        f"--log_freq={training['log_freq']}",
        f"--save_checkpoint={str(training['save_checkpoint']).lower()}",
        f"--save_freq={training['save_freq']}",
        f"--eval_freq={training['eval_freq']}",
        f"--wandb.enable={str(training['wandb']).lower()}",
        f"--output_dir={PROJECT_ROOT / training['output_dir']}",
        "--job_name=hopper_act_pilot_v1",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config = load_json(args.config)
    validate_act_pilot_config(config)
    plan = load_json(args.plan)
    if (
        plan.get("schema") != ACT_PILOT_PLAN_SCHEMA
        or plan.get("status") != "planned"
        or plan.get("config") != config
        or plan.get("optimizer_steps") != 0
    ):
        raise ValueError("ACT pilot plan is not a valid zero-training plan.")
    command = [
        str(Path(sys.prefix) / "bin/python"),
        str(Path(__file__).resolve()),
        "--config",
        str(args.config.resolve()),
        "--plan",
        str(args.plan.resolve()),
        "--execute",
    ]
    if not args.execute:
        print(
            "ACT_PILOT_TRAINING_DISABLED "
            + json.dumps(
                {"training_started": False, "optimizer_steps": 0, "future_command": command},
                ensure_ascii=False,
            )
        )
        return

    resources = config["resources"]
    if gpu_free_mib() < resources["minimum_free_gpu_mib"]:
        raise RuntimeError("ACT training refused: insufficient free GPU memory.")
    if (
        psutil.virtual_memory().available / 1024**3
        < resources["minimum_available_system_memory_gib"]
    ):
        raise RuntimeError("ACT training refused: insufficient available system memory.")
    if active_isaac_processes():
        raise RuntimeError("ACT training refused while an Isaac process is active.")
    if subprocess.run(
        ["git", "status", "--short", "--untracked-files=no"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip():
        raise RuntimeError("ACT training refused because tracked source files are dirty.")
    output_dir = PROJECT_ROOT / config["training"]["output_dir"]
    if output_dir.exists():
        raise FileExistsError(f"ACT training output already exists: {output_dir}.")

    os.environ["CUDA_VISIBLE_DEVICES"] = resources["cuda_visible_devices"]
    os.environ["OMP_NUM_THREADS"] = str(resources["omp_num_threads"])
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128"
    )
    import torch

    torch.cuda.set_per_process_memory_fraction(0.65, 0)
    sys.argv = ["lerobot-train", *cli_arguments(config, plan)]
    from lerobot.scripts.lerobot_train import train

    train()


if __name__ == "__main__":
    main()
