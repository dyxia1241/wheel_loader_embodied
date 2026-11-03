#!/usr/bin/env python3
"""Run one bounded ACT forward pass without an optimizer, backward, or training."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import psutil


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from act_pilot import ACT_PILOT_PLAN_SCHEMA, load_json, validate_act_pilot_config  # noqa: E402
from lerobot_bridge import sha256_file, sha256_tree  # noqa: E402


def gpu_memory() -> dict[str, int]:
    output = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
            "-i",
            "0",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    total, used, free = (int(value.strip()) for value in output.split(","))
    return {"total_mib": total, "used_mib": used, "free_mib": free}


def active_isaac_processes() -> list[dict[str, Any]]:
    blocked = (
        "isaac-sim",
        "isaaclab.sh",
        "omni.kit",
        "run_hopper_task.py",
        "collect_hopper_staged_episode.py",
    )
    matches = []
    for process in psutil.process_iter(("pid", "cmdline")):
        if process.pid == os.getpid():
            continue
        command = " ".join(process.info.get("cmdline") or [])
        if any(token in command for token in blocked):
            matches.append({"pid": process.pid, "command": command[:240]})
    return matches


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    config = load_json(args.config)
    validate_act_pilot_config(config)
    plan = load_json(args.plan)
    if plan.get("schema") != ACT_PILOT_PLAN_SCHEMA or plan.get("status") != "planned":
        raise ValueError("ACT pilot training plan is not ready.")
    if plan.get("config") != config or plan.get("optimizer_steps") != 0:
        raise ValueError("ACT pilot plan differs from the zero-training configuration.")
    tree_sha256, file_count, dataset_bytes = sha256_tree(Path(plan["dataset"]["directory"]))
    if (
        tree_sha256 != plan["dataset"]["tree_sha256"]
        or file_count != plan["dataset"]["files"]
        or dataset_bytes != plan["dataset"]["bytes"]
    ):
        raise ValueError("ACT pilot dataset changed after planning.")

    resources = config["resources"]
    before = gpu_memory()
    available_system_gib = psutil.virtual_memory().available / 1024**3
    isaac_processes = active_isaac_processes()
    if before["free_mib"] < resources["minimum_free_gpu_mib"]:
        raise RuntimeError("ACT preflight refused: insufficient free GPU memory.")
    if available_system_gib < resources["minimum_available_system_memory_gib"]:
        raise RuntimeError("ACT preflight refused: insufficient available system memory.")
    if isaac_processes:
        raise RuntimeError(f"ACT preflight refused: Isaac process is active: {isaac_processes}.")

    os.environ["CUDA_VISIBLE_DEVICES"] = resources["cuda_visible_devices"]
    os.environ.setdefault("OMP_NUM_THREADS", str(resources["omp_num_threads"]))
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128"
    )

    import torch
    from torch.utils.data import DataLoader
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    if not torch.cuda.is_available():
        raise RuntimeError("ACT preflight requires CUDA.")
    torch.cuda.set_per_process_memory_fraction(0.65, 0)
    torch.set_num_threads(resources["omp_num_threads"])
    torch.manual_seed(config["training"]["seed"])
    torch.cuda.manual_seed_all(config["training"]["seed"])

    policy_values = dict(config["policy"])
    policy_values.pop("type")
    act_config = ACTConfig(**policy_values)
    metadata = LeRobotDatasetMetadata(
        config["dataset"]["repo_id"], root=plan["dataset"]["directory"]
    )
    delta_timestamps = resolve_delta_timestamps(act_config, metadata)
    dataset = LeRobotDataset(
        config["dataset"]["repo_id"],
        root=plan["dataset"]["directory"],
        episodes=config["dataset"]["train_episodes"],
        delta_timestamps=delta_timestamps,
        video_backend="pyav",
    )
    if dataset.num_episodes != len(config["dataset"]["train_episodes"]):
        raise ValueError("ACT preflight loaded the wrong training episode count.")

    torch.cuda.reset_peak_memory_stats()
    policy = make_policy(act_config, ds_meta=dataset.meta)
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=act_config,
        dataset_stats=dataset.meta.stats,
    )
    # Match the real trainer: DataLoader creates the batch before the LeRobot
    # processor normalizes and moves it to CUDA.
    loader = DataLoader(dataset, batch_size=1, num_workers=0, shuffle=False)
    batch = preprocessor(next(iter(loader)))
    expected_input_features = {
        config["dataset"]["image_key"],
        "observation.state",
    }
    if set(act_config.input_features) != expected_input_features:
        raise ValueError(f"ACT received unexpected inputs: {act_config.input_features}.")
    if set(act_config.output_features) != {"action"}:
        raise ValueError("ACT output feature is not the 4-D action.")
    with torch.inference_mode(), torch.autocast(
        device_type="cuda", dtype=torch.float16, enabled=act_config.use_amp
    ):
        loss, loss_values = policy.forward(batch)
    torch.cuda.synchronize()
    if not math.isfinite(float(loss.item())):
        raise ValueError("ACT preflight produced a non-finite forward loss.")
    peak_allocated_mib = round(torch.cuda.max_memory_allocated() / 1024**2, 3)
    peak_reserved_mib = round(torch.cuda.max_memory_reserved() / 1024**2, 3)
    during = gpu_memory()
    if during["used_mib"] > resources["maximum_allowed_peak_gpu_mib"]:
        raise RuntimeError("ACT preflight exceeded the total GPU memory gate.")

    parameter_count = sum(parameter.numel() for parameter in policy.parameters())
    trainable_parameter_count = sum(
        parameter.numel() for parameter in policy.parameters() if parameter.requires_grad
    )
    report = {
        "schema": "wheel_loader_hopper_act_pilot_preflight_v1",
        "status": "passed",
        "config_sha256": plan["config_sha256"],
        "plan_sha256": sha256_file(args.plan),
        "source_git_commit": plan["source_git_commit"],
        "environment": {
            "python": sys.version.split()[0],
            "lerobot": importlib.metadata.version("lerobot"),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
        },
        "dataset": {
            "tree_sha256": tree_sha256,
            "episodes_loaded": dataset.num_episodes,
            "frames_loaded": dataset.num_frames,
            "sample_image_shape": list(batch[config["dataset"]["image_key"]].shape),
            "sample_state_shape": list(batch["observation.state"].shape),
            "sample_action_shape": list(batch["action"].shape),
            "sample_action_pad_shape": list(batch["action_is_pad"].shape),
        },
        "policy": {
            "type": "act",
            "parameters": parameter_count,
            "trainable_parameters": trainable_parameter_count,
            "input_features": sorted(act_config.input_features),
            "output_features": sorted(act_config.output_features),
            "forward_loss": float(loss.item()),
            "loss_values": loss_values,
        },
        "resources": {
            "gpu_before": before,
            "gpu_during": during,
            "peak_process_allocated_mib": peak_allocated_mib,
            "peak_process_reserved_mib": peak_reserved_mib,
            "per_process_memory_fraction": 0.65,
            "available_system_memory_gib_before": round(available_system_gib, 3),
            "active_isaac_processes": isaac_processes,
        },
        "execution": {
            "training_started": False,
            "optimizer_created": False,
            "backward_called": False,
            "optimizer_steps": 0,
            "inference_forward_passes": 1,
        },
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(args.report, report)
    print(
        "ACT_PILOT_PREFLIGHT_PASS "
        + json.dumps(
            {
                "parameters": parameter_count,
                "peak_process_reserved_mib": peak_reserved_mib,
                "gpu_used_mib": during["used_mib"],
                "optimizer_steps": 0,
            },
            ensure_ascii=False,
        )
    )
    del batch, loader, preprocessor, policy, dataset, metadata
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
