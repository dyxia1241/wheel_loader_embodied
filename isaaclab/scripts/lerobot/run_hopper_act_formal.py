#!/usr/bin/env python3
"""Run a resource-guarded ACT preflight, canary, or bounded formal pilot."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from act_formal_pilot import (  # noqa: E402
    checkpoint_sha256,
    load_json,
    resolve_project_path,
    validate_config,
    verify_plan,
    write_json,
)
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
        "collect_hopper_staged_episode.py",
        "deploy_hopper_act_policy.py",
    )
    matches = []
    for process in psutil.process_iter(("pid", "cmdline")):
        if process.pid == os.getpid():
            continue
        command = " ".join(process.info.get("cmdline") or [])
        if any(token in command for token in blocked):
            matches.append({"pid": process.pid, "command": command[:240]})
    return matches


def tracked_source_is_dirty() -> bool:
    return bool(
        subprocess.run(
            ["git", "status", "--short", "--untracked-files=no"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )


class ResourceMonitor:
    def __init__(self, maximum_gpu_mib: int, minimum_memory_gib: float) -> None:
        self.maximum_gpu_mib = maximum_gpu_mib
        self.minimum_memory_gib = minimum_memory_gib
        self.peak_total_gpu_mib = 0
        self.minimum_available_memory_gib = float("inf")
        self.violation: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop.wait(1.0):
            try:
                used_mib = gpu_memory()["used_mib"]
                available_gib = psutil.virtual_memory().available / 1024**3
                self.peak_total_gpu_mib = max(self.peak_total_gpu_mib, used_mib)
                self.minimum_available_memory_gib = min(
                    self.minimum_available_memory_gib, available_gib
                )
                if used_mib > self.maximum_gpu_mib:
                    self.violation = (
                        f"total GPU memory {used_mib} MiB exceeded "
                        f"{self.maximum_gpu_mib} MiB"
                    )
                    return
                if available_gib < self.minimum_memory_gib:
                    self.violation = (
                        f"available system memory {available_gib:.3f} GiB fell below "
                        f"{self.minimum_memory_gib:.3f} GiB"
                    )
                    return
            except Exception as error:  # pragma: no cover - defensive runtime guard
                self.violation = f"resource monitor failed: {error!r}"
                return

    def check(self) -> None:
        if self.violation is not None:
            raise RuntimeError(f"ACT resource watchdog stopped the run: {self.violation}")

    def report(self) -> dict[str, Any]:
        minimum = self.minimum_available_memory_gib
        return {
            "peak_total_gpu_mib": self.peak_total_gpu_mib,
            "minimum_available_memory_gib": (
                None if math.isinf(minimum) else round(minimum, 3)
            ),
            "violation": self.violation,
        }


def deterministic_subset(dataset: Any, sample_count: int) -> Any:
    from torch.utils.data import Subset

    count = min(sample_count, len(dataset))
    if count == len(dataset):
        indices = list(range(len(dataset)))
    else:
        indices = np.linspace(0, len(dataset) - 1, num=count, dtype=np.int64).tolist()
    return Subset(dataset, indices)


def policy_supervision_subset(dataset: Any, minimum_frame_index: int) -> Any:
    """Exclude the deterministic reset/settle prefix from policy supervision."""
    from torch.utils.data import Subset

    frame_indices = np.asarray(dataset.hf_dataset["frame_index"], dtype=np.int64)
    indices = np.flatnonzero(frame_indices >= minimum_frame_index).tolist()
    if not indices:
        raise ValueError("ACT settle crop removed every dataset sample.")
    return Subset(dataset, indices)


def evaluate_loss(
    *,
    policy: Any,
    preprocessor: Any,
    dataset: Any,
    batch_size: int,
    sample_count: int,
    seed: int,
    use_amp: bool,
    monitor: ResourceMonitor,
) -> dict[str, float | int]:
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(
        deterministic_subset(dataset, sample_count),
        batch_size=batch_size,
        num_workers=0,
        shuffle=False,
        pin_memory=True,
    )
    # ACT's VAE encoder only returns mu/log-variance through the training branch.
    # Keep that branch active while inference_mode disables gradients; the fixed
    # seed makes dropout and latent sampling repeatable across checkpoints.
    was_training = policy.training
    policy.train()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    totals = {"loss": 0.0, "l1_loss": 0.0, "kld_loss": 0.0}
    seen = 0
    with torch.inference_mode():
        for batch in loader:
            monitor.check()
            processed = preprocessor(batch)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss, values = policy.forward(processed)
            batch_count = int(batch["action"].shape[0])
            totals["loss"] += float(loss.item()) * batch_count
            totals["l1_loss"] += float(values["l1_loss"]) * batch_count
            totals["kld_loss"] += float(values.get("kld_loss", 0.0)) * batch_count
            seen += batch_count
    policy.train(was_training)
    return {"samples": seen} | {key: value / seen for key, value in totals.items()}


def save_checkpoint(
    *,
    output_dir: Path,
    step: int,
    policy: Any,
    preprocessor: Any,
    postprocessor: Any,
    plan_path: Path,
    phase: str,
    validation: dict[str, Any],
) -> dict[str, Any]:
    checkpoint_dir = output_dir / "checkpoints" / f"{step:06d}"
    pretrained_dir = checkpoint_dir / "pretrained_model"
    policy.save_pretrained(pretrained_dir)
    preprocessor.save_pretrained(pretrained_dir)
    postprocessor.save_pretrained(pretrained_dir)
    digest = checkpoint_sha256(pretrained_dir)
    record = {
        "step": step,
        "phase": phase,
        "pretrained_model": str(pretrained_dir.resolve()),
        "checkpoint_sha256": digest,
        "plan_sha256": sha256_file(plan_path),
        "validation": validation,
    }
    write_json(checkpoint_dir / "checkpoint.json", record)
    return record


def update_symlink(parent: Path, name: str, target: Path) -> None:
    link = parent / name
    if link.is_symlink():
        link.unlink()
    elif link.exists():
        raise FileExistsError(f"Refusing to replace non-symlink checkpoint alias: {link}")
    link.symlink_to(target.relative_to(parent))


def build_runtime(config: dict[str, Any], plan: dict[str, Any], episodes: list[int]) -> dict[str, Any]:
    import torch
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    policy_values = dict(config["policy"])
    policy_values.pop("type")
    policy_values.pop("grad_clip_norm")
    act_config = ACTConfig(**policy_values)
    root = plan["train_view"]["directory"]
    metadata = LeRobotDatasetMetadata(config["dataset"]["repo_id"], root=root)
    delta_timestamps = resolve_delta_timestamps(act_config, metadata)
    raw_dataset = LeRobotDataset(
        config["dataset"]["repo_id"],
        root=root,
        episodes=episodes,
        delta_timestamps=delta_timestamps,
        video_backend="pyav",
    )
    policy_start_frame = int(config["dataset"].get("policy_start_frame", 0))
    dataset = policy_supervision_subset(raw_dataset, policy_start_frame)
    policy = make_policy(act_config, ds_meta=raw_dataset.meta)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=act_config,
        dataset_stats=raw_dataset.meta.stats,
    )
    return {
        "torch": torch,
        "config": act_config,
        "metadata": metadata,
        "raw_dataset": raw_dataset,
        "dataset": dataset,
        "policy": policy,
        "preprocessor": preprocessor,
        "postprocessor": postprocessor,
        "delta_timestamps": delta_timestamps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--phase", choices=("preflight", "canary", "pilot"), required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    config = load_json(args.config)
    validate_config(config)
    plan = load_json(args.plan)
    verify_plan(PROJECT_ROOT, config, plan)
    if tracked_source_is_dirty():
        raise RuntimeError("Formal ACT refused because tracked source files are dirty.")
    if active_isaac_processes():
        raise RuntimeError("Formal ACT refused while an Isaac process is active.")

    resources = config["resources"]
    before = gpu_memory()
    available_before = psutil.virtual_memory().available / 1024**3
    if before["free_mib"] < resources["minimum_free_gpu_mib"]:
        raise RuntimeError("Formal ACT refused: insufficient free GPU memory.")
    if available_before < resources["minimum_available_system_memory_gib"]:
        raise RuntimeError("Formal ACT refused: insufficient available system memory.")

    os.environ["CUDA_VISIBLE_DEVICES"] = resources["cuda_visible_devices"]
    os.environ["OMP_NUM_THREADS"] = str(resources["omp_num_threads"])
    os.environ["MKL_NUM_THREADS"] = str(min(2, resources["omp_num_threads"]))
    os.environ["OPENBLAS_NUM_THREADS"] = str(min(2, resources["omp_num_threads"]))
    os.environ["NUMEXPR_NUM_THREADS"] = str(min(2, resources["omp_num_threads"]))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128"
    )

    import torch

    torch.cuda.set_per_process_memory_fraction(resources["per_process_memory_fraction"], 0)
    torch.set_num_threads(resources["omp_num_threads"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    seed = 20261104
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    monitor = ResourceMonitor(
        resources["maximum_total_gpu_mib"],
        resources["abort_available_system_memory_gib"],
    )
    monitor.start()
    runtime: dict[str, Any] | None = None
    report: dict[str, Any] = {}
    try:
        phase_cfg = config["phases"]["canary" if args.phase == "preflight" else args.phase]
        episodes = (
            phase_cfg["episodes"][:1] if args.phase == "preflight" else phase_cfg["episodes"]
        )
        runtime = build_runtime(config, plan, episodes)
        policy = runtime["policy"]
        preprocessor = runtime["preprocessor"]
        postprocessor = runtime["postprocessor"]
        train_dataset = runtime["dataset"]
        raw_train_dataset = runtime["raw_dataset"]
        act_config = runtime["config"]
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        raw_validation_dataset = LeRobotDataset(
            config["dataset"]["repo_id"],
            root=plan["train_view"]["directory"],
            episodes=config["dataset"]["validation_episodes"],
            delta_timestamps=runtime["delta_timestamps"],
            video_backend="pyav",
        )
        policy_start_frame = int(config["dataset"].get("policy_start_frame", 0))
        validation_dataset = policy_supervision_subset(
            raw_validation_dataset, policy_start_frame
        )

        from torch.utils.data import DataLoader

        loader = DataLoader(
            train_dataset,
            batch_size=1 if args.phase == "preflight" else phase_cfg["batch_size"],
            num_workers=0,
            shuffle=False if args.phase == "preflight" else True,
            pin_memory=True,
            drop_last=False,
        )
        torch.cuda.reset_peak_memory_stats()
        first_batch = next(iter(loader))
        processed = preprocessor(first_batch)
        policy.train()
        with torch.inference_mode(), torch.autocast(
            device_type="cuda", dtype=torch.float16, enabled=act_config.use_amp
        ):
            first_loss, first_values = policy.forward(processed)
        torch.cuda.synchronize()
        monitor.check()
        if not math.isfinite(float(first_loss.item())):
            raise ValueError("ACT preflight produced a non-finite loss.")
        del first_batch, processed

        common = {
            "schema": "wheel_loader_hopper_act_formal_run_v1",
            "status": "passed",
            "phase": args.phase,
            "source_git_commit": plan["source_git_commit"],
            "config_sha256": plan["config_sha256"],
            "plan_sha256": sha256_file(args.plan),
            "dataset": {
                "train_view_tree_sha256": plan["train_view"]["tree_sha256"],
                "episodes_loaded": raw_train_dataset.num_episodes,
                "source_frames_loaded": raw_train_dataset.num_frames,
                "supervision_frames_loaded": len(train_dataset),
                "policy_start_frame": policy_start_frame,
                "excluded_prefix_frames_loaded": raw_train_dataset.num_frames
                - len(train_dataset),
                "strict_stats_sha256": plan["train_view"]["stats_sha256"],
                "validation_frames_used_for_normalization": plan["normalization_report"]["validation_frames_used"],
                "test_frames_used_for_normalization": plan["normalization_report"]["test_frames_used"],
            },
            "deployment_contract": config.get(
                "deployment",
                {
                    "policy_start_frame": 0,
                    "control_steps_per_sample": 2,
                    "warmup_control_steps": 0,
                    "warmup_action": [0.0, 0.0, 0.0, 0.0],
                },
            ),
            "policy": {
                "parameters": sum(parameter.numel() for parameter in policy.parameters()),
                "trainable_parameters": sum(
                    parameter.numel() for parameter in policy.parameters() if parameter.requires_grad
                ),
                "input_features": sorted(act_config.input_features),
                "output_features": sorted(act_config.output_features),
                "first_forward_loss": float(first_loss.item()),
                "first_forward_values": first_values,
            },
            "environment": {
                "python": sys.version.split()[0],
                "lerobot": importlib.metadata.version("lerobot"),
                "torch": torch.__version__,
                "torch_cuda": torch.version.cuda,
                "device": torch.cuda.get_device_name(0),
            },
        }
        if args.phase == "preflight":
            report = common | {
                "training": {
                    "training_started": False,
                    "optimizer_created": False,
                    "backward_called": False,
                    "optimizer_steps": 0,
                }
            }
            print(
                "ACT_FORMAL_PREFLIGHT_PASS "
                + json.dumps(
                    {
                        "parameters": common["policy"]["parameters"],
                        "forward_loss": common["policy"]["first_forward_loss"],
                        "peak_allocated_mib": round(
                            torch.cuda.max_memory_allocated() / 1024**2, 3
                        ),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        else:
            output_dir = resolve_project_path(PROJECT_ROOT, phase_cfg["output_dir"])
            if output_dir.exists():
                raise FileExistsError(f"ACT output already exists: {output_dir}")
            output_dir.mkdir(parents=True)
            write_json(output_dir / "frozen_plan.json", plan)
            write_json(output_dir / "frozen_config.json", config)
            optimizer = torch.optim.AdamW(
                policy.get_optim_params(),
                lr=config["policy"]["optimizer_lr"],
                weight_decay=config["policy"]["optimizer_weight_decay"],
            )
            scaler = torch.amp.GradScaler("cuda", enabled=act_config.use_amp)
            policy.train()
            data_iterator = iter(loader)
            history: list[dict[str, float | int]] = []
            checkpoint_records: list[dict[str, Any]] = []
            initial_validation = evaluate_loss(
                policy=policy,
                preprocessor=preprocessor,
                dataset=validation_dataset,
                batch_size=phase_cfg["batch_size"],
                sample_count=phase_cfg["validation_samples"],
                seed=seed + 100,
                use_amp=act_config.use_amp,
                monitor=monitor,
            )
            policy.train()
            for step in range(1, phase_cfg["steps"] + 1):
                monitor.check()
                try:
                    batch = next(data_iterator)
                except StopIteration:
                    data_iterator = iter(loader)
                    batch = next(data_iterator)
                processed = preprocessor(batch)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type="cuda", dtype=torch.float16, enabled=act_config.use_amp
                ):
                    loss, values = policy.forward(processed)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite ACT loss at optimizer step {step}.")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    policy.parameters(), config["policy"]["grad_clip_norm"]
                )
                scaler.step(optimizer)
                scaler.update()
                record = {
                    "step": step,
                    "loss": float(loss.item()),
                    "l1_loss": float(values["l1_loss"]),
                    "kld_loss": float(values.get("kld_loss", 0.0)),
                    "grad_norm": float(grad_norm.item()),
                }
                history.append(record)
                if step % phase_cfg["log_freq"] == 0 or step == 1:
                    recent = history[-phase_cfg["log_freq"] :]
                    print(
                        "ACT_FORMAL_TRAIN_PROGRESS "
                        + json.dumps(
                            {
                                "phase": args.phase,
                                "step": step,
                                "steps": phase_cfg["steps"],
                                "mean_recent_loss": sum(item["loss"] for item in recent)
                                / len(recent),
                                "gpu_used_mib": gpu_memory()["used_mib"],
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
                if step % phase_cfg["save_freq"] == 0 or step == phase_cfg["steps"]:
                    validation = evaluate_loss(
                        policy=policy,
                        preprocessor=preprocessor,
                        dataset=validation_dataset,
                        batch_size=phase_cfg["batch_size"],
                        sample_count=phase_cfg["validation_samples"],
                        seed=seed + 100,
                        use_amp=act_config.use_amp,
                        monitor=monitor,
                    )
                    checkpoint_records.append(
                        save_checkpoint(
                            output_dir=output_dir,
                            step=step,
                            policy=policy,
                            preprocessor=preprocessor,
                            postprocessor=postprocessor,
                            plan_path=args.plan,
                            phase=args.phase,
                            validation=validation,
                        )
                    )
                    policy.train()
            torch.cuda.synchronize()
            best = min(checkpoint_records, key=lambda item: item["validation"]["loss"])
            checkpoint_parent = output_dir / "checkpoints"
            best_path = Path(best["pretrained_model"]).parent
            last_path = Path(checkpoint_records[-1]["pretrained_model"]).parent
            update_symlink(checkpoint_parent, "best", best_path)
            update_symlink(checkpoint_parent, "last", last_path)
            early_count = min(20, len(history))
            late_count = min(20, len(history))
            early_mean = sum(item["loss"] for item in history[:early_count]) / early_count
            late_mean = sum(item["loss"] for item in history[-late_count:]) / late_count
            post_settle_action_probe = None
            if args.phase == "canary":
                probe_batch = next(
                    iter(
                        DataLoader(
                            validation_dataset,
                            batch_size=1,
                            num_workers=0,
                            shuffle=False,
                            pin_memory=True,
                        )
                    )
                )
                probe_observation = {
                    key: value
                    for key, value in probe_batch.items()
                    if key.startswith("observation.")
                }
                policy.eval()
                policy.reset()
                with torch.inference_mode(), torch.autocast(
                    device_type="cuda", dtype=torch.float16, enabled=act_config.use_amp
                ):
                    predicted_action = postprocessor(
                        policy.select_action(preprocessor(probe_observation))
                    )[0]
                expert_action = probe_batch["action"][0]
                if expert_action.ndim == 2:
                    expert_action = expert_action[0]
                predicted_values = predicted_action.detach().cpu().tolist()
                expert_values = expert_action.detach().cpu().tolist()
                post_settle_action_probe = {
                    "episode_index": int(probe_batch["episode_index"][0].item()),
                    "frame_index": int(probe_batch["frame_index"][0].item()),
                    "predicted_action": predicted_values,
                    "expert_action": expert_values,
                    "action_l2_error": float(
                        np.linalg.norm(
                            np.asarray(predicted_values) - np.asarray(expert_values)
                        )
                    ),
                }
            report = common | {
                "training": {
                    "training_started": True,
                    "optimizer_created": True,
                    "backward_called": True,
                    "optimizer_steps": phase_cfg["steps"],
                    "batch_size": phase_cfg["batch_size"],
                    "train_episodes": phase_cfg["episodes"],
                    "initial_validation": initial_validation,
                    "checkpoints": checkpoint_records,
                    "best_checkpoint": best,
                    "early_train_loss_mean": early_mean,
                    "late_train_loss_mean": late_mean,
                    "loss_decreased": late_mean < early_mean,
                    "test_episodes_read": False,
                    "post_settle_action_probe": post_settle_action_probe,
                },
                "output_dir": str(output_dir),
            }
            write_json(output_dir / "training_history.json", {"history": history})
            print(
                "ACT_FORMAL_TRAIN_PASS "
                + json.dumps(
                    {
                        "phase": args.phase,
                        "optimizer_steps": phase_cfg["steps"],
                        "early_train_loss_mean": early_mean,
                        "late_train_loss_mean": late_mean,
                        "best_step": best["step"],
                        "best_validation_loss": best["validation"]["loss"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    except BaseException as error:
        report = {
            "schema": "wheel_loader_hopper_act_formal_run_v1",
            "status": "failed",
            "phase": args.phase,
            "error": repr(error),
            "training_started": args.phase != "preflight",
        }
        raise
    finally:
        monitor.stop()
        if report:
            report["resources"] = {
                "gpu_before": before,
                "available_system_memory_gib_before": round(available_before, 3),
                "watchdog": monitor.report(),
                "peak_process_allocated_mib": (
                    round(torch.cuda.max_memory_allocated() / 1024**2, 3)
                    if torch.cuda.is_initialized()
                    else 0.0
                ),
                "peak_process_reserved_mib": (
                    round(torch.cuda.max_memory_reserved() / 1024**2, 3)
                    if torch.cuda.is_initialized()
                    else 0.0
                ),
                "per_process_memory_fraction": resources["per_process_memory_fraction"],
                "omp_num_threads": resources["omp_num_threads"],
            }
            report["wall_seconds"] = round(time.perf_counter() - started, 3)
            write_json(args.report, report)
        if runtime is not None:
            runtime.clear()
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
