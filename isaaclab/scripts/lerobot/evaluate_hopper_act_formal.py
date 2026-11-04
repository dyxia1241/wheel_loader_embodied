#!/usr/bin/env python3
"""Evaluate the selected formal ACT checkpoint without touching the train split."""

from __future__ import annotations

import argparse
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

from act_formal_pilot import checkpoint_sha256, load_json, validate_config, write_json  # noqa: E402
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


def active_isaac_processes() -> list[int]:
    tokens = ("isaac-sim", "isaaclab.sh", "omni.kit", "deploy_hopper_act_policy.py")
    return [
        process.pid
        for process in psutil.process_iter(("pid", "cmdline"))
        if process.pid != os.getpid()
        and any(token in " ".join(process.info.get("cmdline") or []) for token in tokens)
    ]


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
                used = gpu_memory()["used_mib"]
                available = psutil.virtual_memory().available / 1024**3
                self.peak_total_gpu_mib = max(self.peak_total_gpu_mib, used)
                self.minimum_available_memory_gib = min(
                    self.minimum_available_memory_gib, available
                )
                if used > self.maximum_gpu_mib:
                    self.violation = f"GPU memory {used} MiB exceeded {self.maximum_gpu_mib} MiB"
                    return
                if available < self.minimum_memory_gib:
                    self.violation = (
                        f"available RAM {available:.3f} GiB fell below "
                        f"{self.minimum_memory_gib:.3f} GiB"
                    )
                    return
            except Exception as error:  # pragma: no cover - runtime guard
                self.violation = f"resource monitor failed: {error!r}"
                return

    def check(self) -> None:
        if self.violation is not None:
            raise RuntimeError(self.violation)

    def report(self) -> dict[str, Any]:
        minimum = self.minimum_available_memory_gib
        return {
            "peak_total_gpu_mib": self.peak_total_gpu_mib,
            "minimum_available_memory_gib": (
                None if math.isinf(minimum) else round(minimum, 3)
            ),
            "violation": self.violation,
        }


def altered_batch(batch: dict[str, Any], image_key: str, mode: str) -> dict[str, Any]:
    import torch

    result = dict(batch)
    image = batch[image_key]
    if mode == "normal":
        return result
    if mode == "zero_rgb":
        result[image_key] = torch.zeros_like(image)
        return result
    if mode == "shuffled_rgb":
        if image.shape[0] < 2:
            # Preserve the final singleton instead of dropping a held-out frame.
            # A horizontal flip is the deterministic visual mismatch fallback.
            result[image_key] = torch.flip(image, dims=(-1,))
            return result
        result[image_key] = torch.roll(image, shifts=1, dims=0)
        return result
    raise ValueError(f"Unknown visual evaluation mode: {mode}")


def policy_supervision_subset(dataset: Any, minimum_frame_index: int) -> Any:
    from torch.utils.data import Subset

    frame_indices = np.asarray(dataset.hf_dataset["frame_index"], dtype=np.int64)
    indices = np.flatnonzero(frame_indices >= minimum_frame_index).tolist()
    if not indices:
        raise ValueError("ACT settle crop removed every held-out sample.")
    return Subset(dataset, indices)


def evaluate(
    *,
    policy: Any,
    preprocessor: Any,
    dataset: Any,
    batch_size: int,
    image_key: str,
    mode: str,
    seed: int,
    monitor: ResourceMonitor,
) -> dict[str, float | int]:
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=0,
        shuffle=False,
        pin_memory=True,
        drop_last=False,
    )
    policy.train()  # ACT VAE exposes mu/logvar only through this branch.
    totals = {"loss": 0.0, "l1_loss": 0.0, "kld_loss": 0.0}
    seen = 0
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            monitor.check()
            processed = preprocessor(altered_batch(batch, image_key, mode))
            # Identical per-batch randomness makes the visual comparisons paired.
            torch.manual_seed(seed + batch_index)
            torch.cuda.manual_seed_all(seed + batch_index)
            with torch.autocast(
                device_type="cuda", dtype=torch.float16, enabled=policy.config.use_amp
            ):
                loss, values = policy.forward(processed)
            count = int(batch["action"].shape[0])
            totals["loss"] += float(loss.item()) * count
            totals["l1_loss"] += float(values["l1_loss"]) * count
            totals["kld_loss"] += float(values.get("kld_loss", 0.0)) * count
            seen += count
    return {"samples": seen} | {key: value / seen for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--training-report", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()

    config = load_json(args.config)
    validate_config(config)
    plan = load_json(args.plan)
    training = load_json(args.training_report)
    if training.get("status") != "passed" or training.get("phase") != "pilot":
        raise ValueError("Formal ACT pilot report did not pass.")
    if training["training"].get("test_episodes_read") is not False:
        raise ValueError("Test episodes were accessed during checkpoint selection.")
    if training.get("plan_sha256") != sha256_file(args.plan):
        raise ValueError("Training report is not bound to the supplied plan.")
    if plan.get("config_sha256") != training.get("config_sha256"):
        raise ValueError("Training report and plan use different configurations.")
    train_view = Path(plan["train_view"]["directory"])
    tree_sha, _, _ = sha256_tree(train_view)
    if tree_sha != plan["train_view"]["tree_sha256"]:
        raise ValueError("The immutable train view changed after training.")

    selected = training["training"]["best_checkpoint"]
    checkpoint = Path(selected["pretrained_model"])
    if checkpoint_sha256(checkpoint) != selected["checkpoint_sha256"]:
        raise ValueError("Selected ACT checkpoint digest mismatch.")
    if selected["plan_sha256"] != sha256_file(args.plan):
        raise ValueError("Selected ACT checkpoint is not bound to this plan.")
    if active_isaac_processes():
        raise RuntimeError("Offline ACT evaluation refused while Isaac is active.")

    resources = config["resources"]
    before = gpu_memory()
    ram_before = psutil.virtual_memory().available / 1024**3
    if before["free_mib"] < resources["minimum_free_gpu_mib"]:
        raise RuntimeError("Insufficient free GPU memory for formal ACT evaluation.")
    if ram_before < resources["minimum_available_system_memory_gib"]:
        raise RuntimeError("Insufficient available RAM for formal ACT evaluation.")
    os.environ["CUDA_VISIBLE_DEVICES"] = resources["cuda_visible_devices"]
    os.environ["OMP_NUM_THREADS"] = str(resources["omp_num_threads"])
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["NUMEXPR_NUM_THREADS"] = "2"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    torch.cuda.set_per_process_memory_fraction(0.35, 0)
    torch.set_num_threads(resources["omp_num_threads"])
    torch.backends.cudnn.benchmark = False
    seed = 20261104
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()

    monitor = ResourceMonitor(
        resources["maximum_total_gpu_mib"],
        resources["abort_available_system_memory_gib"],
    )
    monitor.start()
    report: dict[str, Any] = {}
    try:
        policy = ACTPolicy.from_pretrained(checkpoint).cuda()
        preprocessor, _ = make_pre_post_processors(
            policy_cfg=policy.config, pretrained_path=checkpoint
        )
        metadata = LeRobotDatasetMetadata(config["dataset"]["repo_id"], root=train_view)
        delta_timestamps = resolve_delta_timestamps(policy.config, metadata)
        validation_raw = LeRobotDataset(
            config["dataset"]["repo_id"],
            root=train_view,
            episodes=config["dataset"]["validation_episodes"],
            delta_timestamps=delta_timestamps,
            video_backend="pyav",
        )
        policy_start_frame = int(config["dataset"].get("policy_start_frame", 0))
        validation = policy_supervision_subset(validation_raw, policy_start_frame)
        batch_size = int(config["evaluation"]["offline_batch_size"])
        validation_results = {
            mode: evaluate(
                policy=policy,
                preprocessor=preprocessor,
                dataset=validation,
                batch_size=batch_size,
                image_key=config["dataset"]["image_key"],
                mode=mode,
                seed=seed + 500,
                monitor=monitor,
            )
            for mode in ("normal", "zero_rgb", "shuffled_rgb")
        }
        validation_frames_evaluated = len(validation)
        # The test split is opened exactly once, after checkpoint selection and
        # all validation-side diagnostics have completed.
        del validation
        test_raw = LeRobotDataset(
            config["dataset"]["repo_id"],
            root=train_view,
            episodes=config["dataset"]["test_episodes"],
            delta_timestamps=delta_timestamps,
            video_backend="pyav",
        )
        test = policy_supervision_subset(test_raw, policy_start_frame)
        test_frames_evaluated = len(test)
        test_result = evaluate(
            policy=policy,
            preprocessor=preprocessor,
            dataset=test,
            batch_size=batch_size,
            image_key=config["dataset"]["image_key"],
            mode="normal",
            seed=seed + 900,
            monitor=monitor,
        )
        monitor.check()
        normal = validation_results["normal"]
        visual_effect = {
            mode: {
                "loss_delta": result["loss"] - normal["loss"],
                "l1_loss_delta": result["l1_loss"] - normal["l1_loss"],
                "loss_ratio": result["loss"] / normal["loss"],
            }
            for mode, result in validation_results.items()
            if mode != "normal"
        }
        report = {
            "schema": "wheel_loader_hopper_act_formal_evaluation_v1",
            "status": "passed",
            "training_started": False,
            "optimizer_created": False,
            "backward_called": False,
            "checkpoint_selection_split": "validation",
            "selected_step": selected["step"],
            "checkpoint_sha256": selected["checkpoint_sha256"],
            "training_source_git_commit": training["source_git_commit"],
            "evaluation_source_git_commit": subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip(),
            "plan_sha256": sha256_file(args.plan),
            "split_access": {
                "train_episodes_read": [],
                "validation_episodes_read": config["dataset"]["validation_episodes"],
                "test_episodes_read_once_after_selection": config["dataset"]["test_episodes"],
                "validation_frames_used_for_normalization": 0,
                "test_frames_used_for_normalization": 0,
                "policy_start_frame": policy_start_frame,
                "validation_frames_evaluated": validation_frames_evaluated,
                "test_frames_evaluated": test_frames_evaluated,
            },
            "validation": validation_results,
            "visual_causal_probe": visual_effect,
            "test": {"normal": test_result},
            "resources": {
                "gpu_before": before,
                "available_system_memory_gib_before": round(ram_before, 3),
                "watchdog": monitor.report(),
                "peak_process_allocated_mib": round(
                    torch.cuda.max_memory_allocated() / 1024**2, 3
                ),
                "peak_process_reserved_mib": round(
                    torch.cuda.max_memory_reserved() / 1024**2, 3
                ),
                "num_workers": 0,
                "batch_size": batch_size,
            },
            "wall_seconds": round(time.perf_counter() - started, 3),
        }
    finally:
        monitor.stop()
    if report:
        report["resources"]["watchdog"] = monitor.report()
        write_json(args.report, report)
        print("ACT_FORMAL_EVALUATION_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
