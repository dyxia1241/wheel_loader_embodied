#!/usr/bin/env python3
"""Serve the selected ACT checkpoint to Isaac through a local Unix socket."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from act_formal_pilot import checkpoint_sha256, load_json, write_json  # noqa: E402
from lerobot_bridge.act_ipc import receive_message, send_message  # noqa: E402


def gpu_used_mib() -> int:
    return int(
        subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-i",
                "0",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--training-report", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--maximum-total-gpu-mib", type=int, default=18432)
    parser.add_argument("--minimum-available-ram-gib", type=float, default=6.0)
    args = parser.parse_args()
    started = time.perf_counter()

    socket_path = args.socket.resolve()
    allowed_root = (PROJECT_ROOT / "isaaclab" / "logs").resolve()
    allowed_temporary = (
        socket_path.parent == Path("/tmp")
        and socket_path.name.startswith("wheel_loader_act_")
        and socket_path.suffix == ".sock"
    )
    if not socket_path.is_relative_to(allowed_root) and not allowed_temporary:
        raise ValueError(
            "ACT policy socket must stay under isaaclab/logs or use the "
            "/tmp/wheel_loader_act_*.sock namespace."
        )
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    if socket_path.exists():
        if not socket_path.is_socket():
            raise FileExistsError(f"Refusing to replace non-socket path: {socket_path}")
        socket_path.unlink()

    training = load_json(args.training_report)
    if training.get("status") != "passed" or training.get("phase") != "pilot":
        raise ValueError("ACT policy server requires a passed formal pilot report.")
    selected = training["training"]["best_checkpoint"]
    checkpoint = Path(selected["pretrained_model"])
    if checkpoint_sha256(checkpoint) != selected["checkpoint_sha256"]:
        raise ValueError("Selected ACT checkpoint digest mismatch.")
    deployment_contract = training.get(
        "deployment_contract",
        {
            "policy_start_frame": 0,
            "control_steps_per_sample": 2,
            "warmup_control_steps": 0,
            "warmup_action": [0.0, 0.0, 0.0, 0.0],
        },
    )
    if (
        deployment_contract.get("warmup_control_steps")
        != deployment_contract.get("policy_start_frame", 0)
        * deployment_contract.get("control_steps_per_sample", 0)
        or len(deployment_contract.get("warmup_action", [])) != 4
    ):
        raise ValueError("ACT deployment warm-up contract is invalid.")

    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["NUMEXPR_NUM_THREADS"] = "2"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    torch.cuda.set_per_process_memory_fraction(0.20, 0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats()
    policy = ACTPolicy.from_pretrained(checkpoint).cuda().eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config, pretrained_path=checkpoint
    )
    policy.reset()

    process = psutil.Process()
    requests = 0
    clamp_count = 0
    raw_actions: list[np.ndarray] = []
    command_actions: list[np.ndarray] = []
    latencies_ms: list[float] = []
    peak_total_gpu_mib = gpu_used_mib()
    minimum_available_ram_gib = psutil.virtual_memory().available / 1024**3
    disconnected = False
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(socket_path))
    server.listen(1)
    server.settimeout(120.0)
    print(f"ACT_POLICY_SERVER_READY {socket_path}", flush=True)
    try:
        connection, _ = server.accept()
        with connection:
            connection.settimeout(30.0)
            while True:
                try:
                    message = receive_message(connection)
                except EOFError:
                    disconnected = True
                    break
                command = message.get("command")
                if command == "hello":
                    send_message(
                        connection,
                        {
                            "status": "ok",
                            "checkpoint_sha256": selected["checkpoint_sha256"],
                            "selected_step": selected["step"],
                            "state_dim": 23,
                            "action_dim": 4,
                            "image_shape_hwc": [240, 320, 3],
                            "n_action_steps": policy.config.n_action_steps,
                            "deployment_contract": deployment_contract,
                        },
                    )
                    continue
                if command == "reset":
                    policy.reset()
                    send_message(connection, {"status": "ok"})
                    continue
                if command == "shutdown":
                    send_message(connection, {"status": "ok"})
                    break
                if command != "act":
                    send_message(connection, {"status": "error", "error": "unknown command"})
                    continue
                request_started = time.perf_counter()
                state = np.asarray(message.get("state"), dtype=np.float32)
                image = np.asarray(message.get("rgb"), dtype=np.uint8)
                if state.shape != (23,) or image.shape != (240, 320, 3):
                    send_message(
                        connection,
                        {"status": "error", "error": f"shape mismatch {state.shape}/{image.shape}"},
                    )
                    continue
                if not np.isfinite(state).all():
                    send_message(connection, {"status": "error", "error": "non-finite state"})
                    continue
                batch = {
                    "observation.state": torch.from_numpy(state.copy()).unsqueeze(0),
                    "observation.images.policy_camera": torch.from_numpy(
                        np.ascontiguousarray(image.transpose(2, 0, 1))
                    ).unsqueeze(0).float().div_(255.0),
                }
                with torch.inference_mode(), torch.autocast(
                    device_type="cuda", dtype=torch.float16, enabled=policy.config.use_amp
                ):
                    action = postprocessor(policy.select_action(preprocessor(batch)))
                raw = action[0].numpy().astype(np.float32, copy=False)
                clipped = np.clip(raw, -1.0, 1.0)
                clamp_count += int(not np.array_equal(raw, clipped))
                raw_actions.append(raw.copy())
                command_actions.append(clipped.copy())
                requests += 1
                latency_ms = (time.perf_counter() - request_started) * 1000.0
                latencies_ms.append(latency_ms)
                if requests % 15 == 0:
                    total_gpu = gpu_used_mib()
                    available_ram = psutil.virtual_memory().available / 1024**3
                    peak_total_gpu_mib = max(peak_total_gpu_mib, total_gpu)
                    minimum_available_ram_gib = min(minimum_available_ram_gib, available_ram)
                    if total_gpu > args.maximum_total_gpu_mib:
                        raise RuntimeError("ACT/Isaac total GPU memory exceeded the deployment gate.")
                    if available_ram < args.minimum_available_ram_gib:
                        raise RuntimeError("Available RAM fell below the deployment gate.")
                send_message(
                    connection,
                    {
                        "status": "ok",
                        "raw_action": raw,
                        "action": clipped,
                        "server_clipped": bool(not np.array_equal(raw, clipped)),
                        "latency_ms": latency_ms,
                    },
                )
    finally:
        server.close()
        if socket_path.exists() and socket_path.is_socket():
            socket_path.unlink()

    raw_array = np.asarray(raw_actions, dtype=np.float32).reshape((-1, 4))
    command_array = np.asarray(command_actions, dtype=np.float32).reshape((-1, 4))
    report: dict[str, Any] = {
        "schema": "wheel_loader_hopper_act_policy_server_v1",
        "status": "disconnected" if disconnected else "passed",
        "checkpoint_sha256": selected["checkpoint_sha256"],
        "selected_step": selected["step"],
        "deployment_contract": deployment_contract,
        "requests": requests,
        "clamped_actions": clamp_count,
        "raw_action_statistics": {
            "minimum": np.min(raw_array, axis=0).tolist() if requests else [0.0] * 4,
            "maximum": np.max(raw_array, axis=0).tolist() if requests else [0.0] * 4,
            "mean": np.mean(raw_array, axis=0).tolist() if requests else [0.0] * 4,
        },
        "command_action_statistics": {
            "minimum": np.min(command_array, axis=0).tolist() if requests else [0.0] * 4,
            "maximum": np.max(command_array, axis=0).tolist() if requests else [0.0] * 4,
            "mean": np.mean(command_array, axis=0).tolist() if requests else [0.0] * 4,
        },
        "latency_ms": {
            "mean": float(np.mean(latencies_ms or [0.0])),
            "maximum": float(np.max(latencies_ms or [0.0])),
        },
        "resources": {
            "peak_total_gpu_mib": peak_total_gpu_mib,
            "minimum_available_ram_gib": round(minimum_available_ram_gib, 3),
            "peak_process_rss_gib": round(process.memory_info().rss / 1024**3, 3),
            "peak_process_gpu_allocated_mib": round(
                torch.cuda.max_memory_allocated() / 1024**2, 3
            ),
            "per_process_memory_fraction": 0.20,
        },
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(args.report, report)
    print("ACT_POLICY_SERVER_RESULT " + json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
