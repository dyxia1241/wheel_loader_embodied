#!/usr/bin/env python3
"""Serve one trained V7 Wide-Yard Vision ACT / BC checkpoint on CPU over a local Unix socket.

Runs on CPU (zero VRAM) to avoid GPU contention with Isaac Lab RTX during closed-loop eval,
and enforces the strict zero-privileged observation contract:
ONLY 18-D onboard proprioception/odom + 240x320x3 uint8 cab-roof RGB.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import sys
import time

import numpy as np
import torch

ISAACLAB_DIR = Path(__file__).resolve().parents[1]
if str(ISAACLAB_DIR) not in sys.path:
    sys.path.insert(0, str(ISAACLAB_DIR))

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot_bridge.act_ipc import receive_message, send_message
from wide_yard_v7_act import (
    ACTION_DIM,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    STATE_DIM,
    actor_inputs,
    denormalize_actions,
    make_v7_policy_config,
    sha256_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-report", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--accept-timeout-s", type=float, default=300.0)
    return parser.parse_args()


def resolve_checkpoint_path(training_report: Path, recorded_checkpoint: str) -> Path:
    checkpoint = Path(recorded_checkpoint)
    if not checkpoint.exists():
        sibling = training_report.resolve().parent / checkpoint.name
        if sibling.exists():
            return sibling
    return checkpoint


def main() -> None:
    args = parse_args()
    training = json.loads(args.training_report.read_text())
    if not training.get("passed") or training.get("optimizer_steps", 0) < 1:
        raise ValueError("Serving requires a passed, trained V7 ACT/BC checkpoint.")
    checkpoint = resolve_checkpoint_path(args.training_report, training["checkpoint"])
    if sha256_file(checkpoint) != training["checkpoint_sha256"]:
        raise ValueError("Checkpoint SHA256 mismatch against training report.")

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["mode"] != training["mode"] or saved["plan_sha256"] != training["plan_sha256"]:
        raise ValueError("Checkpoint mode or plan hash differs from training report.")

    address = args.socket.resolve()
    if address.parent != Path("/tmp") or not address.name.startswith("wheel_loader_v7_act_"):
        raise ValueError("Use a /tmp/wheel_loader_v7_act_*.sock address.")
    address.unlink(missing_ok=True)

    torch.set_num_threads(max(1, int(args.threads)))
    policy = ACTPolicy(make_v7_policy_config(saved["policy"], "cpu", load_backbone=False)).eval()
    policy.load_state_dict(saved["state_dict"], strict=True)
    policy.reset()

    count = 0
    latencies_ms: list[float] = []
    shutdown = False
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(str(address))
        server.listen(1)
        server.settimeout(float(args.accept_timeout_s))
        print(
            f"V7_ACT_SERVER_READY {address} arm={saved.get('arm_label', 'unknown')} mode={saved['mode']}",
            flush=True,
        )
        connection, _ = server.accept()
        with connection:
            connection.settimeout(300.0)
            while True:
                try:
                    message = receive_message(connection)
                except EOFError:
                    break
                command = message.get("command")
                if command == "hello":
                    send_message(
                        connection,
                        {
                            "status": "ok",
                            "arm_label": saved.get("arm_label", "unknown"),
                            "checkpoint_sha256": training["checkpoint_sha256"],
                            "plan_sha256": saved["plan_sha256"],
                            "vision_contract_sha256": saved["vision_contract_sha256"],
                            "mode": saved["mode"],
                            "chunk_size": int(saved["policy"]["chunk_size"]),
                            "n_action_steps": int(saved["policy"]["n_action_steps"]),
                            "use_vae": bool(saved["policy"]["use_vae"]),
                            "state_dim": STATE_DIM,
                            "action_dim": ACTION_DIM,
                            "device": "cpu",
                            "privileged_features_accepted": False,
                        },
                    )
                elif command == "reset":
                    policy.reset()
                    send_message(connection, {"status": "ok"})
                elif command == "shutdown":
                    shutdown = True
                    send_message(connection, {"status": "ok"})
                    break
                elif command == "act":
                    if set(message) != {"command", "state", "rgb"}:
                        raise ValueError("V7 ACT server accepts ONLY 18-D onboard state and RGB.")
                    t0 = time.perf_counter()
                    state = np.asarray(message["state"], dtype=np.float32)
                    rgb = np.asarray(message["rgb"])
                    if state.shape != (STATE_DIM,) or rgb.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3) or rgb.dtype != np.uint8:
                        raise ValueError(f"Invalid V7 obs shapes: state={state.shape} rgb={rgb.shape} {rgb.dtype}.")
                    inputs = actor_inputs(state, rgb, saved["normalization"], saved["mode"], device="cpu")
                    with torch.inference_mode():
                        action = denormalize_actions(policy.select_action(inputs), saved["normalization"])[0]
                    if tuple(action.shape) != (ACTION_DIM,) or not bool(torch.isfinite(action).all()):
                        raise ValueError("V7 ACT policy produced non-finite or invalid action.")
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    count += 1
                    send_message(connection, {"status": "ok", "action": action.numpy(), "source": "trained_v7_act"})
                else:
                    raise ValueError(f"Unknown V7 ACT IPC command: {command!r}.")
    finally:
        server.close()
        address.unlink(missing_ok=True)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(
                {
                    "schema": "wheel_loader_wide_yard_v7_act_server_v1",
                    "passed": shutdown,
                    "arm_label": saved.get("arm_label", "unknown"),
                    "checkpoint_sha256": training["checkpoint_sha256"],
                    "mode": saved["mode"],
                    "requests": count,
                    "device": "cpu",
                    "privileged_features_received": False,
                    "latency_median_ms": round(float(np.median(latencies_ms)), 3) if latencies_ms else None,
                    "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 3) if latencies_ms else None,
                    "shutdown_requested": shutdown,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
