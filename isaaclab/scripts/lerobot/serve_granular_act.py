#!/usr/bin/env python3
"""Serve one trained granular ACT on CPU through a local Unix socket."""

import argparse
import json
from pathlib import Path
import socket
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))
from granular_act import actor_inputs, denormalize_actions, make_policy_config
from lerobot_bridge.act_ipc import receive_message, send_message
from lerobot_bridge.staging import sha256_file
from lerobot.policies.act.modeling_act import ACTPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-report", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    training = json.loads(args.training_report.read_text())
    if not training.get("passed") or training.get("optimizer_steps", 0) < 1:
        raise ValueError("Deployment requires an actually trained and verified ACT checkpoint.")
    checkpoint = Path(training["checkpoint"])
    if sha256_file(checkpoint) != training["checkpoint_sha256"]:
        raise ValueError("Trained checkpoint changed after its report.")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["mode"] != training["mode"] or saved["plan_sha256"] != training["plan_sha256"]:
        raise ValueError("Checkpoint mode or training plan differs from its report.")
    address = args.socket.resolve()
    if address.parent != Path("/tmp") or not address.name.startswith("wheel_loader_granular_act_") or address.exists():
        raise ValueError("Use a fresh /tmp/wheel_loader_granular_act_*.sock address.")
    torch.set_num_threads(2)
    policy = ACTPolicy(make_policy_config(saved["policy"], "cpu", load_backbone=False)).eval()
    policy.load_state_dict(saved["state_dict"], strict=True)
    policy.reset()
    count, latencies = 0, []
    shutdown = False
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(str(address))
        server.listen(1)
        server.settimeout(120)
        print(f"GRANULAR_ACT_SERVER_READY {address}", flush=True)
        connection, _ = server.accept()
        with connection:
            connection.settimeout(60)
            while True:
                try:
                    message = receive_message(connection)
                except EOFError:
                    break
                command = message.get("command")
                if command == "hello":
                    send_message(connection, {"status": "ok", "checkpoint_sha256": training["checkpoint_sha256"],
                        "plan_sha256": saved["plan_sha256"], "mode": saved["mode"],
                        "state_dim": 23, "action_dim": 4, "fps": 30, "device": "cpu"})
                elif command == "reset":
                    policy.reset()
                    send_message(connection, {"status": "ok"})
                elif command == "shutdown":
                    shutdown = True
                    send_message(connection, {"status": "ok"})
                    break
                elif command == "act":
                    if set(message) != {"command", "state", "rgb"}:
                        raise ValueError("The actor interface accepts only robot state and RGB.")
                    began = time.perf_counter()
                    state = np.asarray(message["state"], dtype=np.float32)
                    image = np.asarray(message["rgb"])
                    if state.shape != (23,) or image.shape != (240, 320, 3) or image.dtype != np.uint8:
                        raise ValueError("Invalid live robot/camera observation.")
                    inputs = actor_inputs(state, image, saved["normalization"], saved["mode"])
                    with torch.inference_mode():
                        action = denormalize_actions(policy.select_action(inputs), saved["normalization"])[0]
                    if tuple(action.shape) != (4,) or not bool(torch.isfinite(action).all()):
                        raise ValueError("ACT generated an invalid action.")
                    latencies.append((time.perf_counter() - began) * 1000)
                    count += 1
                    send_message(connection, {"status": "ok", "action": action.numpy(), "source": "trained_act"})
                else:
                    raise ValueError("Unknown local policy command.")
    finally:
        server.close()
        address.unlink(missing_ok=True)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({
            "schema": "wheel_loader_granular_act_cpu_server_v1", "passed": shutdown,
            "checkpoint_sha256": training["checkpoint_sha256"], "mode": saved["mode"], "requests": count,
            "device": "cpu", "actor_state_dim": 23, "action_dim": 4, "privileged_features_received": False,
            "latency_median_ms": float(np.median(latencies)) if latencies else None,
            "latency_p95_ms": float(np.percentile(latencies, 95)) if latencies else None,
            "shutdown_requested": shutdown, "training_started": False,
        }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
