#!/usr/bin/env python3
"""Run one resource-guarded ACT rollout in the headless V4 hopper task."""

from __future__ import annotations

import argparse
import json
import math
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--socket", type=Path, required=True)
parser.add_argument("--episode-spec", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--trace", type=Path)
parser.add_argument("--mode", choices=("normal", "zero_rgb"), default="normal")
parser.add_argument("--max-control-steps", type=int, default=1350)
parser.add_argument("--maximum-total-gpu-mib", type=int, default=18432)
parser.add_argument("--minimum-available-ram-gib", type=float, default=6.0)
parser.add_argument("--enable-hopper-safety-shield", action="store_true")
parser.add_argument("--shield-soft-clearance-m", type=float, default=1.50)
parser.add_argument("--shield-stop-clearance-m", type=float, default=0.75)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=True)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import psutil
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from lerobot_bridge import (  # noqa: E402
    HopperSafetyShieldConfig,
    apply_hopper_safety_shield,
    apply_hopper_episode_randomization,
    sha256_file,
    validate_hopper_episode_randomization,
)
from lerobot_bridge.act_ipc import request  # noqa: E402
from wheel_loader_task import HOPPER_VISION_TASK_ID  # noqa: E402
from wheel_loader_task.hopper_layout import HOPPER_CHASSIS_CLEARANCE_M  # noqa: E402
from wheel_loader_task.wheel_loader_hopper_vision_env_cfg import WheelLoaderHopperVisionEnvCfg  # noqa: E402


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


class ResourceMonitor:
    def __init__(self, maximum_gpu_mib: int, minimum_ram_gib: float) -> None:
        self.maximum_gpu_mib = maximum_gpu_mib
        self.minimum_ram_gib = minimum_ram_gib
        self.peak_gpu_mib = 0
        self.minimum_available_ram_gib = float("inf")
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
                gpu = gpu_used_mib()
                ram = psutil.virtual_memory().available / 1024**3
                self.peak_gpu_mib = max(self.peak_gpu_mib, gpu)
                self.minimum_available_ram_gib = min(self.minimum_available_ram_gib, ram)
                if gpu > self.maximum_gpu_mib:
                    self.violation = f"total GPU memory {gpu} MiB exceeded the gate"
                    return
                if ram < self.minimum_ram_gib:
                    self.violation = f"available RAM {ram:.3f} GiB fell below the gate"
                    return
            except Exception as error:  # pragma: no cover - runtime guard
                self.violation = repr(error)
                return

    def check(self) -> None:
        if self.violation is not None:
            raise RuntimeError(self.violation)

    def report(self) -> dict[str, Any]:
        return {
            "peak_total_gpu_mib": self.peak_gpu_mib,
            "minimum_available_ram_gib": (
                None
                if math.isinf(self.minimum_available_ram_gib)
                else round(self.minimum_available_ram_gib, 3)
            ),
            "violation": self.violation,
        }


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def metric(metrics: dict[str, torch.Tensor], name: str, default: float = 0.0) -> float:
    value = metrics.get(name)
    return default if value is None else float(value[0].item())


def main() -> None:
    if not 900 <= args_cli.max_control_steps <= 1350:
        raise ValueError("ACT deployment is limited to 900-1350 control steps.")
    episode_spec = json.loads(args_cli.episode_spec.read_text(encoding="utf-8"))
    validate_hopper_episode_randomization(episode_spec)
    cfg = WheelLoaderHopperVisionEnvCfg()
    apply_hopper_episode_randomization(cfg, episode_spec)
    cfg.seed = int(episode_spec["seed"])
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    cfg.compute_final_obs = True
    shield_config = HopperSafetyShieldConfig(
        soft_clearance_m=args_cli.shield_soft_clearance_m,
        stop_clearance_m=args_cli.shield_stop_clearance_m,
        physical_clearance_m=HOPPER_CHASSIS_CLEARANCE_M,
    )
    shield_config.validate()

    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.settimeout(30.0)
    connection.connect(str(args_cli.socket.resolve()))
    handshake = request(connection, {"command": "hello"})
    expected = {"state_dim": 23, "action_dim": 4, "image_shape_hwc": [240, 320, 3]}
    for key, value in expected.items():
        if handshake.get(key) != value:
            raise ValueError(f"ACT server contract mismatch for {key}.")
    deployment_contract = handshake.get("deployment_contract", {})
    warmup_control_steps = deployment_contract.get("warmup_control_steps")
    warmup_action_values = deployment_contract.get("warmup_action")
    if (
        not isinstance(warmup_control_steps, int)
        or not 0 <= warmup_control_steps < args_cli.max_control_steps
        or not isinstance(warmup_action_values, list)
        or len(warmup_action_values) != 4
        or deployment_contract.get("policy_start_frame", 0)
        * deployment_contract.get("control_steps_per_sample", 0)
        != warmup_control_steps
    ):
        raise ValueError("ACT server returned an invalid deployment warm-up contract.")
    warmup_action_array = np.asarray(warmup_action_values, dtype=np.float32)
    if not np.isfinite(warmup_action_array).all() or np.any(
        np.abs(warmup_action_array) > 1.0
    ):
        raise ValueError("ACT deployment warm-up action is outside [-1, 1].")

    monitor = ResourceMonitor(
        args_cli.maximum_total_gpu_mib, args_cli.minimum_available_ram_gib
    )
    monitor.start()
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    started = time.perf_counter()
    env = gym.make(HOPPER_VISION_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = True
    inference_ms: list[float] = []
    action_deltas: list[float] = []
    clipped_actions = 0
    server_clipped_actions = 0
    previous_action: np.ndarray | None = None
    trace_records: list[dict[str, Any]] = []
    safety_trace_records: list[dict[str, Any]] = []
    final_metrics: dict[str, torch.Tensor] = {}
    termination_reason = "max_control_steps"
    completed_steps = 0
    episode_return = 0.0

    def classify_termination(
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        metrics: dict[str, torch.Tensor],
    ) -> str:
        if bool(metrics.get("success", torch.zeros(1, device=task.device))[0].item()):
            return "success"
        if bool(truncated[0].item()):
            return "timeout"
        if bool(
            metrics.get("hopper_safety_violation", torch.zeros(1, device=task.device))[0].item()
        ):
            return "hopper_safety_violation"
        if bool(metrics.get("out_of_bounds", torch.zeros(1, device=task.device))[0].item()):
            return "out_of_bounds"
        return "terminated"

    def infer(observation: dict[str, Any]) -> torch.Tensor:
        nonlocal clipped_actions, previous_action, server_clipped_actions
        state = observation["policy"]["state"][0].detach().cpu().numpy().astype(np.float32)
        rgb = observation["policy"]["rgb"][0].detach().cpu().numpy().astype(np.uint8)
        if args_cli.mode == "zero_rgb":
            rgb = np.zeros_like(rgb)
        response = request(connection, {"command": "act", "state": state, "rgb": rgb})
        raw_action = np.asarray(response["raw_action"], dtype=np.float32)
        action = np.asarray(response["action"], dtype=np.float32)
        if (
            raw_action.shape != (4,)
            or action.shape != (4,)
            or not np.isfinite(raw_action).all()
            or not np.isfinite(action).all()
        ):
            raise RuntimeError("ACT server returned an invalid action.")
        server_clipped_actions += int(bool(response["server_clipped"]))
        bounded = np.clip(action, -1.0, 1.0)
        clipped_actions += int(not np.array_equal(action, bounded))
        inference_ms.append(float(response["latency_ms"]))
        if previous_action is not None:
            action_deltas.append(float(np.linalg.norm(bounded - previous_action)))
        previous_action = bounded.copy()
        root_local = (
            task.loader.data.root_pos_w.torch[0] - task.scene.env_origins[0]
        ).detach().cpu().numpy().astype(np.float32)
        trace_records.append(
            {
                "control_step": completed_steps,
                "sim_time_s": completed_steps * float(task.step_dt),
                "camera_frame": int(task.policy_camera.frame.torch[0].item()),
                "state": state.copy(),
                "raw_action": raw_action.copy(),
                "action": bounded.copy(),
                "root_position_local": root_local,
                "root_heading_rad": float(np.arctan2(state[7], state[6])),
                "contained_count": int(task._contained_count[0].item()),
                "lifted_contained_count": int(task._lifted_contained_count[0].item()),
                "pickup_zone_count": int(task._pickup_count[0].item()),
                "feed_zone_count": int(task._feed_count[0].item()),
                "delivered_count": int(task._delivered_count[0].item()),
                "image_mean": float(rgb.mean()),
                "image_std": float(rgb.std()),
                "inference_ms": float(response["latency_ms"]),
                "server_clipped": bool(response["server_clipped"]),
            }
        )
        return torch.from_numpy(bounded).unsqueeze(0).to(task.device)

    def shield_action(
        command: torch.Tensor,
        observation: dict[str, Any],
        source: str,
    ) -> torch.Tensor:
        if not args_cli.enable_hopper_safety_shield:
            return command
        task._compute_hopper_clearance()
        state = observation["policy"]["state"][0].detach().cpu().numpy().astype(np.float32)
        root_local = (
            task.loader.data.root_pos_w.torch[0] - task.scene.env_origins[0]
        ).detach().cpu().numpy().astype(np.float32)
        policy_action = command[0].detach().cpu().numpy().astype(np.float32)
        result = apply_hopper_safety_shield(
            policy_action,
            clearance_m=float(task._hopper_clearance[0].item()),
            root_xy=root_local[:2],
            forward_xy=state[6:8],
            linear_velocity_xy=state[:2],
            hopper_center_xy=np.asarray(task._hopper_center_xy, dtype=np.float32),
            config=shield_config,
        )
        safety_trace_records.append(
            {
                "control_step": completed_steps,
                "source": source,
                "clearance_m": float(task._hopper_clearance[0].item()),
                "root_position_local": root_local,
                "policy_action": policy_action,
                "applied_action": result.action.copy(),
                "active": result.active,
                "modified": result.modified,
                "wheel_scale": result.wheel_scale,
                "command_approach_alignment": result.command_approach_alignment,
                "velocity_toward_hopper_mps": result.velocity_toward_hopper_mps,
                "reason": result.reason,
            }
        )
        return torch.from_numpy(result.action).unsqueeze(0).to(task.device)

    try:
        observation, extras = env.reset(seed=int(episode_spec["seed"]))
        warmup_action = torch.from_numpy(warmup_action_array).unsqueeze(0).to(task.device)
        policy_ready = True
        with torch.inference_mode():
            for _ in range(warmup_control_steps):
                monitor.check()
                applied_action = shield_action(warmup_action, observation, "warmup")
                observation, reward, terminated, truncated, extras = env.step(applied_action)
                completed_steps += 1
                episode_return += float(reward[0].item())
                peak_rss = max(peak_rss, process.memory_info().rss)
                final_metrics = extras.get("task_metrics", final_metrics)
                if bool((terminated | truncated)[0].item()):
                    termination_reason = classify_termination(
                        terminated, truncated, final_metrics
                    )
                    policy_ready = False
                    break
            if policy_ready:
                request(connection, {"command": "reset"})
                held_action = infer(observation)
                last_camera_frame = int(
                    extras["sensor_metadata"]["policy_camera"]["frame"][0].item()
                )
            for _ in range(args_cli.max_control_steps - completed_steps):
                if not policy_ready:
                    break
                monitor.check()
                applied_action = shield_action(held_action, observation, "policy")
                observation, reward, terminated, truncated, extras = env.step(applied_action)
                completed_steps += 1
                episode_return += float(reward[0].item())
                peak_rss = max(peak_rss, process.memory_info().rss)
                final_metrics = extras.get("task_metrics", final_metrics)
                if bool((terminated | truncated)[0].item()):
                    termination_reason = classify_termination(
                        terminated, truncated, final_metrics
                    )
                    break
                camera_frame = int(
                    extras["sensor_metadata"]["policy_camera"]["frame"][0].item()
                )
                if camera_frame != last_camera_frame:
                    held_action = infer(observation)
                    last_camera_frame = camera_frame
    finally:
        env.close()
        monitor.stop()
        try:
            request(connection, {"command": "shutdown"})
        finally:
            connection.close()

    monitor.check()
    if not trace_records:
        raise RuntimeError("ACT deployment produced no policy-query trace.")
    trace_path = (
        args_cli.trace
        if args_cli.trace is not None
        else args_cli.report.with_name(args_cli.report.stem + "_trace.npz")
    ).resolve()
    if trace_path.exists():
        raise FileExistsError(f"Refusing to replace ACT deployment trace: {trace_path}")
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_keys = tuple(trace_records[0])
    if any(tuple(record) != trace_keys for record in trace_records):
        raise RuntimeError("ACT deployment trace records have inconsistent fields.")
    np.savez_compressed(
        trace_path,
        **{
            key: np.asarray([record[key] for record in trace_records])
            for key in trace_keys
        },
    )
    safety_trace = None
    if args_cli.enable_hopper_safety_shield:
        if len(safety_trace_records) != completed_steps:
            raise RuntimeError("Hopper safety trace does not cover every control step.")
        safety_trace_path = args_cli.report.with_name(
            args_cli.report.stem + "_safety_trace.npz"
        ).resolve()
        if safety_trace_path.exists():
            raise FileExistsError(
                f"Refusing to replace hopper safety trace: {safety_trace_path}"
            )
        safety_keys = tuple(safety_trace_records[0])
        np.savez_compressed(
            safety_trace_path,
            **{
                key: np.asarray([record[key] for record in safety_trace_records])
                for key in safety_keys
            },
        )
        safety_trace = {
            "schema": "wheel_loader_hopper_safety_trace_v1",
            "path": str(safety_trace_path),
            "sha256": sha256_file(safety_trace_path),
            "control_steps": len(safety_trace_records),
            "fields": list(safety_keys),
        }
    modified_safety_steps = [
        record for record in safety_trace_records if record["modified"]
    ]
    success = termination_reason == "success"
    report = {
        "schema": "wheel_loader_hopper_act_deployment_v1",
        "status": "passed",
        "rollout_outcome": "success" if success else "task_failed",
        "task_success": success,
        "termination_reason": termination_reason,
        "mode": args_cli.mode,
        "episode_index": int(episode_spec["episode_index"]),
        "split": episode_spec["split"],
        "seed": int(episode_spec["seed"]),
        "randomization_sha256": episode_spec["sha256"],
        "checkpoint_sha256": handshake["checkpoint_sha256"],
        "selected_step": handshake["selected_step"],
        "control_steps": completed_steps,
        "deployment_contract": deployment_contract,
        "warmup_control_steps_completed": min(completed_steps, warmup_control_steps),
        "policy_queries": len(inference_ms),
        "return": round(episode_return, 6),
        "max_delivered_count": int(metric(final_metrics, "max_delivered_count")),
        "max_contained_count": int(metric(final_metrics, "max_contained_count")),
        "minimum_hopper_clearance_m": round(
            metric(final_metrics, "minimum_hopper_clearance", 100.0), 6
        ),
        "hopper_safety_violation": bool(metric(final_metrics, "hopper_safety_violation")),
        "action_safety": {
            "client_clipped_actions": clipped_actions,
            "server_clipped_actions": server_clipped_actions,
            "mean_action_delta_l2": float(np.mean(action_deltas or [0.0])),
            "maximum_action_delta_l2": float(np.max(action_deltas or [0.0])),
        },
        "hopper_safety_shield": {
            "enabled": args_cli.enable_hopper_safety_shield,
            "config": shield_config.as_dict(),
            "active_control_steps": sum(
                int(record["active"]) for record in safety_trace_records
            ),
            "modified_control_steps": len(modified_safety_steps),
            "first_modified_control_step": (
                int(modified_safety_steps[0]["control_step"])
                if modified_safety_steps
                else None
            ),
            "last_modified_control_step": (
                int(modified_safety_steps[-1]["control_step"])
                if modified_safety_steps
                else None
            ),
            "minimum_observed_clearance_m": (
                float(min(record["clearance_m"] for record in safety_trace_records))
                if safety_trace_records
                else None
            ),
            "trace": safety_trace,
        },
        "trace": {
            "schema": "wheel_loader_hopper_act_rollout_trace_v1",
            "path": str(trace_path),
            "sha256": sha256_file(trace_path),
            "samples": len(trace_records),
            "fields": list(trace_keys),
        },
        "inference_ms": {
            "mean": float(np.mean(inference_ms or [0.0])),
            "maximum": float(np.max(inference_ms or [0.0])),
        },
        "resources": monitor.report()
        | {"peak_isaac_process_rss_gib": round(peak_rss / 1024**3, 3)},
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(args_cli.report, report)
    print("ACT_DEPLOYMENT_RESULT " + json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
