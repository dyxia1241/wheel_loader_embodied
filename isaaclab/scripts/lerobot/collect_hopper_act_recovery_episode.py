#!/usr/bin/env python3
"""Collect one ACT-to-expert hopper recovery episode into neutral staging."""

from __future__ import annotations

import argparse
import json
import math
import shutil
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
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--max-control-steps", type=int, default=1350)
parser.add_argument("--maximum-total-gpu-mib", type=int, default=18432)
parser.add_argument("--minimum-available-ram-gib", type=float, default=6.0)
parser.add_argument("--shield-soft-clearance-m", type=float, default=1.50)
parser.add_argument("--shield-stop-clearance-m", type=float, default=0.75)
parser.add_argument("--replace", action="store_true")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=True)
args_cli = parser.parse_args()
requested_headless = bool(args_cli.headless)
requested_enable_cameras = bool(args_cli.enable_cameras)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import psutil
import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ISAACLAB_ROOT = PROJECT_ROOT.parent / "IsaacLab"
sys.path.insert(0, str(PROJECT_ROOT / "isaaclab"))

from lerobot_bridge import (  # noqa: E402
    HOPPER_RECOVERY_STAGING_SCHEMA,
    HOPPER_TASK_PROMPT,
    HopperSafetyShieldConfig,
    apply_hopper_episode_randomization,
    apply_hopper_safety_shield,
    build_hopper_recovery_dataset_contract,
    extract_hopper_deployable_state,
    hopper_profile_contract,
    sha256_file,
    sha256_tree,
    validate_hopper_dataset_contract,
    validate_hopper_episode_randomization,
)
from lerobot_bridge.act_ipc import request  # noqa: E402
from lerobot_bridge.contract import canonical_json_sha256  # noqa: E402
from wheel_loader_task import HOPPER_VISION_TASK_ID  # noqa: E402
from wheel_loader_task.hopper_layout import (  # noqa: E402
    HOPPER_CHASSIS_CLEARANCE_M,
    HOPPER_SCHEMA,
)
from wheel_loader_task.hopper_vision_contract import (  # noqa: E402
    build_hopper_camera_contract,
    validate_hopper_camera_contract,
)
from wheel_loader_task.mobile_asset_paths import (  # noqa: E402
    asset_digest,
    require_preconverted_assets,
)
from wheel_loader_task.wheel_loader_hopper_vision_env_cfg import (  # noqa: E402
    WheelLoaderHopperVisionEnvCfg,
)
from wheel_loader_task.wheel_loader_mobile_scene_cfg import (  # noqa: E402
    PILE_CUBE_COUNT,
    PILE_CUBE_MASS_KG,
    PILE_CUBE_SIDE_M,
)


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def git_value(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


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


def prepare_output(root: Path) -> Path:
    resolved = root.resolve()
    data_root = (PROJECT_ROOT / "isaaclab" / "data").resolve()
    if not resolved.is_relative_to(data_root) or resolved == data_root:
        raise ValueError(f"Recovery output must be a child of {data_root}.")
    if resolved.exists():
        if not args_cli.replace:
            raise FileExistsError(f"Recovery output exists; pass --replace: {resolved}")
        shutil.rmtree(resolved)
    (resolved / "frames").mkdir(parents=True)
    return resolved


def build_task_contract(
    cfg: WheelLoaderHopperVisionEnvCfg,
    episode_spec: dict[str, Any],
    shield: HopperSafetyShieldConfig,
) -> dict[str, Any]:
    contract: dict[str, Any] = {
        "schema": "wheel_loader_hopper_recovery_task_contract_v1",
        "task_id": HOPPER_VISION_TASK_ID,
        "physics_dt": float(cfg.sim.dt),
        "decimation": int(cfg.decimation),
        "control_dt": float(cfg.sim.dt * cfg.decimation),
        "episode_length_s": float(cfg.episode_length_s),
        "action_dim": int(cfg.action_space),
        "action_order": [
            "wheel_velocity",
            "articulation_steering",
            "boom_position",
            "bucket_position",
        ],
        "actor_proprio_dim": int(cfg.actor_proprio_dim),
        "privileged_state_dim": int(cfg.state_observation_dim),
        "wheel_target_range": list(cfg.wheel_target_range),
        "steering_target_range": list(cfg.steering_target_range),
        "boom_target_range": list(cfg.boom_target_range),
        "bucket_target_range": list(cfg.bucket_target_range),
        "minimum_delivered_cubes": int(cfg.minimum_delivered_cubes),
        "delivery_hold_s": float(cfg.delivery_hold_s),
        "delivered_speed_max": float(cfg.delivered_speed_max),
        "delivered_center_height_max": float(cfg.delivered_center_height_max),
        "hopper_layout_schema": HOPPER_SCHEMA,
        "hopper_target_source": "episode_randomization",
        "randomization_profile": hopper_profile_contract(episode_spec["profile"]),
        "controller": {
            "policy": "act_geometry_formal_v2_until_shield_activation",
            "takeover_condition": "contained_count>=2_and_shield_active_at_15hz",
            "teacher": "state_feedback_expert_phase10_irreversible",
            "teacher_initial_phase": 10,
            "safety_shield": shield.as_dict(),
        },
        "payload": {
            "cube_count": PILE_CUBE_COUNT,
            "cube_side_m": PILE_CUBE_SIDE_M,
            "cube_mass_kg": PILE_CUBE_MASS_KG,
        },
        "asset_digest": asset_digest(),
    }
    contract["sha256"] = canonical_json_sha256(contract)
    return contract


def camera_metadata(extras: dict[str, Any]) -> dict[str, torch.Tensor]:
    metadata = extras.get("sensor_metadata", {}).get("policy_camera", {})
    expected = {
        "frame",
        "timestamp_s",
        "intrinsic_matrix",
        "position_w",
        "quaternion_xyzw_w",
    }
    if set(metadata) != expected:
        raise RuntimeError(f"Unexpected hopper camera metadata: {sorted(metadata)}")
    return metadata


def save_image(path: Path, rgb: torch.Tensor) -> tuple[float, float]:
    array = np.ascontiguousarray(rgb.detach().cpu().numpy())
    if array.shape != (240, 320, 3) or array.dtype != np.uint8:
        raise RuntimeError(f"Unexpected hopper RGB frame {array.shape}/{array.dtype}.")
    Image.fromarray(array, mode="RGB").save(path, format="PNG", compress_level=1)
    return float(array.mean()), float(array.std())


def capture_sample(
    *,
    index: int,
    observation: dict[str, Any],
    extras: dict[str, Any],
    action: np.ndarray,
    policy_action: np.ndarray,
    control_source: int,
    teacher_intervention: bool,
    shield_active: bool,
    shield_wheel_scale: float,
    task: Any,
    frames_dir: Path,
) -> dict[str, Any]:
    policy = observation.get("policy", {})
    actor_state = policy.get("state")
    rgb = policy.get("rgb")
    if actor_state is None or rgb is None:
        raise RuntimeError("V4 visual task did not return state plus RGB.")
    privileged = task._get_state_observation()[0].detach().cpu().to(torch.float32).numpy()
    deployable = extract_hopper_deployable_state(privileged).copy()
    actor = actor_state[0].detach().cpu().to(torch.float32).numpy()
    if actor.shape != deployable.shape or float(np.max(np.abs(actor - deployable))) > 1.0e-6:
        raise RuntimeError("V4 policy proprioception differs from deployable projection.")
    task._compute_hopper_state()
    task._compute_hopper_clearance()
    metadata = camera_metadata(extras)
    image_mean, image_std = save_image(
        frames_dir / f"frame_{index:06d}.png", rgb[0]
    )
    pose = torch.cat(
        (metadata["position_w"][0], metadata["quaternion_xyzw_w"][0]), dim=0
    )
    return {
        "observation_state": deployable.astype(np.float32, copy=False),
        "privileged_state": privileged.astype(np.float32, copy=False),
        "action": np.asarray(action, dtype=np.float32),
        "sim_timestamp_s": np.float32(metadata["timestamp_s"][0].item()),
        "camera_frame": np.int64(metadata["frame"][0].item()),
        "action_repeat": 0,
        "expert_phase": np.int64(task._expert_phase[0].item()),
        "camera_intrinsics": metadata["intrinsic_matrix"][0]
        .detach()
        .cpu()
        .to(torch.float32)
        .numpy()
        .reshape(-1),
        "camera_pose": pose.detach().cpu().to(torch.float32).numpy(),
        "contained_count": np.int64(task._contained_count[0].item()),
        "delivered_count": np.int64(task._delivered_count[0].item()),
        "hopper_clearance": np.float32(task._hopper_clearance[0].item()),
        "reward": 0.0,
        "done": False,
        "success": False,
        "control_source": np.int64(control_source),
        "policy_action": np.asarray(policy_action, dtype=np.float32),
        "teacher_intervention": np.bool_(teacher_intervention),
        "shield_active": np.bool_(shield_active),
        "shield_wheel_scale": np.float32(shield_wheel_scale),
        "image_mean": image_mean,
        "image_std": image_std,
    }


def samples_to_arrays(samples: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    dtypes = {
        "observation_state": np.float32,
        "privileged_state": np.float32,
        "action": np.float32,
        "sim_timestamp_s": np.float32,
        "camera_frame": np.int64,
        "action_repeat": np.int64,
        "expert_phase": np.int64,
        "camera_intrinsics": np.float32,
        "camera_pose": np.float32,
        "contained_count": np.int64,
        "delivered_count": np.int64,
        "hopper_clearance": np.float32,
        "reward": np.float32,
        "done": np.bool_,
        "success": np.bool_,
        "control_source": np.int64,
        "policy_action": np.float32,
        "teacher_intervention": np.bool_,
        "shield_active": np.bool_,
        "shield_wheel_scale": np.float32,
    }
    return {
        key: np.asarray([sample[key] for sample in samples], dtype=dtype)
        for key, dtype in dtypes.items()
    }


def main() -> None:
    if not 900 <= args_cli.max_control_steps <= 1350:
        raise ValueError("Recovery collection is limited to 900-1350 control steps.")
    episode_spec = json.loads(args_cli.episode_spec.read_text(encoding="utf-8"))
    validate_hopper_episode_randomization(episode_spec)
    output_dir = prepare_output(args_cli.output_dir)
    frames_dir = output_dir / "frames"

    cfg = WheelLoaderHopperVisionEnvCfg()
    apply_hopper_episode_randomization(cfg, episode_spec)
    cfg.seed = int(episode_spec["seed"])
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    cfg.compute_final_obs = True
    control_hz = 1.0 / (cfg.sim.dt * cfg.decimation)
    shield_config = HopperSafetyShieldConfig(
        soft_clearance_m=args_cli.shield_soft_clearance_m,
        stop_clearance_m=args_cli.shield_stop_clearance_m,
        physical_clearance_m=HOPPER_CHASSIS_CLEARANCE_M,
    )
    shield_config.validate()

    loader_usd, payload_usd = require_preconverted_assets()
    camera_contract = build_hopper_camera_contract(control_hz=control_hz)
    validate_hopper_camera_contract(camera_contract)
    task_contract = build_task_contract(cfg, episode_spec, shield_config)
    dataset_contract = build_hopper_recovery_dataset_contract(
        task_id=HOPPER_VISION_TASK_ID,
        task_contract_sha256=task_contract["sha256"],
        camera_contract=camera_contract,
        robot_usd_sha256=sha256_file(loader_usd),
        payload_usd_sha256=sha256_file(payload_usd),
    )
    dataset_contract_sha256 = validate_hopper_dataset_contract(dataset_contract)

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
    warmup_values = deployment_contract.get("warmup_action")
    if (
        not isinstance(warmup_control_steps, int)
        or not 0 <= warmup_control_steps < args_cli.max_control_steps
        or not isinstance(warmup_values, list)
        or len(warmup_values) != 4
    ):
        raise ValueError("ACT server returned an invalid warm-up contract.")
    warmup_action = np.asarray(warmup_values, dtype=np.float32)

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
    samples: list[dict[str, Any]] = []
    inference_ms: list[float] = []
    completed_steps = 0
    episode_return = 0.0
    teacher_intervention = False
    takeover_control_step: int | None = None
    takeover_sample: int | None = None
    final_metrics: dict[str, torch.Tensor] = {}
    termination_reason = "max_control_steps"

    def infer(observation: dict[str, Any]) -> np.ndarray:
        state = observation["policy"]["state"][0].detach().cpu().numpy().astype(np.float32)
        rgb = observation["policy"]["rgb"][0].detach().cpu().numpy().astype(np.uint8)
        response = request(connection, {"command": "act", "state": state, "rgb": rgb})
        action = np.asarray(response["action"], dtype=np.float32)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise RuntimeError("ACT server returned an invalid action.")
        inference_ms.append(float(response["latency_ms"]))
        return np.clip(action, -1.0, 1.0)

    def shield(action: np.ndarray, observation: dict[str, Any]) -> Any:
        task._compute_hopper_state()
        task._compute_hopper_clearance()
        state = observation["policy"]["state"][0].detach().cpu().numpy().astype(np.float32)
        root = (
            task.loader.data.root_pos_w.torch[0] - task.scene.env_origins[0]
        ).detach().cpu().numpy().astype(np.float32)
        return apply_hopper_safety_shield(
            action,
            clearance_m=float(task._hopper_clearance[0].item()),
            root_xy=root[:2],
            forward_xy=state[6:8],
            linear_velocity_xy=state[:2],
            hopper_center_xy=np.asarray(task._hopper_center_xy, dtype=np.float32),
            config=shield_config,
        )

    def choose_action(
        observation: dict[str, Any], policy_action: np.ndarray
    ) -> tuple[np.ndarray, int, bool, float]:
        nonlocal teacher_intervention, takeover_control_step, takeover_sample
        policy_result = shield(policy_action, observation)
        eligible = int(task._contained_count[0].item()) >= int(
            cfg.minimum_delivered_cubes
        )
        if not teacher_intervention and eligible and policy_result.active:
            teacher_intervention = True
            takeover_control_step = completed_steps
            takeover_sample = len(samples)
            task._expert_phase[:] = 10
            task._expert_phase_start_step[:] = task.episode_length_buf.long()
            task._expert_actions[:] = torch.from_numpy(policy_result.action).unsqueeze(0).to(
                task.device
            )
        if not teacher_intervention:
            source = 2 if policy_result.modified else 1
            return (
                policy_result.action,
                source,
                policy_result.active,
                policy_result.wheel_scale,
            )
        teacher_action = (
            task.state_feedback_expert_action()[0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        teacher_result = shield(teacher_action, observation)
        source = 4 if teacher_result.modified else 3
        return (
            teacher_result.action,
            source,
            teacher_result.active,
            teacher_result.wheel_scale,
        )

    def classify(
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        metrics: dict[str, torch.Tensor],
    ) -> str:
        if bool(metrics.get("success", torch.zeros(1, device=task.device))[0].item()):
            return "success"
        if bool(truncated[0].item()):
            return "timeout"
        if bool(
            metrics.get("hopper_safety_violation", torch.zeros(1, device=task.device))[
                0
            ].item()
        ):
            return "hopper_safety_violation"
        if bool(metrics.get("out_of_bounds", torch.zeros(1, device=task.device))[0].item()):
            return "out_of_bounds"
        return "terminated"

    try:
        observation, extras = env.reset(seed=int(episode_spec["seed"]))
        current_policy_action = warmup_action.copy()
        applied, source, shield_active, wheel_scale = choose_action(
            observation, current_policy_action
        )
        current = capture_sample(
            index=0,
            observation=observation,
            extras=extras,
            action=applied,
            policy_action=current_policy_action,
            control_source=0,
            teacher_intervention=False,
            shield_active=shield_active,
            shield_wheel_scale=wheel_scale,
            task=task,
            frames_dir=frames_dir,
        )
        held_action = torch.from_numpy(applied).unsqueeze(0).to(task.device)
        last_camera_frame = int(current["camera_frame"])
        server_reset = False

        with torch.inference_mode():
            for _ in range(args_cli.max_control_steps):
                monitor.check()
                observation, reward, terminated, truncated, extras = env.step(held_action)
                completed_steps += 1
                episode_return += float(reward[0].item())
                current["action_repeat"] += 1
                current["reward"] += float(reward[0].item())
                peak_rss = max(peak_rss, process.memory_info().rss)
                final_metrics = extras.get("task_metrics", final_metrics)
                if bool((terminated | truncated)[0].item()):
                    termination_reason = classify(terminated, truncated, final_metrics)
                    current["done"] = True
                    current["success"] = termination_reason == "success"
                    current["delivered_count"] = np.int64(
                        final_metrics.get("delivered_count", task._delivered_count)[0].item()
                    )
                    current["hopper_clearance"] = np.float32(
                        final_metrics.get("hopper_clearance", task._hopper_clearance)[0].item()
                    )
                    samples.append(current)
                    break

                metadata = camera_metadata(extras)
                camera_frame = int(metadata["frame"][0].item())
                if camera_frame == last_camera_frame:
                    continue
                if current["action_repeat"] != 2:
                    raise RuntimeError(
                        "Recovery camera did not update every two control steps: "
                        f"repeat={current['action_repeat']}."
                    )
                samples.append(current)
                if completed_steps < warmup_control_steps:
                    current_policy_action = warmup_action.copy()
                    applied, source, shield_active, wheel_scale = choose_action(
                        observation, current_policy_action
                    )
                    source = 0
                else:
                    if not server_reset:
                        request(connection, {"command": "reset"})
                        server_reset = True
                    current_policy_action = infer(observation)
                    applied, source, shield_active, wheel_scale = choose_action(
                        observation, current_policy_action
                    )
                current = capture_sample(
                    index=len(samples),
                    observation=observation,
                    extras=extras,
                    action=applied,
                    policy_action=current_policy_action,
                    control_source=source,
                    teacher_intervention=teacher_intervention,
                    shield_active=shield_active,
                    shield_wheel_scale=wheel_scale,
                    task=task,
                    frames_dir=frames_dir,
                )
                held_action = torch.from_numpy(applied).unsqueeze(0).to(task.device)
                last_camera_frame = camera_frame
            else:
                raise RuntimeError("Recovery episode exceeded the control-step budget.")
    finally:
        env.close()
        monitor.stop()
        try:
            request(connection, {"command": "shutdown"})
        finally:
            connection.close()

    monitor.check()
    success = termination_reason == "success"
    failure_reason = None
    if not teacher_intervention:
        failure_reason = "teacher_takeover_never_triggered"
    elif not success:
        failure_reason = f"recovery_{termination_reason}"
    if failure_reason is not None:
        report = {
            "schema": "wheel_loader_hopper_act_recovery_collection_v1",
            "status": "failed",
            "failure_reason": failure_reason,
            "episode_index": int(episode_spec["episode_index"]),
            "seed": int(episode_spec["seed"]),
            "control_steps": completed_steps,
            "samples": len(samples),
            "takeover_control_step": takeover_control_step,
            "takeover_sample": takeover_sample,
            "termination_reason": termination_reason,
            "max_contained_count": int(
                final_metrics.get("max_contained_count", torch.zeros(1))[0].item()
            ),
            "max_delivered_count": int(
                final_metrics.get("max_delivered_count", torch.zeros(1))[0].item()
            ),
            "minimum_hopper_clearance_m": float(
                final_metrics.get("minimum_hopper_clearance", torch.zeros(1))[0].item()
            ),
            "resources": monitor.report()
            | {"peak_isaac_process_rss_gib": round(peak_rss / 1024**3, 3)},
            "training_started": False,
        }
        write_json(args_cli.report, report)
        raise RuntimeError(f"Recovery smoke failed: {failure_reason}.")
    if takeover_sample is None or takeover_control_step is None:
        raise RuntimeError("Recovery success omitted takeover metadata.")
    if not samples or samples[-1]["action_repeat"] not in (1, 2):
        raise RuntimeError("Recovery terminal sample has an invalid action hold.")

    arrays = samples_to_arrays(samples)
    arrays_path = output_dir / "episode.npz"
    np.savez_compressed(arrays_path, **arrays)
    frames_sha256, frame_count, frame_bytes = sha256_tree(frames_dir)
    image_means = [sample["image_mean"] for sample in samples]
    image_stds = [sample["image_std"] for sample in samples]
    if min(image_stds) < 5.0 or not 2.0 < float(np.mean(image_means)) < 253.0:
        raise RuntimeError("Recovery RGB frames failed the visual-content gate.")

    source_files = (
        Path(__file__),
        PROJECT_ROOT / "isaaclab" / "lerobot_bridge" / "hopper_contract.py",
        PROJECT_ROOT / "isaaclab" / "lerobot_bridge" / "hopper_staging.py",
        PROJECT_ROOT / "isaaclab" / "lerobot_bridge" / "hopper_safety.py",
        PROJECT_ROOT / "isaaclab" / "wheel_loader_task" / "wheel_loader_hopper_env.py",
        PROJECT_ROOT
        / "isaaclab"
        / "wheel_loader_task"
        / "wheel_loader_hopper_vision_env.py",
    )
    elapsed = time.perf_counter() - started
    manifest = {
        "schema": HOPPER_RECOVERY_STAGING_SCHEMA,
        "status": "complete",
        "task_id": HOPPER_VISION_TASK_ID,
        "task_prompt": HOPPER_TASK_PROMPT,
        "policy": "act_geometry_formal_v2_then_expert_recovery_v1",
        "seed": int(episode_spec["seed"]),
        "episode_randomization": episode_spec,
        "headless": requested_headless,
        "cameras_enabled": requested_enable_cameras,
        "num_envs": 1,
        "camera_count": 1,
        "hopper_center_xy": [round(float(value), 6) for value in task._hopper_center_xy],
        "samples": len(samples),
        "control_steps": completed_steps,
        "simulated_seconds": round(completed_steps / control_hz, 6),
        "success": True,
        "termination_reason": termination_reason,
        "takeover_control_step": takeover_control_step,
        "takeover_sample": takeover_sample,
        "teacher_samples": int(arrays["teacher_intervention"].sum()),
        "policy_samples": int((~arrays["teacher_intervention"]).sum()),
        "max_contained_count": int(final_metrics["max_contained_count"][0].item()),
        "delivered_count": int(final_metrics["delivered_count"][0].item()),
        "minimum_hopper_clearance_m": round(
            float(final_metrics["minimum_hopper_clearance"][0].item()), 6
        ),
        "task_contract": task_contract,
        "task_contract_sha256": task_contract["sha256"],
        "dataset_contract": dataset_contract,
        "dataset_contract_sha256": dataset_contract_sha256,
        "artifacts": {
            "episode_npz": {
                "path": "episode.npz",
                "bytes": arrays_path.stat().st_size,
                "sha256": sha256_file(arrays_path),
            },
            "frames": {
                "path": "frames",
                "count": frame_count,
                "bytes": frame_bytes,
                "sha256": frames_sha256,
            },
        },
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in source_files
        },
        "runtime": {
            "project_git_commit": git_value(PROJECT_ROOT, "rev-parse", "HEAD"),
            "project_git_dirty": bool(git_value(PROJECT_ROOT, "status", "--short")),
            "isaaclab_git_commit": git_value(ISAACLAB_ROOT, "rev-parse", "HEAD"),
            "device": args_cli.device,
            "checkpoint_sha256": handshake["checkpoint_sha256"],
            "selected_step": handshake["selected_step"],
            "wall_seconds": round(elapsed, 3),
            "peak_process_rss_gib": round(peak_rss / 1024**3, 3),
            "peak_total_gpu_mib": monitor.report()["peak_total_gpu_mib"],
            "minimum_available_ram_gib": monitor.report()["minimum_available_ram_gib"],
            "inference_ms_mean": float(np.mean(inference_ms or [0.0])),
            "inference_ms_maximum": float(np.max(inference_ms or [0.0])),
            "image_mean_average": round(float(np.mean(image_means)), 3),
            "image_std_min": round(min(image_stds), 3),
        },
    }
    write_json(output_dir / "manifest.json", manifest)

    report = {
        "schema": "wheel_loader_hopper_act_recovery_collection_v1",
        "status": "passed",
        "staging_dir": str(output_dir),
        "manifest": str(output_dir / "manifest.json"),
        "episode_index": int(episode_spec["episode_index"]),
        "seed": int(episode_spec["seed"]),
        "control_steps": completed_steps,
        "samples": len(samples),
        "policy_samples": manifest["policy_samples"],
        "teacher_samples": manifest["teacher_samples"],
        "takeover_control_step": takeover_control_step,
        "takeover_sample": takeover_sample,
        "max_contained_count": manifest["max_contained_count"],
        "delivered_count": manifest["delivered_count"],
        "minimum_hopper_clearance_m": manifest["minimum_hopper_clearance_m"],
        "checkpoint_sha256": handshake["checkpoint_sha256"],
        "dataset_contract_sha256": dataset_contract_sha256,
        "resources": monitor.report()
        | {"peak_isaac_process_rss_gib": round(peak_rss / 1024**3, 3)},
        "training_started": False,
    }
    write_json(args_cli.report, report)
    print("HOPPER_ACT_RECOVERY_PASS " + json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
