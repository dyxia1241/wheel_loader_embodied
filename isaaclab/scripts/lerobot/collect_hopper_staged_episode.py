#!/usr/bin/env python3
"""Collect one successful V4.1 RGB hopper episode into neutral staging."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max-control-steps", type=int, default=1350)
parser.add_argument("--episode-spec", type=Path)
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
    HOPPER_STAGING_SCHEMA,
    HOPPER_TASK_PROMPT,
    apply_hopper_episode_randomization,
    build_hopper_dataset_contract,
    extract_hopper_deployable_state,
    hopper_profile_contract,
    sha256_file,
    sha256_tree,
    validate_hopper_episode_randomization,
    validate_hopper_dataset_contract,
)
from lerobot_bridge.contract import canonical_json_sha256  # noqa: E402
from wheel_loader_task import HOPPER_VISION_TASK_ID  # noqa: E402
from wheel_loader_task.hopper_layout import HOPPER_SCHEMA  # noqa: E402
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


def git_value(*arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def prepare_output(root: Path) -> Path:
    resolved = root.resolve()
    data_root = (PROJECT_ROOT / "isaaclab" / "data").resolve()
    if not resolved.is_relative_to(data_root) or resolved == data_root:
        raise ValueError(f"Staging output must be a child of {data_root}.")
    if resolved.exists():
        if not args_cli.replace:
            raise FileExistsError(f"Staging output exists; pass --replace: {resolved}")
        shutil.rmtree(resolved)
    (resolved / "frames").mkdir(parents=True)
    return resolved


def load_episode_spec(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Hopper episode specification must be a JSON object.")
    validate_hopper_episode_randomization(value)
    if int(value["seed"]) != args_cli.seed:
        raise ValueError(
            f"Hopper spec seed {value['seed']} differs from --seed {args_cli.seed}."
        )
    return value


def build_task_contract(
    cfg: WheelLoaderHopperVisionEnvCfg,
    episode_spec: dict[str, Any] | None,
) -> dict[str, Any]:
    contract: dict[str, Any] = {
        "schema": "wheel_loader_hopper_task_contract_v4_2",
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
        "hopper_target_source": "episode_randomization_or_nominal_center",
        "expert": {
            "policy": "state_feedback_expert_target_hopper_v4_2_15hz_hold",
            "action_delta_limits": list(cfg.expert_action_delta_limits),
            "motion_scale": float(cfg.expert_motion_scale),
        },
        "payload": {
            "cube_count": PILE_CUBE_COUNT,
            "cube_side_m": PILE_CUBE_SIDE_M,
            "cube_mass_kg": PILE_CUBE_MASS_KG,
        },
        "asset_digest": asset_digest(),
    }
    if episode_spec is not None:
        contract["randomization_profile"] = hopper_profile_contract(
            episode_spec["profile"]
        )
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
    action: torch.Tensor,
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
        raise RuntimeError("V4 policy proprioception differs from the deployable projection.")
    task._compute_hopper_state()
    task._compute_hopper_clearance()
    metadata = camera_metadata(extras)
    frame_path = frames_dir / f"frame_{index:06d}.png"
    image_mean, image_std = save_image(frame_path, rgb[0])
    pose = torch.cat(
        (metadata["position_w"][0], metadata["quaternion_xyzw_w"][0]), dim=0
    )
    return {
        "observation_state": deployable.astype(np.float32, copy=False),
        "privileged_state": privileged.astype(np.float32, copy=False),
        "action": action[0].detach().cpu().to(torch.float32).numpy(),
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
    }
    return {
        key: np.asarray([sample[key] for sample in samples], dtype=dtype)
        for key, dtype in dtypes.items()
    }


def main() -> None:
    if args_cli.seed < 0:
        raise ValueError("--seed must be non-negative.")
    if not 900 <= args_cli.max_control_steps <= 1350:
        raise ValueError("--max-control-steps must be between 900 and 1350.")
    output_dir = prepare_output(args_cli.output_dir)
    frames_dir = output_dir / "frames"

    loader_usd, payload_usd = require_preconverted_assets()
    cfg = WheelLoaderHopperVisionEnvCfg()
    episode_spec = load_episode_spec(args_cli.episode_spec)
    if episode_spec is not None:
        apply_hopper_episode_randomization(cfg, episode_spec)
    cfg.seed = args_cli.seed
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    cfg.compute_final_obs = True
    control_hz = 1.0 / (cfg.sim.dt * cfg.decimation)
    camera_contract = build_hopper_camera_contract(control_hz=control_hz)
    validate_hopper_camera_contract(camera_contract)
    task_contract = build_task_contract(cfg, episode_spec)
    dataset_contract = build_hopper_dataset_contract(
        task_id=HOPPER_VISION_TASK_ID,
        task_contract_sha256=task_contract["sha256"],
        camera_contract=camera_contract,
        robot_usd_sha256=sha256_file(loader_usd),
        payload_usd_sha256=sha256_file(payload_usd),
    )
    dataset_contract_sha256 = validate_hopper_dataset_contract(dataset_contract)

    env = gym.make(HOPPER_VISION_TASK_ID, cfg=cfg)
    task = env.unwrapped
    task.render_enabled = True
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    started = time.perf_counter()
    samples: list[dict[str, Any]] = []
    completed_steps = 0
    final_metrics: dict[str, torch.Tensor] | None = None

    try:
        observation, extras = env.reset(seed=args_cli.seed)
        with torch.inference_mode():
            held_action = task.state_feedback_expert_action()
            current = capture_sample(
                index=0,
                observation=observation,
                extras=extras,
                action=held_action,
                task=task,
                frames_dir=frames_dir,
            )
            last_camera_frame = int(current["camera_frame"])

            for _ in range(args_cli.max_control_steps):
                next_observation, reward, terminated, truncated, extras = env.step(held_action)
                completed_steps += 1
                current["action_repeat"] += 1
                current["reward"] += float(reward[0].item())
                peak_rss = max(peak_rss, process.memory_info().rss)
                done = bool((terminated | truncated)[0].item())
                if done:
                    final_metrics = extras.get("task_metrics")
                    if final_metrics is None:
                        raise RuntimeError("Terminal V4 transition omitted task metrics.")
                    current["done"] = True
                    current["success"] = bool(final_metrics["success"][0].item())
                    current["delivered_count"] = np.int64(
                        final_metrics["delivered_count"][0].item()
                    )
                    current["hopper_clearance"] = np.float32(
                        final_metrics["hopper_clearance"][0].item()
                    )
                    samples.append(current)
                    break

                metadata = camera_metadata(extras)
                next_camera_frame = int(metadata["frame"][0].item())
                if next_camera_frame != last_camera_frame:
                    if current["action_repeat"] != 2:
                        raise RuntimeError(
                            "V4 policy camera did not update every two control steps: "
                            f"repeat={current['action_repeat']}."
                        )
                    samples.append(current)
                    observation = next_observation
                    held_action = task.state_feedback_expert_action()
                    current = capture_sample(
                        index=len(samples),
                        observation=observation,
                        extras=extras,
                        action=held_action,
                        task=task,
                        frames_dir=frames_dir,
                    )
                    last_camera_frame = next_camera_frame
            else:
                raise RuntimeError("V4 expert exceeded the bounded control-step budget.")
    finally:
        env.close()

    if final_metrics is None or not bool(final_metrics["success"][0].item()):
        failure_metrics = final_metrics or {}
        phase_samples = [int(sample["expert_phase"]) for sample in samples]
        failure_report = {
            "schema": "wheel_loader_hopper_lerobot_collection_v2",
            "status": "failed",
            "failure_reason": "held_action_expert_did_not_succeed",
            "seed": args_cli.seed,
            "episode_index": (
                None if episode_spec is None else int(episode_spec["episode_index"])
            ),
            "randomization_sha256": (
                None if episode_spec is None else episode_spec["sha256"]
            ),
            "hopper_center_xy": [
                round(float(value), 6) for value in task._hopper_center_xy
            ],
            "control_steps": completed_steps,
            "expert_phase": int(task._expert_phase[0].item()),
            "phase_first_samples": {
                str(phase): phase_samples.index(phase)
                for phase in sorted(set(phase_samples))
            },
            "phase_sample_counts": {
                str(phase): phase_samples.count(phase)
                for phase in sorted(set(phase_samples))
            },
            "final_recorded_phase": phase_samples[-1] if phase_samples else None,
            "metric_keys": sorted(failure_metrics),
            "contained_count": int(task._contained_count[0].item()),
            "delivered_count": int(
                failure_metrics.get(
                    "delivered_count", torch.zeros(1, device=task.device)
                )[0].item()
            ),
            "max_delivered_count": int(
                failure_metrics.get(
                    "max_delivered_count", torch.zeros(1, device=task.device)
                )[0].item()
            ),
            "ever_entered_hopper_count": int(
                failure_metrics.get(
                    "ever_entered_hopper_count", torch.zeros(1, device=task.device)
                )[0].item()
            ),
            "minimum_hopper_clearance_m": round(
                float(
                    failure_metrics.get(
                        "minimum_hopper_clearance",
                        torch.zeros(1, device=task.device),
                    )[0].item()
                ),
                6,
            ),
            "training_started": False,
        }
        write_json(args_cli.report, failure_report)
        raise RuntimeError("The 15 Hz held-action V4 expert did not succeed.")
    if not samples or samples[-1]["action_repeat"] not in (1, 2):
        raise RuntimeError("Terminal V4 sample has an invalid action-hold length.")
    if bool(final_metrics["hopper_safety_violation"][0].item()):
        raise RuntimeError("V4 expert crossed the hopper safety envelope.")

    arrays = samples_to_arrays(samples)
    arrays_path = output_dir / "episode.npz"
    np.savez_compressed(arrays_path, **arrays)
    frames_sha256, frame_count, frame_bytes = sha256_tree(frames_dir)
    source_files = (
        Path(__file__),
        PROJECT_ROOT / "isaaclab" / "lerobot_bridge" / "hopper_contract.py",
        PROJECT_ROOT / "isaaclab" / "lerobot_bridge" / "hopper_staging.py",
        PROJECT_ROOT / "isaaclab" / "lerobot_bridge" / "hopper_randomization.py",
        PROJECT_ROOT / "isaaclab" / "wheel_loader_task" / "hopper_vision_contract.py",
        PROJECT_ROOT / "isaaclab" / "wheel_loader_task" / "hopper_layout.py",
        PROJECT_ROOT / "isaaclab" / "wheel_loader_task" / "wheel_loader_hopper_env.py",
        PROJECT_ROOT / "isaaclab" / "wheel_loader_task" / "wheel_loader_hopper_env_cfg.py",
        PROJECT_ROOT / "isaaclab" / "wheel_loader_task" / "wheel_loader_hopper_scene_cfg.py",
        PROJECT_ROOT / "isaaclab" / "wheel_loader_task" / "wheel_loader_hopper_vision_env.py",
        PROJECT_ROOT / "isaaclab" / "wheel_loader_task" / "wheel_loader_hopper_vision_env_cfg.py",
    )
    image_means = [sample["image_mean"] for sample in samples]
    image_stds = [sample["image_std"] for sample in samples]
    if min(image_stds) < 5.0 or not 2.0 < float(np.mean(image_means)) < 253.0:
        raise RuntimeError("Collected V4 RGB frames failed the visual-content gate.")
    phase_first_samples: dict[str, int] = {}
    for index, phase in enumerate(arrays["expert_phase"]):
        phase_first_samples.setdefault(str(int(phase)), index)

    elapsed = time.perf_counter() - started
    manifest = {
        "schema": HOPPER_STAGING_SCHEMA,
        "status": "complete",
        "task_id": HOPPER_VISION_TASK_ID,
        "task_prompt": HOPPER_TASK_PROMPT,
        "policy": "state_feedback_expert_target_hopper_v4_2_15hz_hold",
        "seed": args_cli.seed,
        "episode_randomization": episode_spec,
        "headless": requested_headless,
        "cameras_enabled": requested_enable_cameras,
        "num_envs": 1,
        "camera_count": 1,
        "hopper_center_xy": [
            round(float(value), 6) for value in task._hopper_center_xy
        ],
        "samples": len(samples),
        "control_steps": completed_steps,
        "simulated_seconds": round(completed_steps / control_hz, 6),
        "success": True,
        "termination_reason": "success",
        "max_contained_count": int(final_metrics["max_contained_count"][0].item()),
        "delivered_count": int(final_metrics["delivered_count"][0].item()),
        "minimum_hopper_clearance_m": round(
            float(final_metrics["minimum_hopper_clearance"][0].item()), 6
        ),
        "phase_first_samples": phase_first_samples,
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
            "project_git_commit": git_value("rev-parse", "HEAD"),
            "project_git_dirty": bool(git_value("status", "--short")),
            "isaaclab_git_commit": subprocess.run(
                ["git", "-C", str(ISAACLAB_ROOT), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip(),
            "device": args_cli.device,
            "wall_seconds": round(elapsed, 3),
            "peak_process_rss_gib": round(peak_rss / (1024**3), 3),
            "image_mean_average": round(float(np.mean(image_means)), 3),
            "image_std_min": round(min(image_stds), 3),
        },
    }
    write_json(output_dir / "manifest.json", manifest)
    report = {
        "schema": "wheel_loader_hopper_lerobot_collection_v2",
        "status": "passed",
        "staging_dir": str(output_dir),
        "manifest": str(output_dir / "manifest.json"),
        "dataset_contract_sha256": dataset_contract_sha256,
        "seed": args_cli.seed,
        "episode_index": (
            None if episode_spec is None else int(episode_spec["episode_index"])
        ),
        "randomization_sha256": (
            None if episode_spec is None else episode_spec["sha256"]
        ),
        "hopper_center_xy": manifest["hopper_center_xy"],
        "samples": len(samples),
        "control_steps": completed_steps,
        "delivered_count": manifest["delivered_count"],
        "minimum_hopper_clearance_m": manifest["minimum_hopper_clearance_m"],
        "success": True,
        "wall_seconds": round(elapsed, 3),
        "peak_process_rss_gib": round(peak_rss / (1024**3), 3),
        "training_started": False,
    }
    write_json(args_cli.report, report)
    print("HOPPER_LEROBOT_STAGING_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
