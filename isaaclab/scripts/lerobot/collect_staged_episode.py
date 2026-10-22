#!/usr/bin/env python3
"""Collect one successful RGB expert episode into a simulator-neutral staging directory."""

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
parser.add_argument("--max-control-steps", type=int, default=300)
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
    STAGING_SCHEMA,
    TASK_PROMPT,
    apply_episode_randomization,
    build_dataset_contract,
    extract_deployable_state,
    pilot_profile_contract,
    sha256_file,
    sha256_tree,
    validate_dataset_contract,
    validate_episode_randomization,
)
from lerobot_bridge.contract import canonical_json_sha256  # noqa: E402
from wheel_loader_task import MOBILE_VISION_TASK_ID  # noqa: E402
from wheel_loader_task.mobile_asset_paths import (  # noqa: E402
    asset_digest,
    require_preconverted_assets,
)
from wheel_loader_task.vision_contract import (  # noqa: E402
    build_policy_camera_contract,
    validate_policy_camera_contract,
)
from wheel_loader_task.wheel_loader_mobile_scene_cfg import (  # noqa: E402
    PILE_CUBE_COUNT,
    PILE_CUBE_MASS_KG,
    PILE_CUBE_POSITIONS,
    PILE_CUBE_SIDE_M,
)
from wheel_loader_task.wheel_loader_mobile_scoop_vision_env_cfg import (  # noqa: E402
    WheelLoaderMobileScoopVisionEnvCfg,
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
        raise ValueError("Episode randomization specification must be a JSON object.")
    validate_episode_randomization(value)
    if int(value["seed"]) != args_cli.seed:
        raise ValueError(
            f"Episode specification seed {value['seed']} does not match --seed {args_cli.seed}."
        )
    return value


def build_task_contract(
    cfg: WheelLoaderMobileScoopVisionEnvCfg,
    episode_spec: dict[str, Any] | None,
) -> dict[str, Any]:
    contract: dict[str, Any] = {
        "schema": "wheel_loader_mobile_scoop_task_contract_v1",
        "task_id": MOBILE_VISION_TASK_ID,
        "physics_dt": float(cfg.sim.dt),
        "decimation": int(cfg.decimation),
        "control_dt": float(cfg.sim.dt * cfg.decimation),
        "episode_length_s": float(cfg.episode_length_s),
        "action_dim": int(cfg.action_space),
        "privileged_state_dim": int(cfg.state_observation_dim),
        "wheel_target_range": list(cfg.wheel_target_range),
        "boom_target_range": list(cfg.boom_target_range),
        "bucket_target_range": list(cfg.bucket_target_range),
        "pile_xy_jitter": list(cfg.pile_xy_jitter),
        "minimum_success_cubes": int(cfg.minimum_success_cubes),
        "success_height": float(cfg.success_height),
        "success_hold_s": float(cfg.success_hold_s),
        "bucket_local_x_range": list(cfg.bucket_local_x_range),
        "bucket_local_abs_y_max": float(cfg.bucket_local_abs_y_max),
        "bucket_local_z_range": list(cfg.bucket_local_z_range),
        "expert": {
            "policy": "state_feedback_expert_v1_15hz_hold",
            "settle_s": float(cfg.expert_settle_s),
            "approach_x": float(cfg.expert_approach_x),
            "approach_timeout_s": float(cfg.expert_approach_timeout_s),
            "curl_timeout_s": float(cfg.expert_curl_timeout_s),
            "bucket_closed_rad": float(cfg.expert_bucket_closed_rad),
            "boom_lifted_rad": float(cfg.expert_boom_lifted_rad),
            "action_delta_limits": list(cfg.expert_action_delta_limits),
        },
        "pile": {
            "cube_count": PILE_CUBE_COUNT,
            "cube_side_m": PILE_CUBE_SIDE_M,
            "cube_mass_kg": PILE_CUBE_MASS_KG,
            "positions": [list(position) for position in PILE_CUBE_POSITIONS],
        },
        "asset_digest": asset_digest(),
    }
    if episode_spec is not None:
        contract["randomization_profile"] = pilot_profile_contract()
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
        raise RuntimeError(f"Unexpected policy-camera metadata: {sorted(metadata)}")
    return metadata


def save_image(path: Path, rgb: torch.Tensor) -> tuple[float, float]:
    array = np.ascontiguousarray(rgb.detach().cpu().numpy())
    if array.shape != (240, 320, 3) or array.dtype != np.uint8:
        raise RuntimeError(f"Unexpected RGB frame {array.shape}/{array.dtype}.")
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
    privileged = policy.get("state")
    rgb = policy.get("rgb")
    if privileged is None or rgb is None:
        raise RuntimeError("Visual task did not return both state and RGB.")
    privileged_cpu = privileged[0].detach().cpu().to(torch.float32).numpy()
    deployable = extract_deployable_state(privileged_cpu).copy()
    metadata = camera_metadata(extras)
    frame_path = frames_dir / f"frame_{index:06d}.png"
    image_mean, image_std = save_image(frame_path, rgb[0])
    task._compute_task_state()
    pose = torch.cat(
        (metadata["position_w"][0], metadata["quaternion_xyzw_w"][0]), dim=0
    )
    return {
        "observation_state": deployable.astype(np.float32, copy=False),
        "privileged_state": privileged_cpu.astype(np.float32, copy=False),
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
        "lifted_contained_count": np.int64(task._lifted_contained_count[0].item()),
        "reward": 0.0,
        "done": False,
        "success": False,
        "image_mean": image_mean,
        "image_std": image_std,
    }


def samples_to_arrays(samples: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    keys = (
        "observation_state",
        "privileged_state",
        "action",
        "sim_timestamp_s",
        "camera_frame",
        "action_repeat",
        "expert_phase",
        "camera_intrinsics",
        "camera_pose",
        "contained_count",
        "lifted_contained_count",
        "reward",
        "done",
        "success",
    )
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
        "lifted_contained_count": np.int64,
        "reward": np.float32,
        "done": np.bool_,
        "success": np.bool_,
    }
    return {
        key: np.asarray([sample[key] for sample in samples], dtype=dtypes[key])
        for key in keys
    }


def main() -> None:
    if args_cli.seed < 0:
        raise ValueError("--seed must be non-negative.")
    if not 120 <= args_cli.max_control_steps <= 360:
        raise ValueError("--max-control-steps must be between 120 and 360.")
    output_dir = prepare_output(args_cli.output_dir)
    frames_dir = output_dir / "frames"

    loader_usd, payload_usd = require_preconverted_assets()
    cfg = WheelLoaderMobileScoopVisionEnvCfg()
    episode_spec = load_episode_spec(args_cli.episode_spec)
    if episode_spec is not None:
        apply_episode_randomization(cfg, episode_spec)
    cfg.seed = args_cli.seed
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    cfg.compute_final_obs = True
    control_hz = 1.0 / (cfg.sim.dt * cfg.decimation)
    camera_contract = build_policy_camera_contract(control_hz=control_hz)
    validate_policy_camera_contract(camera_contract)
    task_contract = build_task_contract(cfg, episode_spec)
    dataset_contract = build_dataset_contract(
        task_id=MOBILE_VISION_TASK_ID,
        task_contract_sha256=task_contract["sha256"],
        camera_contract=camera_contract,
        robot_usd_sha256=sha256_file(loader_usd),
        payload_usd_sha256=sha256_file(payload_usd),
    )
    dataset_contract_sha256 = validate_dataset_contract(dataset_contract)

    env = gym.make(MOBILE_VISION_TASK_ID, cfg=cfg)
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
                        raise RuntimeError("Terminal transition omitted task metrics.")
                    current["done"] = True
                    current["success"] = bool(final_metrics["success"][0].item())
                    samples.append(current)
                    break

                metadata = camera_metadata(extras)
                next_camera_frame = int(metadata["frame"][0].item())
                if next_camera_frame != last_camera_frame:
                    if current["action_repeat"] != 2:
                        raise RuntimeError(
                            "Policy camera did not update exactly every two control steps: "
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
                raise RuntimeError("Expert episode exceeded the bounded control-step budget.")
    finally:
        env.close()

    if final_metrics is None or not bool(final_metrics["success"][0].item()):
        raise RuntimeError("The 15 Hz held-action expert did not produce a successful episode.")
    if not samples or samples[-1]["action_repeat"] not in (1, 2):
        raise RuntimeError("Terminal sample has an invalid action-hold length.")

    arrays = samples_to_arrays(samples)
    arrays_path = output_dir / "episode.npz"
    np.savez_compressed(arrays_path, **arrays)
    frames_sha256, frame_count, frame_bytes = sha256_tree(frames_dir)
    source_files = (
        Path(__file__),
        PROJECT_ROOT / "isaaclab" / "lerobot_bridge" / "contract.py",
        PROJECT_ROOT / "isaaclab" / "lerobot_bridge" / "staging.py",
        PROJECT_ROOT / "isaaclab" / "lerobot_bridge" / "randomization.py",
        PROJECT_ROOT / "isaaclab" / "wheel_loader_task" / "vision_contract.py",
        PROJECT_ROOT
        / "isaaclab"
        / "wheel_loader_task"
        / "wheel_loader_mobile_scoop_env.py",
        PROJECT_ROOT
        / "isaaclab"
        / "wheel_loader_task"
        / "wheel_loader_mobile_scoop_env_cfg.py",
        PROJECT_ROOT
        / "isaaclab"
        / "wheel_loader_task"
        / "wheel_loader_mobile_scoop_vision_env.py",
        PROJECT_ROOT
        / "isaaclab"
        / "wheel_loader_task"
        / "wheel_loader_mobile_scoop_vision_env_cfg.py",
    )
    elapsed = time.perf_counter() - started
    image_means = [sample["image_mean"] for sample in samples]
    image_stds = [sample["image_std"] for sample in samples]
    if min(image_stds) < 5.0 or not 2.0 < float(np.mean(image_means)) < 253.0:
        raise RuntimeError("Collected RGB frames failed the visual-content gate.")

    manifest = {
        "schema": STAGING_SCHEMA,
        "status": "complete",
        "task_id": MOBILE_VISION_TASK_ID,
        "task_prompt": TASK_PROMPT,
        "policy": "state_feedback_expert_v1_15hz_hold",
        "seed": args_cli.seed,
        "episode_randomization": episode_spec,
        "headless": requested_headless,
        "cameras_enabled": requested_enable_cameras,
        "num_envs": 1,
        "camera_count": 1,
        "samples": len(samples),
        "control_steps": completed_steps,
        "simulated_seconds": round(completed_steps / control_hz, 6),
        "success": True,
        "termination_reason": "success",
        "max_contained_count": int(final_metrics["max_contained_count"][0].item()),
        "max_lifted_contained_count": int(
            final_metrics["max_lifted_contained_count"][0].item()
        ),
        "peak_cube_height": round(float(final_metrics["peak_cube_height"][0].item()), 6),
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
        "schema": "wheel_loader_lerobot_collection_v1",
        "status": "passed",
        "staging_dir": str(output_dir),
        "manifest": str(output_dir / "manifest.json"),
        "dataset_contract_sha256": dataset_contract_sha256,
        "seed": args_cli.seed,
        "episode_index": None if episode_spec is None else episode_spec["episode_index"],
        "randomization_sha256": None if episode_spec is None else episode_spec["sha256"],
        "samples": len(samples),
        "control_steps": completed_steps,
        "success": True,
        "wall_seconds": round(elapsed, 3),
        "peak_process_rss_gib": round(peak_rss / (1024**3), 3),
    }
    write_json(args_cli.report, report)
    print("LEROBOT_STAGING_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
