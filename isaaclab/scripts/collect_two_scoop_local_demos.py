#!/usr/bin/env python3
"""Collect verified onboard-RGB + 23-D proprioception local scoop demonstrations.

Runs the canonical V6 TwoScoopVisionEnv with FixedTransferPlanner + ExpertScoopSkillAdapter,
recording ONLY the bounded EXECUTE_SCOOP_SKILL windows (Trip 1 full pile + Trip 2 depleted
pile) via a RecordingScoopSkillWrapper so observation-action alignment matches
LearnedScoopSkillAdapter 1:1.

Never touches frozen held-out evaluation seeds (42..46). Streams each verified episode
immediately to disk as JPEG-compressed RGB + float32 state/action arrays in `.npz`.
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import math
from pathlib import Path
import sys
import time
import traceback
from typing import Any

import numpy as np
from PIL import Image

ISAACLAB_DIR = Path(__file__).resolve().parents[1]
if str(ISAACLAB_DIR) not in sys.path:
    sys.path.insert(0, str(ISAACLAB_DIR))

from two_scoop_act import (
    EntryLocalOdometryTracker,
    STATE_LAYOUTS,
    STATE_LAYOUT_V1,
    STATE_LAYOUT_V2,
)
from wheel_loader_task.scoop_skill_interface import (
    ScoopSkillContext,
    ScoopSkillPolicy,
    ScoopSkillResult,
)
from wheel_loader_task.two_scoop_transfer_contract import (
    FROZEN_EVAL_SEEDS,
    frozen_contract_dict,
    frozen_contract_sha256,
)


def encode_rgb_jpeg(rgb: np.ndarray, quality: int = 92) -> bytes:
    if rgb.shape != (240, 320, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"Expected (240, 320, 3) uint8 RGB, got {rgb.shape} {rgb.dtype}.")
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class RecordingScoopSkillWrapper(ScoopSkillPolicy):
    """Wraps any ScoopSkillPolicy to record exact `(state, rgb, action)` windows."""

    def __init__(
        self,
        inner: ScoopSkillPolicy,
        task,
        *,
        state_layout: str = STATE_LAYOUT_V2,
        jpeg_quality: int = 92,
        preview_dir: Path | None = None,
    ) -> None:
        if state_layout not in STATE_LAYOUTS:
            raise ValueError(f"Unsupported state_layout: {state_layout!r}.")
        self.inner = inner
        self.task = task
        self.state_layout = state_layout
        self.jpeg_quality = int(jpeg_quality)
        self.preview_dir = preview_dir
        self._odom = EntryLocalOdometryTracker()
        self._latest_obs: dict[str, Any] | None = None
        self._context: ScoopSkillContext | None = None
        self._states: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []
        self._rgb_jpegs: list[bytes] = []
        self._boom_rad: list[float] = []
        self._contained_counts: list[int] = []
        self.completed_windows: list[dict[str, Any]] = []

    def _root_xy(self) -> tuple[float, float]:
        pos = self.task.loader.data.root_pos_w.torch[0] - self.task.scene.env_origins[0]
        return (float(pos[0]), float(pos[1]))

    def set_latest_obs(self, policy_obs: dict[str, Any]) -> None:
        self._latest_obs = policy_obs

    @property
    def name(self) -> str:
        return self.inner.name

    def reset(self, context: ScoopSkillContext) -> None:
        self._context = context
        self._states = []
        self._actions = []
        self._rgb_jpegs = []
        self._boom_rad = []
        self._contained_counts = []
        if hasattr(self.task, "sync_policy_camera"):
            fresh_obs = self.task.sync_policy_camera()
            self._latest_obs = fresh_obs["policy"]
        if self.state_layout == STATE_LAYOUT_V2:
            obs0 = self._latest_obs if self._latest_obs is not None else self.task._get_observations()["policy"]
            raw0 = obs0["state"][0].detach().cpu().numpy().astype(np.float32, copy=True)
            self._odom.reset(self._root_xy(), (float(raw0[6]), float(raw0[7])))
        self.inner.reset(context)

    def step(self, step_index: int) -> tuple[Any | None, ScoopSkillResult | None]:
        if self._context is None:
            raise RuntimeError("RecordingScoopSkillWrapper.reset() must be called first.")
        obs = self._latest_obs
        if obs is None:
            obs = self.task._get_observations()["policy"]

        raw_state = obs["state"][0].detach().cpu().numpy().astype(np.float32, copy=True)
        if self.state_layout == STATE_LAYOUT_V2:
            state_np = self._odom.build_v2_state(raw_state, self._root_xy())
        else:
            state_np = raw_state
        rgb_np = obs["rgb"][0].detach().cpu().numpy().astype(np.uint8, copy=True)
        boom = float(self.task.loader.data.joint_pos.torch[0, self.task.boom_joint_ids[0]])
        contained = int(
            (
                self.task._contained[0]
                & (~self.task._credited_delivery[0])
                & (~self.task._in_hopper[0])
            ).sum()
        )

        action, result = self.inner.step(step_index)
        if action is not None:
            act_np = action[0].detach().cpu().numpy().astype(np.float32, copy=True)
            if state_np.shape != (23,) or act_np.shape != (4,):
                raise ValueError(f"Unexpected shapes: state={state_np.shape} act={act_np.shape}")
            if not (np.isfinite(state_np).all() and np.isfinite(act_np).all()):
                raise ValueError("Non-finite state or action encountered during recording.")
            self._states.append(state_np)
            self._actions.append(act_np)
            self._rgb_jpegs.append(encode_rgb_jpeg(rgb_np, quality=self.jpeg_quality))
            self._boom_rad.append(boom)
            self._contained_counts.append(contained)

            if self.preview_dir is not None and step_index in (0, 240, 480):
                self.preview_dir.mkdir(parents=True, exist_ok=True)
                out = (
                    self.preview_dir
                    / f"trip{self._context.trip_index}_att{self._context.attempt_index}_k{step_index:04d}.png"
                )
                Image.fromarray(rgb_np).save(out)
            return action, None

        self.completed_windows.append(
            {
                "trip_index": int(self._context.trip_index),
                "attempt_index": int(self._context.attempt_index),
                "accepted": bool(result.accepted),
                "reason": str(result.reason),
                "loaded_count": len(result.loaded_particle_ids),
                "loaded_particle_ids": list(result.loaded_particle_ids),
                "steps": len(self._states),
                "duration_s": float(result.duration_s),
                "skill_name": str(result.skill_name),
                "states": np.stack(self._states, axis=0) if self._states else np.zeros((0, 23), np.float32),
                "actions": np.stack(self._actions, axis=0) if self._actions else np.zeros((0, 4), np.float32),
                "rgb_jpegs": np.array(self._rgb_jpegs, dtype=object),
                "boom_rad": np.asarray(self._boom_rad, dtype=np.float32),
                "contained_counts": np.asarray(self._contained_counts, dtype=np.int32),
                "diagnostics": dict(result.diagnostics),
            }
        )
        # Turn off RTX rendering again while FixedTransferPlanner handles transport/dump/return.
        if hasattr(self.task, "render_enabled"):
            self.task.render_enabled = False
        return None, result


def parse_args() -> argparse.Namespace:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--state-layout",
        choices=STATE_LAYOUTS,
        default=STATE_LAYOUT_V2,
        help="State representation recorded for each local scoop frame.",
    )
    parser.add_argument(
        "--target-verified-seeds",
        type=int,
        default=None,
        help="Stop early once this many distinct parent seeds have full verified Trip 1 + Trip 2 demos.",
    )
    parser.add_argument(
        "--entry-jitter-m",
        type=float,
        default=0.22,
        help="Deterministic +/- cut target jitter in meters for entry-distance visual diversity.",
    )
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument("--preview-dir", type=Path, default=None,
                        help="Optional folder to save sample onboard RGB PNGs for visual inspection.")
    parser.add_argument(
        "--teacher-rl-run-dir",
        type=Path,
        default=None,
        help="Optional Stage-1 Privileged RL run dir (enables RL->Vision distillation collection).",
    )
    parser.add_argument(
        "--teacher-rl-checkpoint",
        type=Path,
        default=None,
        help="Optional explicit RL teacher checkpoint (e.g. model_200.pt) inside --teacher-rl-run-dir.",
    )
    parser.add_argument("--teacher-lift-boom-threshold-rad", type=float, default=0.28)
    parser.add_argument("--teacher-stable-hold-s", type=float, default=0.50)
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(headless=True, enable_cameras=True, device="cuda:0", livestream=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    forbidden = set(FROZEN_EVAL_SEEDS).intersection(int(s) for s in args.seeds)
    if forbidden:
        raise ValueError(
            f"Refusing to collect training demos on frozen eval seeds: {sorted(forbidden)}."
        )

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    exit_code = 0
    try:
        import gymnasium as gym
        import torch

        from scripts.build_two_scoop_assets import audit_two_scoop_assets
        from wheel_loader_task import TWO_SCOOP_VISION_TASK_ID
        from wheel_loader_task.hierarchical_transfer_planner import (
            FixedPlannerConfig,
            FixedTransferPlanner,
        )
        from wheel_loader_task.scoop_skill_interface import (
            ExpertScoopSkillAdapter,
            LearnedScoopSkillAdapter,
        )
        from wheel_loader_task.two_scoop_asset_paths import (
            require_two_scoop_granule_asset,
            require_two_scoop_loader_asset,
        )
        from wheel_loader_task.two_scoop_vision_env import (
            TWO_SCOOP_CAMERA_POSITION_M,
            TWO_SCOOP_CAMERA_QUATERNION_XYZW,
            TwoScoopVisionEnvCfg,
        )

        rl_teacher_predict = None
        rl_teacher_ckpt_str: str | None = None
        rl_teacher_meta: dict[str, Any] = {}
        rl_teacher_action_repeat = 3
        if args.teacher_rl_run_dir is not None:
            from scripts.eval_two_scoop_local_rl import (
                PrivilegedRLActionProvider,
                _load_rl_actor,
            )

            rl_teacher_predict, rl_teacher_ckpt_str, rl_teacher_meta = _load_rl_actor(
                args.teacher_rl_run_dir.resolve(),
                args.teacher_rl_checkpoint.resolve() if args.teacher_rl_checkpoint is not None else None,
                args.device,
            )
            rl_teacher_action_repeat = int(rl_teacher_meta.get("action_repeat_at_30hz", 3))
            print(
                f"[collect] using Privileged RL teacher ckpt={rl_teacher_ckpt_str} "
                f"action_repeat={rl_teacher_action_repeat}",
                flush=True,
            )

        loader_usd = require_two_scoop_loader_asset()
        granule_usd = require_two_scoop_granule_asset()
        asset_audit = audit_two_scoop_assets(loader_usd, granule_usd)
        if not asset_audit["passed"]:
            raise RuntimeError("V6 two-scoop assets failed geometry audit.")

        bucket_collisions = asset_audit["bucket_audit"]["bucket_collisions"]
        bucket_radius_m = max(
            math.sqrt(
                sum(
                    max(abs(lo), abs(hi)) ** 2
                    for lo, hi in zip(row["minimum_xyz_m"], row["maximum_xyz_m"])
                )
            )
            for row in bucket_collisions
        )

        out_dir = args.output_dir.resolve()
        episodes_dir = out_dir / "episodes"
        episodes_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / "manifest.json"

        existing_records: list[dict[str, Any]] = []
        done_seeds: set[int] = set()
        if manifest_path.exists():
            prev = json.loads(manifest_path.read_text())
            existing_records = list(prev.get("episodes", []))
            done_seeds = {int(s) for s in prev.get("processed_seeds", [])}

        cfg = TwoScoopVisionEnvCfg()
        cfg.seed = int(args.seeds[0])
        cfg.sim.device = args.device
        env = gym.make(TWO_SCOOP_VISION_TASK_ID, cfg=cfg)
        task = env.unwrapped

        bucket_corners = torch.tensor(
            [
                point
                for row in bucket_collisions
                for point in itertools.product(
                    *zip(row["minimum_xyz_m"], row["maximum_xyz_m"])
                )
            ],
            device=task.device,
        )

        processed_seeds = sorted(done_seeds)
        episode_counter = len(existing_records)
        t_start_all = time.perf_counter()

        for idx_s, seed in enumerate(int(s) for s in args.seeds):
            verified_seed_count = len({int(ep["seed"]) for ep in existing_records})
            if args.target_verified_seeds is not None and verified_seed_count >= int(args.target_verified_seeds):
                print(f"[stop] reached target_verified_seeds={args.target_verified_seeds}.", flush=True)
                break
            if seed in done_seeds:
                print(f"[skip] seed={seed} already processed.", flush=True)
                continue

            t_seed = time.perf_counter()
            rng = np.random.default_rng(seed * 9973 + 17)
            if args.entry_jitter_m > 0.0:
                if args.state_layout == STATE_LAYOUT_V2:
                    # Continuous entry-distance diversity on non-multiples of 4 so pure
                    # odometry cannot memorize a single fixed stop distance without vision.
                    jitter = 0.0 if (seed % 4 == 0) else float(rng.uniform(-args.entry_jitter_m, args.entry_jitter_m))
                else:
                    jitter = float(rng.uniform(-args.entry_jitter_m, args.entry_jitter_m)) if (seed % 2 == 1) else 0.0
            else:
                jitter = 0.0
            planner_cfg = FixedPlannerConfig(
                source_entry_cut_target_x_m=round(7.56 + jitter, 3)
            )

            preview_for_seed = (
                args.preview_dir / f"seed_{seed}"
                if (args.preview_dir is not None and idx_s == 0)
                else None
            )
            if rl_teacher_predict is not None:
                provider = PrivilegedRLActionProvider(
                    task,
                    rl_teacher_predict,
                    stable_hold_s=float(args.teacher_stable_hold_s),
                    action_repeat=rl_teacher_action_repeat,
                )
                inner_skill = LearnedScoopSkillAdapter(
                    task,
                    provider.act,
                    skill_name=f"rl_teacher_{args.teacher_rl_run_dir.name}",
                    observation_fn=provider.observe,
                    policy_reset_fn=provider.reset,
                    lift_boom_threshold_rad=float(args.teacher_lift_boom_threshold_rad),
                    stable_hold_s=float(args.teacher_stable_hold_s),
                )
            else:
                inner_skill = ExpertScoopSkillAdapter(task, low_apron_entry=True)
            recorder = RecordingScoopSkillWrapper(
                inner_skill,
                task,
                state_layout=args.state_layout,
                jpeg_quality=args.jpeg_quality,
                preview_dir=preview_for_seed,
            )
            planner = FixedTransferPlanner(
                task,
                recorder,
                config=planner_cfg,
                bucket_collisions=bucket_collisions,
                bucket_radius_m=bucket_radius_m,
                bucket_corners=bucket_corners,
            )

            # Read-only spy around task._get_dones to capture pre-auto-reset safety flags
            # before DirectRLEnv.step() clears them via _reset_idx().
            orig_get_dones = task._get_dones
            pre_reset_done: dict[str, Any] = {}

            def _spy_get_dones():
                term, trunc = orig_get_dones()
                if (bool(term[0]) or bool(trunc[0])) and not pre_reset_done:
                    pre_reset_done.update(
                        {
                            "terminated": bool(term[0]),
                            "truncated": bool(trunc[0]),
                            "stage": str(planner.stage.value),
                            "wheel_material_contact_violation": bool(
                                task._wheel_material_contact_violation[0]
                            ),
                            "hopper_safety_violation": bool(
                                task._hopper_safety_violation[0]
                            ),
                            "out_of_bounds": bool(task._out_of_bounds[0]),
                        }
                    )
                return term, trunc

            task._get_dones = _spy_get_dones  # type: ignore[method-assign]
            try:
                with torch.inference_mode():
                    # Ensure initial camera buffer is populated on the very first reset,
                    # then disable RTX rendering outside EXECUTE_SCOOP_SKILL (physics is identical).
                    task.render_enabled = idx_s == 0
                    obs, _ = env.reset(seed=seed)
                    task.render_enabled = False
                    recorder.set_latest_obs(obs["policy"])
                    while not planner.is_done:
                        action = planner.step()
                        if action is None:
                            break
                        obs, _, terminated, truncated, _ = env.step(action)
                        recorder.set_latest_obs(obs["policy"])
                        if bool(terminated[0]) or bool(truncated[0]):
                            planner.step()
                            break
            finally:
                task._get_dones = orig_get_dones  # type: ignore[method-assign]

            summary = planner.summary()
            safety_flags = dict(summary["safety_flags"])
            for k in ("wheel_material_contact_violation", "hopper_safety_violation", "out_of_bounds"):
                if pre_reset_done.get(k):
                    safety_flags[k] = True
            safety_ok = not any(safety_flags.values())
            episode_passed = bool(summary["passed"]) and safety_ok
            delivered_by_trip = {
                int(rec["trip"]): int(len(rec["new_delivered_ids"]))
                for rec in summary.get("trip_records", [])
            }
            verdict_by_trip = {
                int(v["trip"]): bool(v["passed"])
                for v in summary.get("evaluation", {}).get("trip_verdicts", [])
            }

            kept = 0
            for win in recorder.completed_windows:
                trip = int(win["trip_index"])
                trip_verified = bool(
                    episode_passed
                    and win["accepted"]
                    and win["steps"] >= 60
                    and verdict_by_trip.get(trip, False)
                )
                if not trip_verified:
                    continue
                ep_file = f"ep_{episode_counter:04d}_seed{seed}_trip{trip}_att{win['attempt_index']}.npz"
                ep_path = episodes_dir / ep_file
                np.savez(
                    ep_path,
                    state=win["states"],
                    action=win["actions"],
                    rgb_jpeg=win["rgb_jpegs"],
                    boom_rad=win["boom_rad"],
                    contained_counts=win["contained_counts"],
                )
                existing_records.append(
                    {
                        "episode_index": episode_counter,
                        "file": f"episodes/{ep_file}",
                        "seed": seed,
                        "trip_index": trip,
                        "attempt_index": int(win["attempt_index"]),
                        "frames": int(win["steps"]),
                        "duration_s": round(float(win["duration_s"]), 3),
                        "loaded_count": int(win["loaded_count"]),
                        "delivered_count": int(delivered_by_trip.get(trip, 0)),
                        "entry_jitter_m": round(jitter, 4),
                        "cut_target_x_m": planner_cfg.source_entry_cut_target_x_m,
                        "skill_name": win["skill_name"],
                        "final_boom_rad": round(float(win["boom_rad"][-1]), 4),
                        "max_contained": int(win["contained_counts"].max()),
                    }
                )
                episode_counter += 1
                kept += 1

            processed_seeds.append(seed)
            done_seeds.add(seed)
            manifest = {
                "schema": (
                    "wheel_loader_two_scoop_local_demos_v2"
                    if args.state_layout == STATE_LAYOUT_V2
                    else "wheel_loader_two_scoop_local_demos_v1"
                ),
                "state_layout": args.state_layout,
                "teacher_type": (
                    "privileged_rl_teacher"
                    if rl_teacher_predict is not None
                    else "rule_expert"
                ),
                "teacher_checkpoint": rl_teacher_ckpt_str,
                "task_id": TWO_SCOOP_VISION_TASK_ID,
                "frozen_contract_sha256": frozen_contract_sha256(),
                "frozen_contract": frozen_contract_dict(),
                "action_ranges": {
                    "wheel_velocity": list(cfg.wheel_target_range),
                    "steering": list(cfg.steering_target_range),
                    "boom": list(cfg.boom_target_range),
                    "bucket": list(cfg.bucket_target_range),
                },
                "camera": {
                    "position_m": list(TWO_SCOOP_CAMERA_POSITION_M),
                    "quaternion_xyzw": list(TWO_SCOOP_CAMERA_QUATERNION_XYZW),
                    "height": 240,
                    "width": 320,
                    "fps": 30,
                },
                "state_dim": 23,
                "action_dim": 4,
                "processed_seeds": sorted(processed_seeds),
                "total_episodes": len(existing_records),
                "total_frames": int(sum(ep["frames"] for ep in existing_records)),
                "episodes": existing_records,
            }
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
            wall_s = time.perf_counter() - t_seed
            fail_info = (
                f" reason={summary.get('failure_reason') or pre_reset_done.get('stage')} safety={safety_flags}"
                if not episode_passed
                else ""
            )
            print(
                f"[seed={seed}] passed={episode_passed} deliv={summary['evaluation']['total_unique_delivered']} "
                f"kept_windows={kept} jitter={jitter:+.2f}m total_eps={len(existing_records)} "
                f"wall={wall_s:.1f}s elapsed={time.perf_counter() - t_start_all:.1f}s{fail_info}",
                flush=True,
            )

        env.close()
    except Exception:
        traceback.print_exc()
        exit_code = 1
    finally:
        simulation_app.close()
    if exit_code != 0:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
