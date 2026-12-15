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
import socket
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
    should_trigger_dagger_takeover,
    trim_dagger_stall_window,
)
from lerobot_bridge.act_ipc import request as ipc_request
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


class DAggerActionProvider:
    """Interactive HG-DAgger policy: rolls out vision student, labels with RL teacher.

    If the vision student stalls at the chute mouth or fails to lift in time,
    the privileged RL teacher seamlessly takes over execution for the rest of
    that scoop so every saved trajectory recovers cleanly with 0 violations.
    """

    def __init__(
        self,
        task: Any,
        teacher_provider: Any,
        student_conn: socket.socket,
        *,
        entry_stall_step: int = 90,
        entry_min_dx_m: float = 1.15,
        late_stall_step: int = 240,
        lift_boom_threshold_rad: float = 0.28,
    ) -> None:
        import torch

        self.task = task
        self.teacher = teacher_provider
        self.student_conn = student_conn
        self.entry_stall_step = int(entry_stall_step)
        self.entry_min_dx_m = float(entry_min_dx_m)
        self.late_stall_step = int(late_stall_step)
        self.lift_boom_threshold_rad = float(lift_boom_threshold_rad)
        self._act_low = torch.full((4,), -1.0, dtype=torch.float32, device=task.device)
        self._act_high = torch.full((4,), 1.0, dtype=torch.float32, device=task.device)
        self._state_rgb_getter = None
        self.last_label_action = None
        self.takeover_step: int | None = None
        self.takeover_reason: str | None = None
        self.student_calls: int = 0

    def bind_state_rgb_getter(self, getter) -> None:
        self._state_rgb_getter = getter

    def reset(self, context: ScoopSkillContext) -> None:
        self.teacher.reset(context)
        ipc_request(self.student_conn, {"command": "reset"})
        self.last_label_action = None
        self.takeover_step = None
        self.takeover_reason = None

    def observe(self, task, context: ScoopSkillContext, step_index: int) -> dict[str, Any]:
        return {"task": task, "context": context, "step_index": int(step_index)}

    def act(self, obs_bundle: dict[str, Any]):
        import torch

        task = obs_bundle["task"]
        ctx = obs_bundle["context"]
        step_index = int(obs_bundle["step_index"])

        boom_rad = float(task.loader.data.joint_pos.torch[0, task.boom_joint_ids[0]])
        max_dx = float(self.teacher.last_trace.get("max_dx_local_m", 0.0))

        just_took_over = False
        if self.takeover_step is None:
            reason = should_trigger_dagger_takeover(
                step_index,
                max_dx_local_m=max_dx,
                boom_rad=boom_rad,
                entry_stall_step=self.entry_stall_step,
                entry_min_dx_m=self.entry_min_dx_m,
                late_stall_step=self.late_stall_step,
                lift_boom_threshold_rad=self.lift_boom_threshold_rad,
            )
            if reason is not None:
                self.takeover_step = step_index
                self.takeover_reason = reason
                just_took_over = True
                # Reset teacher prev_action to current neutral joint pose so takeover
                # recovery is never damped by the stalled student's previous command.
                joints = task.loader.data.joint_pos.torch
                self.teacher.prev_action = task._targets_to_actions(
                    torch.zeros((1,), device=task.device),
                    joints[:, task.boom_joint_ids[0]],
                    joints[:, task.bucket_joint_ids[0]],
                    steering=joints[:, task.steering_joint_ids[0]],
                )

        teacher_action = self.teacher.act(self.teacher.observe(task, ctx, step_index))
        if just_took_over and step_index % self.teacher.action_repeat != 0:
            # Force a fresh teacher query if takeover occurred mid action-repeat tick.
            aligned_step = step_index - (step_index % self.teacher.action_repeat)
            teacher_action = self.teacher.act(self.teacher.observe(task, ctx, aligned_step))
        if just_took_over:
            self.teacher.held_action = teacher_action.clone()

        self.last_label_action = teacher_action.clone()
        if self.takeover_step is None:
            if self._state_rgb_getter is None:
                raise RuntimeError("DAggerActionProvider requires bind_state_rgb_getter().")
            state_np, rgb_np = self._state_rgb_getter()
            resp = ipc_request(self.student_conn, {"command": "act", "state": state_np, "rgb": rgb_np})
            self.student_calls += 1
            raw = torch.as_tensor(resp["action"], dtype=torch.float32, device=task.device)
            student_action = torch.clamp(raw, min=self._act_low, max=self._act_high).unsqueeze(0)
            # Keep RL teacher's prev_action aligned with the truly executed student action.
            self.teacher.prev_action = student_action.clone()
            return student_action

        return teacher_action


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
        dagger_provider: DAggerActionProvider | None = None,
        dagger_pre_takeover_keep: int = 0,
    ) -> None:
        if state_layout not in STATE_LAYOUTS:
            raise ValueError(f"Unsupported state_layout: {state_layout!r}.")
        self.inner = inner
        self.task = task
        self.state_layout = state_layout
        self.jpeg_quality = int(jpeg_quality)
        self.preview_dir = preview_dir
        self.dagger_provider = dagger_provider
        self.dagger_pre_takeover_keep = int(dagger_pre_takeover_keep)
        self._odom = EntryLocalOdometryTracker()
        self._latest_obs: dict[str, Any] | None = None
        self._current_state_rgb: tuple[np.ndarray, np.ndarray] | None = None
        self._context: ScoopSkillContext | None = None
        self._states: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []
        self._rgb_jpegs: list[bytes] = []
        self._boom_rad: list[float] = []
        self._contained_counts: list[int] = []
        self.completed_windows: list[dict[str, Any]] = []
        if self.dagger_provider is not None:
            self.dagger_provider.bind_state_rgb_getter(self._get_current_state_rgb)

    def _get_current_state_rgb(self) -> tuple[np.ndarray, np.ndarray]:
        if self._current_state_rgb is None:
            raise RuntimeError("No current (state, rgb) cached for DAgger step.")
        return self._current_state_rgb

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
        self._current_state_rgb = (state_np, rgb_np)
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
            label_tensor = (
                self.dagger_provider.last_label_action
                if (self.dagger_provider is not None and self.dagger_provider.last_label_action is not None)
                else action
            )
            act_np = label_tensor[0].detach().cpu().numpy().astype(np.float32, copy=True)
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

        raw_steps = len(self._states)
        takeover_step = self.dagger_provider.takeover_step if self.dagger_provider is not None else None
        takeover_reason = self.dagger_provider.takeover_reason if self.dagger_provider is not None else None
        trim_start = trim_dagger_stall_window(
            raw_steps,
            takeover_step,
            pre_takeover_keep=self.dagger_pre_takeover_keep,
            min_kept_frames=60,
        )
        kept_states = self._states[trim_start:]
        kept_actions = self._actions[trim_start:]
        kept_jpegs = self._rgb_jpegs[trim_start:]
        kept_boom = self._boom_rad[trim_start:]
        kept_contained = self._contained_counts[trim_start:]

        self.completed_windows.append(
            {
                "trip_index": int(self._context.trip_index),
                "attempt_index": int(self._context.attempt_index),
                "accepted": bool(result.accepted),
                "reason": str(result.reason),
                "loaded_count": len(result.loaded_particle_ids),
                "loaded_particle_ids": list(result.loaded_particle_ids),
                "steps": len(kept_states),
                "raw_steps": raw_steps,
                "dagger_takeover_step": takeover_step,
                "dagger_takeover_reason": takeover_reason,
                "dagger_trimmed_frames": int(trim_start),
                "duration_s": float(result.duration_s),
                "skill_name": str(result.skill_name),
                "states": np.stack(kept_states, axis=0) if kept_states else np.zeros((0, 23), np.float32),
                "actions": np.stack(kept_actions, axis=0) if kept_actions else np.zeros((0, 4), np.float32),
                "rgb_jpegs": np.array(kept_jpegs, dtype=object),
                "boom_rad": np.asarray(kept_boom, dtype=np.float32),
                "contained_counts": np.asarray(kept_contained, dtype=np.int32),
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
    parser.add_argument(
        "--cycles",
        type=int,
        default=2,
        help="Scoop cycles per seed (default 2 = canonical frozen V6 env; >2 collects multi-scoop low-pile trips).",
    )
    parser.add_argument(
        "--dagger-student-socket",
        type=Path,
        default=None,
        help="Optional Unix socket of CPU ACT student server to run interactive HG-DAgger labeled by the RL teacher.",
    )
    parser.add_argument("--dagger-stall-step", type=int, default=90)
    parser.add_argument("--dagger-entry-min-dx", type=float, default=1.15)
    parser.add_argument("--dagger-late-stall-step", type=int, default=240)
    parser.add_argument("--dagger-pre-takeover-keep", type=int, default=0)
    parser.add_argument("--granule-mass-kg", type=float, default=None)
    parser.add_argument("--granule-static-friction", type=float, default=None)
    parser.add_argument("--granule-dynamic-friction", type=float, default=None)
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
    if args.dagger_student_socket is not None and args.teacher_rl_run_dir is None:
        raise ValueError("--dagger-student-socket requires --teacher-rl-run-dir as the labeling teacher.")
    if int(args.cycles) < 2:
        raise ValueError("--cycles must be >= 2.")

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    exit_code = 0
    student_conn: socket.socket | None = None
    try:
        import gymnasium as gym
        import torch

        from scripts.build_two_scoop_assets import audit_two_scoop_assets
        from wheel_loader_task import TWO_SCOOP_VISION_TASK_ID
        import wheel_loader_task.hierarchical_transfer_planner as htp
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
            TwoScoopVisionEnv,
            TwoScoopVisionEnvCfg,
        )

        multi_cycle_mode = int(args.cycles) > 2
        if multi_cycle_mode:
            from wheel_loader_task.two_scoop_transfer_contract import TripContract
            from wheel_loader_task.wheel_loader_granular_multicycle_env import (
                WheelLoaderGranularMultiCycleEnv,
            )

            def _multi_cycle_trip_contract(trip_index: int) -> TripContract:
                if trip_index == 1:
                    return TripContract(trip=1, min_loaded=6, min_delivered_same_id=5, max_residual=4)
                return TripContract(trip=trip_index, min_loaded=4, min_delivered_same_id=2, max_residual=2)

            htp.trip_contract = _multi_cycle_trip_contract

            class _ContinuousVisionCollectEnv(TwoScoopVisionEnv):
                supported_cycle_slots = tuple(range(1, max(12, int(args.cycles) + 2)))

                def __init__(self, cfg, **kwargs):
                    WheelLoaderGranularMultiCycleEnv.__init__(self, cfg, **kwargs)
                    self._stable_delivery_steps = torch.zeros_like(self._delivered, dtype=torch.long)
                    self.policy_camera = self.scene["policy_camera"]
                    self._last_camera_frame = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
                    self._camera_timestamp_s = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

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

        dagger_student_hello: dict[str, Any] | None = None
        if args.dagger_student_socket is not None:
            student_conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            student_conn.settimeout(120.0)
            student_conn.connect(str(args.dagger_student_socket.resolve()))
            dagger_student_hello = ipc_request(student_conn, {"command": "hello"})
            if dagger_student_hello.get("frozen_contract_sha256") != frozen_contract_sha256():
                raise ValueError(
                    "DAgger student checkpoint contract mismatch: "
                    f"{dagger_student_hello.get('frozen_contract_sha256')} != {frozen_contract_sha256()}."
                )
            if str(dagger_student_hello.get("state_layout", STATE_LAYOUT_V1)) != args.state_layout:
                raise ValueError(
                    f"DAgger student state_layout={dagger_student_hello.get('state_layout')!r} "
                    f"does not match collector --state-layout={args.state_layout!r}."
                )
            print(
                f"[collect] interactive DAgger enabled: student_ckpt={dagger_student_hello['checkpoint_sha256'][:12]} "
                f"mode={dagger_student_hello['mode']} cycles={args.cycles} "
                f"stall_step={args.dagger_stall_step} entry_min_dx={args.dagger_entry_min_dx} "
                f"late_stall_step={args.dagger_late_stall_step} keep_pre={args.dagger_pre_takeover_keep}",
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
        if (
            args.granule_mass_kg is not None
            or args.granule_static_friction is not None
            or args.granule_dynamic_friction is not None
        ):
            from copy import deepcopy
            import isaaclab.sim as sim_utils

            for obj_cfg in cfg.scene.payload_cubes.rigid_objects.values():
                obj_cfg.spawn = deepcopy(obj_cfg.spawn)
                if args.granule_mass_kg is not None:
                    obj_cfg.spawn.mass_props = sim_utils.MassPropertiesCfg(mass=float(args.granule_mass_kg))
                if (
                    args.granule_static_friction is not None
                    or args.granule_dynamic_friction is not None
                ):
                    mat = deepcopy(obj_cfg.spawn.physics_material)
                    if args.granule_static_friction is not None:
                        mat.static_friction = float(args.granule_static_friction)
                    if args.granule_dynamic_friction is not None:
                        mat.dynamic_friction = float(args.granule_dynamic_friction)
                    obj_cfg.spawn.physics_material = mat
            if args.granule_mass_kg is not None:
                cfg.particle_mass_kg = float(args.granule_mass_kg)
        if multi_cycle_mode:
            cfg.target_cycles = int(args.cycles)
            cfg.episode_length_s = float(max(300.0, 95.0 * int(args.cycles)))
            env = _ContinuousVisionCollectEnv(cfg=cfg)
            task = env
        else:
            env = gym.make(TWO_SCOOP_VISION_TASK_ID, cfg=cfg)
            task = env.unwrapped

        if (
            args.granule_mass_kg is not None
            or args.granule_static_friction is not None
            or args.granule_dynamic_friction is not None
        ):
            rb_mass = float(task.cubes.data.body_mass.torch.mean().item())
            mats_raw = task.cubes.root_view.get_material_properties()
            rb_mats = np.asarray(mats_raw.numpy() if hasattr(mats_raw, "numpy") else mats_raw, dtype=np.float32)
            rb_sf = float(rb_mats[..., 0].mean())
            rb_df = float(rb_mats[..., 1].mean())
            print(
                f"[collect] Verified granule physics: mass={rb_mass:.2f} kg, sf={rb_sf:.2f}, df={rb_df:.2f}",
                flush=True,
            )
            if args.granule_mass_kg is not None and abs(rb_mass - float(args.granule_mass_kg)) > 0.05:
                raise RuntimeError(f"Granule mass override failed: got {rb_mass:.3f} vs {args.granule_mass_kg}")
            if args.granule_static_friction is not None and abs(rb_sf - float(args.granule_static_friction)) > 0.02:
                raise RuntimeError(f"Granule sf override failed: got {rb_sf:.3f} vs {args.granule_static_friction}")
            if args.granule_dynamic_friction is not None and abs(rb_df - float(args.granule_dynamic_friction)) > 0.02:
                raise RuntimeError(f"Granule df override failed: got {rb_df:.3f} vs {args.granule_dynamic_friction}")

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
                if args.dagger_student_socket is not None:
                    # 50% exact canonical 7.56m entry (where entry-mouth hesitation occurs) + 50% jitter diversity.
                    jitter = 0.0 if (seed % 2 == 0) else float(rng.uniform(-args.entry_jitter_m, args.entry_jitter_m))
                elif args.state_layout == STATE_LAYOUT_V2:
                    # Continuous entry-distance diversity on non-multiples of 4 so pure
                    # odometry cannot memorize a single fixed stop distance without vision.
                    jitter = 0.0 if (seed % 4 == 0) else float(rng.uniform(-args.entry_jitter_m, args.entry_jitter_m))
                else:
                    jitter = float(rng.uniform(-args.entry_jitter_m, args.entry_jitter_m)) if (seed % 2 == 1) else 0.0
            else:
                jitter = 0.0
            planner_cfg = FixedPlannerConfig(
                source_entry_cut_target_x_m=round(7.56 + jitter, 3),
                target_cycles=int(args.cycles),
                episode_budget_s=float(cfg.episode_length_s),
            )

            preview_for_seed = (
                args.preview_dir / f"seed_{seed}"
                if (args.preview_dir is not None and idx_s == 0)
                else None
            )
            dagger_provider: DAggerActionProvider | None = None
            if rl_teacher_predict is not None:
                teacher_provider = PrivilegedRLActionProvider(
                    task,
                    rl_teacher_predict,
                    stable_hold_s=float(args.teacher_stable_hold_s),
                    action_repeat=rl_teacher_action_repeat,
                )
                if student_conn is not None:
                    dagger_provider = DAggerActionProvider(
                        task,
                        teacher_provider,
                        student_conn,
                        entry_stall_step=int(args.dagger_stall_step),
                        entry_min_dx_m=float(args.dagger_entry_min_dx),
                        late_stall_step=int(args.dagger_late_stall_step),
                        lift_boom_threshold_rad=float(args.teacher_lift_boom_threshold_rad),
                    )
                    inner_skill = LearnedScoopSkillAdapter(
                        task,
                        dagger_provider.act,
                        skill_name=f"dagger_rl_{args.teacher_rl_run_dir.name}",
                        observation_fn=dagger_provider.observe,
                        policy_reset_fn=dagger_provider.reset,
                        lift_boom_threshold_rad=float(args.teacher_lift_boom_threshold_rad),
                        stable_hold_s=float(args.teacher_stable_hold_s),
                    )
                else:
                    inner_skill = LearnedScoopSkillAdapter(
                        task,
                        teacher_provider.act,
                        skill_name=f"rl_teacher_{args.teacher_rl_run_dir.name}",
                        observation_fn=teacher_provider.observe,
                        policy_reset_fn=teacher_provider.reset,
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
                dagger_provider=dagger_provider,
                dagger_pre_takeover_keep=int(args.dagger_pre_takeover_keep),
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
            delivered_by_trip = {
                int(rec["trip"]): int(len(rec["new_delivered_ids"]))
                for rec in summary.get("trip_records", [])
            }
            if multi_cycle_mode:
                verdict_by_trip = {}
                for rec in summary.get("trip_records", []):
                    t_idx = int(rec["trip"])
                    c = htp.trip_contract(t_idx)
                    loaded_n = len(rec.get("loaded_particle_ids", ()))
                    same_deliv_n = len(rec.get("same_id_delivered_ids", ()))
                    resid_n = int(rec.get("residual_count", 0))
                    verdict_by_trip[t_idx] = bool(
                        loaded_n >= c.min_loaded
                        and same_deliv_n >= c.min_delivered_same_id
                        and resid_n <= c.max_residual
                    )
                episode_passed = bool(
                    str(summary.get("stage")) == "complete"
                    and len(summary.get("trip_records", [])) >= int(args.cycles)
                    and all(verdict_by_trip.get(t, False) for t in range(1, int(args.cycles) + 1))
                    and safety_ok
                )
                total_unique_deliv = len(
                    {
                        int(pid)
                        for r in summary.get("trip_records", [])
                        for pid in r.get("new_delivered_ids", ())
                    }
                )
            else:
                episode_passed = bool(summary["passed"]) and safety_ok
                verdict_by_trip = {
                    int(v["trip"]): bool(v["passed"])
                    for v in summary.get("evaluation", {}).get("trip_verdicts", [])
                }
                total_unique_deliv = int(summary["evaluation"]["total_unique_delivered"])

            kept = 0
            takeovers_in_seed: list[str] = []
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
                rec_entry = {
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
                if dagger_provider is not None:
                    rec_entry["dagger_takeover_step"] = win["dagger_takeover_step"]
                    rec_entry["dagger_takeover_reason"] = win["dagger_takeover_reason"]
                    rec_entry["dagger_raw_steps"] = int(win["raw_steps"])
                    rec_entry["dagger_trimmed_frames"] = int(win["dagger_trimmed_frames"])
                    if win["dagger_takeover_step"] is not None:
                        takeovers_in_seed.append(
                            f"T{trip}:{win['dagger_takeover_reason']}@{win['dagger_takeover_step']}"
                        )
                existing_records.append(rec_entry)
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
                    "privileged_rl_dagger"
                    if dagger_provider is not None
                    else ("privileged_rl_teacher" if rl_teacher_predict is not None else "rule_expert")
                ),
                "teacher_checkpoint": rl_teacher_ckpt_str,
                "dagger_student_checkpoint_sha256": (
                    dagger_student_hello["checkpoint_sha256"] if dagger_student_hello is not None else None
                ),
                "cycles_per_seed": int(args.cycles),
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
            takeover_info = f" takeovers={takeovers_in_seed}" if takeovers_in_seed else ""
            print(
                f"[seed={seed}] passed={episode_passed} deliv={total_unique_deliv} "
                f"kept_windows={kept} jitter={jitter:+.2f}m total_eps={len(existing_records)} "
                f"wall={wall_s:.1f}s elapsed={time.perf_counter() - t_start_all:.1f}s{takeover_info}{fail_info}",
                flush=True,
            )

        env.close()
    except Exception:
        traceback.print_exc()
        exit_code = 1
    finally:
        if student_conn is not None:
            try:
                ipc_request(student_conn, {"command": "shutdown"})
            except Exception:
                pass
            student_conn.close()
        simulation_app.close()
    if exit_code != 0:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
