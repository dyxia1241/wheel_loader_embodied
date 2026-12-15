"""Evaluate Stage-1 Privileged-State RL Local Scoop Teacher on the frozen 5-seed benchmark.

Plugs the trained privileged RL actor DIRECTLY into the unmodified frozen
``TwoScoopTransferEnv`` + ``FixedTransferPlanner`` via ``LearnedScoopSkillAdapter``,
testing exact closed-loop two-trip performance on unseen seeds (42..46) with
zero rule or contract changes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="RL training output directory")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Explicit model_*.pt or actor_jit.pt")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument(
        "--cycles",
        type=int,
        default=2,
        help="Target cycles per episode (2 = frozen 2-scoop benchmark; >2 = multi-scoop stress check).",
    )
    parser.add_argument(
        "--episode-length-s",
        type=float,
        default=None,
        help="Optional episode duration budget override when --cycles > 2.",
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--policy-device", type=str, default="cuda:0")
    parser.add_argument("--granule-mass-kg", type=float, default=None)
    parser.add_argument("--granule-static-friction", type=float, default=None)
    parser.add_argument("--granule-dynamic-friction", type=float, default=None)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    args.enable_cameras = False
    return args


def _load_rl_actor(run_dir: Path, checkpoint: Path | None, device: str):
    """Load deterministic inference callable ``obs[1, 42] -> action[1, 4]``."""
    import torch
    from tensordict import TensorDict

    meta_path = run_dir / "train_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    if checkpoint is None:
        jit_candidate = run_dir / "actor_jit.pt"
        if jit_candidate.exists():
            checkpoint = jit_candidate
        else:
            pts = sorted(run_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
            if not pts:
                raise FileNotFoundError(f"No model_*.pt or actor_jit.pt found in {run_dir}")
            checkpoint = pts[-1]

    policy_max_abs_steer_action = float(meta.get("policy_max_abs_steer_action", 1.0))
    policy_min_boom_action = float(meta.get("policy_min_boom_action", -1.0))
    policy_max_boom_action = float(meta.get("policy_max_boom_action", 1.0))
    policy_min_bucket_action = float(meta.get("policy_min_bucket_action", -1.0))
    policy_min_bucket_action_later = float(
        meta.get("policy_min_bucket_action_later", policy_min_bucket_action)
    )
    policy_max_bucket_action = float(meta.get("policy_max_bucket_action", 1.0))

    def _apply_policy_envelope(out: torch.Tensor, *, later_trip: bool = False) -> torch.Tensor:
        out = torch.clamp(out, -1.0, 1.0)
        out[..., 1] = out[..., 1].clamp(min=-policy_max_abs_steer_action, max=policy_max_abs_steer_action)
        out[..., 2] = out[..., 2].clamp(min=policy_min_boom_action, max=policy_max_boom_action)
        min_bkt = policy_min_bucket_action_later if later_trip else policy_min_bucket_action
        out[..., 3] = out[..., 3].clamp(min=min_bkt, max=policy_max_bucket_action)
        return out

    if checkpoint.name.endswith("jit.pt"):
        module = torch.jit.load(str(checkpoint), map_location=device)
        module.eval()

        def _predict_jit(obs: torch.Tensor, *, later_trip: bool = False) -> torch.Tensor:
            with torch.no_grad():
                return _apply_policy_envelope(module(obs.to(device)), later_trip=later_trip)

        return _predict_jit, str(checkpoint), meta

    # Load RSL-RL MLPModel directly from a standard RSL-RL checkpoint.
    from rsl_rl.models import MLPModel

    ckpt = torch.load(str(checkpoint), map_location=device, weights_only=False)
    obs_dim = int(meta.get("obs_dim", 42))
    action_dim = int(meta.get("action_dim", 4))
    hidden_dims = list(meta.get("hidden_dims", [256, 256, 128]))
    activation = str(meta.get("activation", "elu"))
    obs_norm = bool(meta.get("obs_normalization", True))

    actor = MLPModel(
        obs=TensorDict({"policy": torch.zeros((1, obs_dim), device=device)}, batch_size=[1]),
        obs_groups={"actor": ["policy"]},
        obs_set="actor",
        output_dim=action_dim,
        hidden_dims=hidden_dims,
        activation=activation,
        obs_normalization=obs_norm,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.5},
    ).to(device)

    state_dict = ckpt.get("actor_state_dict") or ckpt.get("model_state_dict")
    if state_dict is None:
        raise KeyError(f"Checkpoint {checkpoint} missing actor_state_dict/model_state_dict.")
    missing, unexpected = actor.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Actor checkpoint mismatch for {checkpoint}: missing={missing}, unexpected={unexpected}"
        )
    actor.eval()

    def _predict_mlp(obs: torch.Tensor, *, later_trip: bool = False) -> torch.Tensor:
        with torch.no_grad():
            td = TensorDict({"policy": obs.to(device)}, batch_size=[obs.shape[0]])
            out = actor.act_inference(td) if hasattr(actor, "act_inference") else actor(td)
            return _apply_policy_envelope(out, later_trip=later_trip)

    return _predict_mlp, str(checkpoint), meta


class PrivilegedRLActionProvider:
    """Adapter bridging the 42-D privileged RL actor into LearnedScoopSkillAdapter."""

    def __init__(
        self,
        task: Any,
        predict_fn,
        *,
        stable_hold_s: float = 0.50,
        action_repeat: int = 3,
    ) -> None:
        import torch
        from wheel_loader_task.two_scoop_local_rl_obs import VectorizedEntryOdometry

        self.task = task
        self.predict_fn = predict_fn
        self.action_repeat = max(1, int(action_repeat))
        self.required_hold_steps = max(1, int(round(stable_hold_s / float(task.step_dt))))
        self.entry_odom = VectorizedEntryOdometry(1, task.device)
        self.prev_action = torch.zeros((1, 4), dtype=torch.float32, device=task.device)
        self.held_action = torch.zeros((1, 4), dtype=torch.float32, device=task.device)
        self.max_contained = torch.zeros((1,), dtype=torch.long, device=task.device)
        self.stable_hold_steps = torch.zeros((1,), dtype=torch.long, device=task.device)
        self.required_loaded = torch.full((1,), 6, dtype=torch.long, device=task.device)
        self.max_steps = max(1, int(round(28.0 / float(task.step_dt))))
        self.step_count = 0
        self.last_trace: dict[str, Any] = {}

    def reset(self, context) -> None:
        import torch
        from wheel_loader_task.two_scoop_local_rl_obs import front_heading_yaw_from_quat

        root_local = (
            self.task.loader.data.root_pos_w.torch[:, :2]
            - self.task.scene.env_origins[:, :2]
        )
        front_quat = self.task.loader.data.body_quat_w.torch[:, self.task.front_chassis_body_id]
        front_yaw = front_heading_yaw_from_quat(front_quat)
        self.entry_odom.reset(None, root_local, front_yaw)

        # Initialize prev_action to current joint targets so step 0 matches RL reset.
        joints = self.task.loader.data.joint_pos.torch
        self.prev_action = self.task._targets_to_actions(
            torch.zeros((1,), device=self.task.device),
            joints[:, self.task.boom_joint_ids[0]],
            joints[:, self.task.bucket_joint_ids[0]],
            steering=joints[:, self.task.steering_joint_ids[0]],
        )
        self.held_action = self.prev_action.clone()
        self.max_contained.zero_()
        self.stable_hold_steps.zero_()
        self.required_loaded.fill_(int(context.required_loaded))
        self.max_steps = max(1, int(round(float(context.max_duration_s) / float(self.task.step_dt))))
        self.step_count = 0
        self.last_trace = {
            "trip_index": int(context.trip_index),
            "attempt_index": int(context.attempt_index),
            "max_dx_local_m": 0.0,
            "max_contained": 0,
            "min_lip_clear_m": 1.0,
            "min_boom_cmd": 1.0,
            "max_bucket_cmd": -1.0,
            "end_boom_cmd": 0.0,
            "steps": 0,
        }

    def observe(self, task, context, step_index: int) -> dict[str, Any]:
        return {"task": task, "context": context, "step_index": int(step_index)}

    def act(self, obs_bundle: dict[str, Any]):
        import torch
        from wheel_loader_task.two_scoop_local_rl_obs import (
            HANDOFF_BOOM_RAD,
            compute_bucket_blade_clearance_m,
            extract_privileged_obs_from_task,
        )

        task = obs_bundle["task"]
        step_index = int(obs_bundle["step_index"])
        # Ensure task physics masks are fresh for this step.
        task._compute_task_state()
        remaining_frac = torch.tensor(
            [max(0.0, 1.0 - float(step_index) / float(self.max_steps))],
            dtype=torch.float32,
            device=task.device,
        )
        obs, aux = extract_privileged_obs_from_task(
            task,
            entry_odom=self.entry_odom,
            prev_action=self.prev_action,
            max_contained=self.max_contained,
            required_loaded=self.required_loaded,
            stable_hold_steps=self.stable_hold_steps,
            required_hold_steps=self.required_hold_steps,
            remaining_time_frac=remaining_frac,
        )
        self.max_contained[:] = aux["max_contained_count"]
        meets_handoff = (aux["boom_rad"] >= HANDOFF_BOOM_RAD) & (
            aux["contained_count"] >= self.required_loaded
        )
        self.stable_hold_steps[:] = torch.where(meets_handoff, self.stable_hold_steps + 1, 0)

        if step_index % self.action_repeat == 0:
            later_trip = bool(int(self.required_loaded[0].item()) < 6)
            action = self.predict_fn(obs, later_trip=later_trip).to(
                device=task.device, dtype=torch.float32
            )
            self.held_action = action.clone()
            self.prev_action = action.clone()
        else:
            action = self.held_action.clone()
        self.step_count += 1
        lip_clear = float(compute_bucket_blade_clearance_m(task)[0].item())
        if float(aux["boom_rad"][0].item()) < 0.15:
            self.last_trace["min_lip_clear_m"] = round(
                min(float(self.last_trace["min_lip_clear_m"]), lip_clear), 4
            )
        self.last_trace["min_boom_cmd"] = round(
            min(float(self.last_trace["min_boom_cmd"]), float(action[0, 2].item())), 4
        )
        self.last_trace["max_bucket_cmd"] = round(
            max(float(self.last_trace["max_bucket_cmd"]), float(action[0, 3].item())), 4
        )
        self.last_trace["end_boom_cmd"] = round(float(action[0, 2].item()), 4)
        self.last_trace["max_dx_local_m"] = round(float(aux["max_dx_local"][0].item()), 4)
        self.last_trace["end_dx_local_m"] = round(float(aux["dx_local"][0].item()), 4)
        self.last_trace["end_x_gap_m"] = round(float(aux["front_wheel_x_gap_m"][0].item()), 4)
        self.last_trace["end_steer_rad"] = round(float(aux["steering_rad"][0].item()), 4)
        self.last_trace["max_contained"] = int(self.max_contained[0].item())
        self.last_trace["steps"] = self.step_count
        return action


def main() -> None:
    args = _parse_args()
    launcher = AppLauncher(args)
    simulation_app = launcher.app

    isaaclab_dir = Path(__file__).resolve().parents[1]
    if str(isaaclab_dir) not in sys.path:
        sys.path.insert(0, str(isaaclab_dir))

    import itertools
    import math
    import gymnasium as gym
    import torch
    import wheel_loader_task
    import wheel_loader_task.hierarchical_transfer_planner as htp
    from scripts.build_two_scoop_assets import audit_two_scoop_assets
    from wheel_loader_task.hierarchical_transfer_planner import (
        FixedPlannerConfig,
        FixedTransferPlanner,
    )
    from wheel_loader_task.scoop_skill_interface import LearnedScoopSkillAdapter
    from wheel_loader_task.two_scoop_asset_paths import (
        require_two_scoop_granule_asset,
        require_two_scoop_loader_asset,
    )
    from wheel_loader_task.two_scoop_transfer_contract import (
        FROZEN_EVAL_SEEDS,
        TWO_SCOOP_TRANSFER_TASK_ID,
        TripContract,
        frozen_contract_dict,
        frozen_contract_sha256,
    )
    from wheel_loader_task.two_scoop_transfer_env import TwoScoopTransferEnv
    from wheel_loader_task.two_scoop_transfer_env_cfg import TwoScoopTransferEnvCfg
    from wheel_loader_task.wheel_loader_granular_multicycle_env import (
        WheelLoaderGranularMultiCycleEnv,
    )

    predict_fn, ckpt_path, train_meta = _load_rl_actor(
        args.run_dir, args.checkpoint, args.policy_device
    )
    seeds = tuple(int(s) for s in (args.seeds or FROZEN_EVAL_SEEDS))
    contract_hash = frozen_contract_sha256()
    stress_mode = int(args.cycles) > 2
    if stress_mode:
        def _stress_trip_contract(trip_index: int) -> TripContract:
            if trip_index == 1:
                return TripContract(trip=1, min_loaded=6, min_delivered_same_id=5, max_residual=4)
            return TripContract(trip=trip_index, min_loaded=4, min_delivered_same_id=2, max_residual=2)

        htp.trip_contract = _stress_trip_contract

        class _ContinuousTransferStressEnv(TwoScoopTransferEnv):
            supported_cycle_slots = tuple(range(1, max(12, int(args.cycles) + 2)))

            def __init__(self, cfg: TwoScoopTransferEnvCfg, **kwargs) -> None:
                WheelLoaderGranularMultiCycleEnv.__init__(self, cfg, **kwargs)
                self._stable_delivery_steps = torch.zeros_like(self._delivered, dtype=torch.long)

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

    env_cfg = TwoScoopTransferEnvCfg()
    env_cfg.seed = int(seeds[0])
    env_cfg.sim.device = "cuda:0"
    if (
        args.granule_mass_kg is not None
        or args.granule_static_friction is not None
        or args.granule_dynamic_friction is not None
    ):
        from copy import deepcopy
        import isaaclab.sim as sim_utils

        for obj_cfg in env_cfg.scene.payload_cubes.rigid_objects.values():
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
            env_cfg.particle_mass_kg = float(args.granule_mass_kg)
    if stress_mode:
        env_cfg.target_cycles = int(args.cycles)
        env_cfg.episode_length_s = float(args.episode_length_s or max(300.0, 95.0 * int(args.cycles)))
        env = _ContinuousTransferStressEnv(cfg=env_cfg)
        task = env
    else:
        env = gym.make(TWO_SCOOP_TRANSFER_TASK_ID, cfg=env_cfg)
        task = env.unwrapped

    if (
        args.granule_mass_kg is not None
        or args.granule_static_friction is not None
        or args.granule_dynamic_friction is not None
    ):
        rb_mass = float(task.cubes.data.body_mass.torch.mean().item())
        mats_raw = task.cubes.root_view.get_material_properties()
        import numpy as _np
        rb_mats = _np.asarray(mats_raw.numpy() if hasattr(mats_raw, "numpy") else mats_raw, dtype=_np.float32)
        rb_sf = float(rb_mats[..., 0].mean())
        rb_df = float(rb_mats[..., 1].mean())
        print(
            f"[eval_rl] Verified granule physics: mass={rb_mass:.2f} kg, sf={rb_sf:.2f}, df={rb_df:.2f}",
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
        dtype=torch.float32,
        device=task.device,
    )

    action_repeat = int(train_meta.get("action_repeat_at_30hz", 3))
    provider = PrivilegedRLActionProvider(
        task, predict_fn, stable_hold_s=0.50, action_repeat=action_repeat
    )

    per_seed_reports: list[dict[str, Any]] = []
    t0_all = time.perf_counter()

    for seed in seeds:
        t0 = time.perf_counter()
        scoop_attempts_log: list[dict[str, Any]] = []
        current_ctx: dict[str, Any] = {}

        def _on_reset(ctx) -> None:
            current_ctx["trip"] = int(ctx.trip_index)
            current_ctx["attempt"] = int(ctx.attempt_index)
            current_ctx["required_loaded"] = int(ctx.required_loaded)
            provider.reset(ctx)

        skill = LearnedScoopSkillAdapter(
            task,
            policy_fn=provider.act,
            skill_name="privileged_rl_teacher_v1",
            observation_fn=provider.observe,
            policy_reset_fn=_on_reset,
            lift_boom_threshold_rad=0.28,
            stable_hold_s=0.50,
        )

        orig_step = skill.step

        def _wrapped_step(step_index: int):
            action, result = orig_step(step_index)
            if result is not None:
                scoop_attempts_log.append(
                    {
                        "trip": int(current_ctx.get("trip", 0)),
                        "attempt": int(current_ctx.get("attempt", 0)),
                        "required_loaded": int(current_ctx.get("required_loaded", 0)),
                        "accepted": bool(result.accepted),
                        "reason": str(result.reason),
                        "loaded_count": int(len(result.loaded_particle_ids)),
                        "steps": int(result.steps),
                        "duration_s": round(float(result.duration_s), 2),
                        "max_dx_local_m": float(provider.last_trace.get("max_dx_local_m", 0.0)),
                        "end_dx_local_m": float(provider.last_trace.get("end_dx_local_m", 0.0)),
                        "end_x_gap_m": float(provider.last_trace.get("end_x_gap_m", 0.0)),
                        "end_steer_rad": float(provider.last_trace.get("end_steer_rad", 0.0)),
                        "min_lip_clear_m": float(provider.last_trace.get("min_lip_clear_m", 0.0)),
                        "min_boom_cmd": float(provider.last_trace.get("min_boom_cmd", 0.0)),
                        "max_bucket_cmd": float(provider.last_trace.get("max_bucket_cmd", 0.0)),
                        "end_boom_cmd": float(provider.last_trace.get("end_boom_cmd", 0.0)),
                        "max_contained": int(provider.last_trace.get("max_contained", 0)),
                    }
                )
            return action, result

        skill.step = _wrapped_step  # type: ignore[method-assign]

        planner_cfg = (
            FixedPlannerConfig(
                target_cycles=int(args.cycles),
                episode_budget_s=float(env_cfg.episode_length_s),
            )
            if stress_mode
            else FixedPlannerConfig()
        )
        planner = FixedTransferPlanner(
            task,
            skill,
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
                        "state_valid": bool(task._task_state_valid[0]),
                    }
                )
            return term, trunc

        task._get_dones = _spy_get_dones  # type: ignore[method-assign]
        try:
            with torch.inference_mode():
                env.reset(seed=int(seed))
                while not planner.is_done:
                    action = planner.step()
                    if action is None:
                        break
                    _, _, terminated, truncated, _ = env.step(action)
                    if bool(terminated[0]) or bool(truncated[0]):
                        planner.step()
                        break
        finally:
            task._get_dones = orig_get_dones  # type: ignore[method-assign]

        summary = planner.summary()
        wall_s = round(time.perf_counter() - t0, 2)
        ev = summary["evaluation"]
        safety_flags = dict(summary["safety_flags"])
        failure_reason = summary.get("failure_reason")
        if pre_reset_done:
            for k in ("wheel_material_contact_violation", "hopper_safety_violation", "out_of_bounds"):
                if pre_reset_done.get(k):
                    safety_flags[k] = True
            if failure_reason is None and not bool(summary["passed"]):
                if safety_flags.get("wheel_material_contact_violation"):
                    failure_reason = f"wheel_material_contact_violation@{pre_reset_done['stage']}"
                elif safety_flags.get("hopper_safety_violation"):
                    failure_reason = f"hopper_safety_violation@{pre_reset_done['stage']}"
                elif safety_flags.get("out_of_bounds"):
                    failure_reason = f"out_of_bounds@{pre_reset_done['stage']}"
                elif pre_reset_done.get("truncated"):
                    failure_reason = f"episode_timeout@{pre_reset_done['stage']}"
        if stress_mode:
            trip_verdicts = []
            for r in summary.get("trip_records", []):
                t_idx = int(r["trip"])
                c = htp.trip_contract(t_idx)
                loaded_n = int(len(r["loaded_particle_ids"]))
                same_n = int(len(r["same_id_delivered_ids"]))
                new_n = int(len(r["new_delivered_ids"]))
                resid_n = int(r["residual_count"])
                reasons: list[str] = []
                if loaded_n < c.min_loaded:
                    reasons.append(f"loaded<{c.min_loaded}")
                if same_n < c.min_delivered_same_id:
                    reasons.append(f"same_id_delivered<{c.min_delivered_same_id}")
                if resid_n > c.max_residual:
                    reasons.append(f"residual>{c.max_residual}")
                trip_verdicts.append(
                    {
                        "trip": t_idx,
                        "loaded_count": loaded_n,
                        "new_delivered_count": new_n,
                        "same_id_delivered_count": same_n,
                        "residual_count": resid_n,
                        "lost_earlier_count": 0,
                        "passed": len(reasons) == 0,
                        "reasons": reasons,
                    }
                )
            total_unique_delivered = len(
                {
                    int(pid)
                    for r in summary.get("trip_records", [])
                    for pid in r.get("new_delivered_ids", ())
                }
            )
            seed_passed = bool(
                str(summary.get("stage")) == "complete"
                and len(trip_verdicts) >= int(args.cycles)
                and all(bool(v["passed"]) for v in trip_verdicts)
                and not any(safety_flags.values())
            )
        else:
            trip_verdicts = ev["trip_verdicts"]
            total_unique_delivered = int(ev["total_unique_delivered"])
            seed_passed = bool(summary["passed"]) and not any(safety_flags.values())

        entry = {
            "seed": int(seed),
            "passed": seed_passed,
            "stage": str(summary.get("stage")),
            "failure_reason": failure_reason,
            "sim_time_s": round(float(summary["elapsed_s"]), 2),
            "wall_s": wall_s,
            "total_unique_delivered": total_unique_delivered,
            "trip_verdicts": trip_verdicts,
            "safety_flags": safety_flags,
            "scoop_attempts": scoop_attempts_log,
            "trip_records": [
                {
                    "trip": int(r["trip"]),
                    "loaded_count": int(len(r["loaded_particle_ids"])),
                    "new_delivered_count": int(len(r["new_delivered_ids"])),
                    "same_id_delivered_count": int(len(r["same_id_delivered_ids"])),
                    "residual_count": int(r["residual_count"]),
                    "scoop_attempts": int(r["scoop_attempts"]),
                    "redump_attempts": int(r["redump_attempts"]),
                    "trip_seconds": float(r["trip_seconds"]),
                }
                for r in summary.get("trip_records", [])
            ],
        }
        per_seed_reports.append(entry)
        print(
            f"[seed={seed}] passed={entry['passed']} "
            f"delivered={entry['total_unique_delivered']} "
            f"trips={len(entry['trip_records'])} "
            f"fail={entry['failure_reason']} "
            f"safety={entry['safety_flags']} "
            f"wall={wall_s}s",
            flush=True,
        )

    passed_count = sum(1 for r in per_seed_reports if r["passed"])
    trip1_pass = sum(
        1
        for r in per_seed_reports
        if r["trip_verdicts"] and bool(r["trip_verdicts"][0].get("passed", False))
    )
    trip1_first_try = sum(
        1
        for r in per_seed_reports
        if any(a["trip"] == 1 and a["attempt"] == 1 and a["accepted"] for a in r["scoop_attempts"])
    )
    avg_delivered = sum(r["total_unique_delivered"] for r in per_seed_reports) / max(
        1, len(per_seed_reports)
    )
    safety_violations = sum(
        1 for r in per_seed_reports if any(r["safety_flags"].values())
    )

    report = {
        "schema": "wheel_loader_two_scoop_local_rl_eval_v1",
        "frozen_contract_sha256": contract_hash,
        "frozen_contract": frozen_contract_dict(),
        "run_dir": str(args.run_dir),
        "checkpoint": ckpt_path,
        "privileged_features_received": True,
        "action_repeat_at_30hz": action_repeat,
        "seeds": list(seeds),
        "passed_count": passed_count,
        "total_seeds": len(per_seed_reports),
        "pass_rate": round(passed_count / max(1, len(per_seed_reports)), 4),
        "trip1_pass_count": trip1_pass,
        "trip1_first_try_count": trip1_first_try,
        "avg_total_delivered": round(avg_delivered, 2),
        "safety_violation_seeds": safety_violations,
        "total_wall_time_s": round(time.perf_counter() - t0_all, 2),
        "train_meta": {
            "num_envs": train_meta.get("num_envs"),
            "max_iterations": train_meta.get("max_iterations"),
            "obs_dim": train_meta.get("obs_dim"),
            "decimation": train_meta.get("decimation"),
            "action_repeat_at_30hz": train_meta.get("action_repeat_at_30hz"),
        },
        "per_seed": per_seed_reports,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "per_seed"},
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
