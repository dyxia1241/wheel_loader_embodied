#!/usr/bin/env python3
"""Closed-loop Stage 3A stress evaluation for the unchanged Stage 2D ACT policy.

Evaluates one or more pre-registered Stage 3A stress profiles under the exact frozen
V6 two-scoop acceptance contract (`seeds 42..46`, zero threshold overrides) without
modifying the frozen baseline evaluator `eval_two_scoop_act.py`.

Runtime-only profiles (latency, odometry slip) share a single Isaac Sim launch cleanly.
USD scene/physics profiles (lighting, camera pose, granule friction/mass, pile offset)
each run in a dedicated clean Isaac Sim process so PhysX materials and lights are never stale.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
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

ISAACLAB_DIR = Path(__file__).resolve().parents[1]
if str(ISAACLAB_DIR) not in sys.path:
    sys.path.insert(0, str(ISAACLAB_DIR))

from lerobot_bridge.act_ipc import request as ipc_request
from two_scoop_act import STATE_LAYOUT_V1, STATE_LAYOUT_V2
from wheel_loader_task.scoop_skill_interface import (
    LearnedScoopSkillAdapter,
    ScoopSkillContext,
)
from wheel_loader_task.stage3_stress_suite import (
    DelayPipeline,
    NoisyEntryLocalOdometryTracker,
    STAGE3A_PROFILES_BY_NAME,
    Stage3AStressProfile,
    apply_stage3a_profile_to_env_cfg,
    get_stage3a_profile,
    stage3a_suite_sha256,
)
from wheel_loader_task.two_scoop_transfer_contract import (
    FROZEN_EVAL_SEEDS,
    frozen_contract_dict,
    frozen_contract_sha256,
)


def parse_args() -> argparse.Namespace:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument(
        "--profiles",
        type=str,
        nargs="+",
        required=True,
        choices=list(STAGE3A_PROFILES_BY_NAME.keys()),
        help="One USD profile OR one-or-more runtime-only (latency/odom) profiles.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where `<profile>.json` reports will be saved.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(FROZEN_EVAL_SEEDS))
    parser.add_argument("--lift-boom-threshold-rad", type=float, default=0.28)
    parser.add_argument("--stable-hold-s", type=float, default=0.50)
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(headless=True, enable_cameras=True, device="cuda:0", livestream=0)
    return parser.parse_args()


def _to_numpy(arr: Any) -> np.ndarray:
    """Convert ProxyArray, torch.Tensor, Warp array, or ndarray to float64 numpy array."""
    if hasattr(arr, "torch"):
        arr = arr.torch
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy().astype(np.float64)
    if hasattr(arr, "numpy"):
        return np.asarray(arr.numpy(), dtype=np.float64)
    return np.asarray(arr, dtype=np.float64)


def _probe_live_scene(task: Any, profile: Stage3AStressProfile) -> dict[str, Any]:
    """Read live PhysX/USD/camera/pile telemetry right after reset to verify perturbations."""
    info: dict[str, Any] = {}

    # 1. Live stone masses (kg)
    try:
        m_np = _to_numpy(task.cubes.data.body_mass).reshape(-1)
        info["granule_mass_kg_mean"] = round(float(np.mean(m_np)), 4)
        info["granule_mass_kg_min"] = round(float(np.min(m_np)), 4)
        info["granule_mass_kg_max"] = round(float(np.max(m_np)), 4)
    except Exception as exc:
        info["mass_probe_error"] = str(exc)

    # 2. Live stone PhysX friction (via root_view or USD MaterialAPI fallback)
    try:
        rv = getattr(task.cubes, "root_view", None)
        if rv is not None and hasattr(rv, "get_material_properties"):
            mat_np = _to_numpy(rv.get_material_properties()).reshape(-1, 3)
            info["granule_static_friction_mean"] = round(float(np.mean(mat_np[:, 0])), 4)
            info["granule_dynamic_friction_mean"] = round(float(np.mean(mat_np[:, 1])), 4)
            info["granule_restitution_mean"] = round(float(np.mean(mat_np[:, 2])), 4)
    except Exception as exc:
        info["friction_probe_error"] = str(exc)

    if "granule_static_friction_mean" not in info:
        try:
            import omni.usd

            stage = omni.usd.get_context().get_stage()
            sf_vals, df_vals = [], []
            for prim in stage.Traverse():
                pstr = str(prim.GetPath())
                if "/env_0/Payload" in pstr or "Granule" in pstr or "physicsMaterial" in pstr:
                    sf_attr = prim.GetAttribute("physics:staticFriction")
                    df_attr = prim.GetAttribute("physics:dynamicFriction")
                    if sf_attr and sf_attr.IsValid() and sf_attr.Get() is not None:
                        sf_vals.append(float(sf_attr.Get()))
                    if df_attr and df_attr.IsValid() and df_attr.Get() is not None:
                        df_vals.append(float(df_attr.Get()))
            if sf_vals:
                info["granule_static_friction_usd_mean"] = round(float(np.mean(sf_vals)), 4)
            if df_vals:
                info["granule_dynamic_friction_usd_mean"] = round(float(np.mean(df_vals)), 4)
        except Exception as exc:
            info["friction_usd_probe_error"] = str(exc)

    # 3. Live post-reset stone pile XY bounds & centroid (env-local)
    try:
        pos_w = _to_numpy(task.cubes.data.body_pos_w)[0]
        origin = _to_numpy(task.scene.env_origins)[0]
        pos_local = pos_w - origin
        info["pile_centroid_xy_m"] = [
            round(float(np.mean(pos_local[:, 0])), 4),
            round(float(np.mean(pos_local[:, 1])), 4),
        ]
        info["pile_x_range_m"] = [
            round(float(np.min(pos_local[:, 0])), 4),
            round(float(np.max(pos_local[:, 0])), 4),
        ]
        info["pile_y_range_m"] = [
            round(float(np.min(pos_local[:, 1])), 4),
            round(float(np.max(pos_local[:, 1])), 4),
        ]
    except Exception as exc:
        info["pile_probe_error"] = str(exc)

    # 4. Live camera world pos relative to loader root
    try:
        cam_pos = _to_numpy(task.policy_camera.data.pos_w)[0]
        root_pos = _to_numpy(task.loader.data.root_pos_w)[0]
        rel = cam_pos - root_pos
        info["camera_rel_loader_pos_m"] = [round(float(v), 4) for v in rel]
    except Exception as exc:
        info["camera_probe_error"] = str(exc)

    # 5. Live USD light intensities
    try:
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        for light_key, prim_suffix in (
            ("dome_light_intensity", "/World/DomeLight"),
            ("key_light_intensity", "/World/KeyLight"),
        ):
            prim = stage.GetPrimAtPath(prim_suffix)
            if prim and prim.IsValid():
                attr = prim.GetAttribute("inputs:intensity")
                if attr and attr.IsValid():
                    info[light_key] = round(float(attr.Get()), 2)
    except Exception as exc:
        info["light_probe_error"] = str(exc)

    # Hard verification assertions so a silent no-op can never slip into the report!
    if profile.dome_intensity is not None and "dome_light_intensity" in info:
        if abs(info["dome_light_intensity"] - profile.dome_intensity) > 5.0:
            raise RuntimeError(
                f"Dome light perturbation did not take effect: expected "
                f"{profile.dome_intensity}, live USD={info['dome_light_intensity']}."
            )
    if profile.key_intensity is not None and "key_light_intensity" in info:
        if abs(info["key_light_intensity"] - profile.key_intensity) > 10.0:
            raise RuntimeError(
                f"Key light perturbation did not take effect: expected "
                f"{profile.key_intensity}, live USD={info['key_light_intensity']}."
            )
    if profile.granule_mass_kg is not None and "granule_mass_kg_mean" in info:
        if abs(info["granule_mass_kg_mean"] - profile.granule_mass_kg) > 0.10:
            raise RuntimeError(
                f"Granule mass perturbation did not take effect: expected "
                f"{profile.granule_mass_kg}, live PhysX={info['granule_mass_kg_mean']}."
            )
    if (
        profile.granule_static_friction is not None
        and "granule_static_friction_mean" in info
    ):
        if abs(info["granule_static_friction_mean"] - profile.granule_static_friction) > 0.03:
            raise RuntimeError(
                f"Granule static friction perturbation did not take effect: expected "
                f"{profile.granule_static_friction}, live PhysX={info['granule_static_friction_mean']}."
            )
    if (
        profile.granule_dynamic_friction is not None
        and "granule_dynamic_friction_mean" in info
    ):
        if abs(info["granule_dynamic_friction_mean"] - profile.granule_dynamic_friction) > 0.03:
            raise RuntimeError(
                f"Granule dynamic friction perturbation did not take effect: expected "
                f"{profile.granule_dynamic_friction}, live PhysX={info['granule_dynamic_friction_mean']}."
            )

    return info


def main() -> None:
    args = parse_args()
    profiles = [get_stage3a_profile(name) for name in args.profiles]
    usd_profiles = [p for p in profiles if p.requires_usd_scene_rebuild]
    if usd_profiles and len(profiles) > 1:
        raise ValueError(
            "USD scene/physics profiles must be evaluated one per Isaac Sim process "
            f"to avoid stale PhysX/material state; got {[p.name for p in profiles]}."
        )

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    exit_code = 0
    conn: socket.socket | None = None
    try:
        import gymnasium as gym
        import torch

        from scripts.build_two_scoop_assets import audit_two_scoop_assets
        from wheel_loader_task import TWO_SCOOP_VISION_TASK_ID
        from wheel_loader_task.hierarchical_transfer_planner import (
            FixedPlannerConfig,
            FixedTransferPlanner,
        )
        from wheel_loader_task.two_scoop_asset_paths import (
            require_two_scoop_granule_asset,
            require_two_scoop_loader_asset,
        )
        from wheel_loader_task.two_scoop_vision_env import TwoScoopVisionEnvCfg

        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.settimeout(120.0)
        conn.connect(str(args.socket.resolve()))
        hello = ipc_request(conn, {"command": "hello"})
        if hello.get("frozen_contract_sha256") != frozen_contract_sha256():
            raise ValueError(
                f"ACT checkpoint contract mismatch: {hello.get('frozen_contract_sha256')} != {frozen_contract_sha256()}."
            )
        policy_mode = str(hello["mode"])
        state_layout = str(hello.get("state_layout", STATE_LAYOUT_V1))
        print(
            f"[stage3a] connected mode={policy_mode} layout={state_layout} "
            f"ckpt={hello['checkpoint_sha256'][:12]} profiles={[p.name for p in profiles]} "
            f"seeds={args.seeds}",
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

        cfg = TwoScoopVisionEnvCfg()
        cfg.seed = int(args.seeds[0])
        cfg.sim.device = args.device
        applied_cfg_meta: dict[str, Any] = {}
        if usd_profiles:
            applied_cfg_meta = apply_stage3a_profile_to_env_cfg(cfg, usd_profiles[0])

        env = gym.make(TWO_SCOOP_VISION_TASK_ID, cfg=cfg)
        task = env.unwrapped

        # If a mass/friction USD profile is requested and PhysX USD spawner didn't override
        # baked USD MassAPI/materials, force-apply via Isaac Lab 3.0 native APIs, then verify.
        if usd_profiles:
            p0 = usd_profiles[0]
            if p0.granule_mass_kg is not None:
                cur_m = task.cubes.data.body_mass.torch
                cur_mean = float(cur_m.mean().item())
                if abs(cur_mean - p0.granule_mass_kg) > 0.10:
                    scale = float(p0.granule_mass_kg) / max(1e-6, cur_mean)
                    new_m = torch.full_like(cur_m, float(p0.granule_mass_kg))
                    task.cubes.set_masses_index(masses=new_m)
                    cur_i = task.cubes.data.body_inertia.torch
                    task.cubes.set_inertias_index(inertias=cur_i * scale)
                    print(
                        f"[stage3a] applied PhysX runtime mass override -> {p0.granule_mass_kg} kg (inertia x{scale:.3f})",
                        flush=True,
                    )
            rv = getattr(task.cubes, "root_view", None)
            if (
                p0.granule_static_friction is not None
                or p0.granule_dynamic_friction is not None
            ) and rv is not None and hasattr(rv, "get_material_properties"):
                cur_mat_np = _to_numpy(rv.get_material_properties())
                sf_cur = float(np.mean(cur_mat_np[..., 0]))
                df_cur = float(np.mean(cur_mat_np[..., 1]))
                need_mat = (
                    (
                        p0.granule_static_friction is not None
                        and abs(sf_cur - p0.granule_static_friction) > 0.03
                    )
                    or (
                        p0.granule_dynamic_friction is not None
                        and abs(df_cur - p0.granule_dynamic_friction) > 0.03
                    )
                )
                if need_mat and hasattr(rv, "set_material_properties"):
                    import warp as wp

                    new_mat = cur_mat_np.astype(np.float32, copy=True)
                    if p0.granule_static_friction is not None:
                        new_mat[..., 0] = float(p0.granule_static_friction)
                    if p0.granule_dynamic_friction is not None:
                        new_mat[..., 1] = float(p0.granule_dynamic_friction)
                    indices = wp.array(
                        np.arange(new_mat.shape[0], dtype=np.int32), device="cpu"
                    )
                    rv.set_material_properties(
                        wp.array(new_mat, device="cpu"), indices
                    )
                    print(
                        f"[stage3a] applied PhysX runtime friction override -> "
                        f"static={p0.granule_static_friction} dynamic={p0.granule_dynamic_friction}",
                        flush=True,
                    )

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
        act_low = torch.full((4,), -1.0, dtype=torch.float32, device=task.device)
        act_high = torch.full((4,), 1.0, dtype=torch.float32, device=task.device)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        first_render_done = False

        for profile in profiles:
            t_prof = time.perf_counter()
            per_seed_results: list[dict[str, Any]] = []
            live_probe: dict[str, Any] = {}
            entry_rgb_means: list[float] = []
            profile_max_dx_err = 0.0
            profile_max_dy_err = 0.0
            profile_max_yaw_err = 0.0
            total_delayed_steps = 0

            for idx_s, seed in enumerate(int(s) for s in args.seeds):
                t_seed = time.perf_counter()
                latest_obs: dict[str, Any] = {"policy": None}
                act_calls = 0
                scoop_attempts_log: list[dict[str, Any]] = []
                current_ctx: dict[str, Any] = {}
                odom_tracker = NoisyEntryLocalOdometryTracker(profile)
                delay_pipe = DelayPipeline(
                    obs_delay_steps=profile.obs_delay_steps,
                    action_delay_steps=profile.action_delay_steps,
                )

                def _root_xy() -> tuple[float, float]:
                    pos = task.loader.data.root_pos_w.torch[0] - task.scene.env_origins[0]
                    return (float(pos[0]), float(pos[1]))

                def _policy_reset(ctx: ScoopSkillContext) -> None:
                    fresh = task.sync_policy_camera()
                    latest_obs["policy"] = fresh["policy"]
                    raw0 = (
                        latest_obs["policy"]["state"][0]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float32, copy=True)
                    )
                    rgb0 = (
                        latest_obs["policy"]["rgb"][0]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.uint8, copy=True)
                    )
                    entry_rgb_means.append(float(rgb0.mean()))
                    attempt_rng_seed = (
                        seed * 10007 + int(ctx.trip_index) * 101 + int(ctx.attempt_index) * 13
                    )
                    if state_layout == STATE_LAYOUT_V2:
                        odom_tracker.reset(
                            _root_xy(),
                            (float(raw0[6]), float(raw0[7])),
                            rng_seed=attempt_rng_seed,
                        )
                        init_state = odom_tracker.build_v2_state(raw0, _root_xy())
                    else:
                        init_state = raw0
                    hold_action = (
                        torch.clamp(task.actions[0], min=act_low, max=act_high)
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float32, copy=True)
                    )
                    delay_pipe.reset(init_state, rgb0, hold_action)
                    current_ctx["trip"] = int(ctx.trip_index)
                    current_ctx["attempt"] = int(ctx.attempt_index)
                    current_ctx["required_loaded"] = int(ctx.required_loaded)
                    ipc_request(conn, {"command": "reset"})

                def _obs_fn(_task, _ctx: ScoopSkillContext, _step: int) -> dict[str, Any]:
                    pol = latest_obs["policy"]
                    if pol is None:
                        pol = task._get_observations()["policy"]
                    return pol

                def _policy_fn(obs: dict[str, Any]) -> torch.Tensor:
                    nonlocal act_calls, total_delayed_steps
                    raw_state = (
                        obs["state"][0]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float32, copy=True)
                    )
                    if state_layout == STATE_LAYOUT_V2:
                        state_np = odom_tracker.build_v2_state(raw_state, _root_xy())
                    else:
                        state_np = raw_state
                    rgb_np = (
                        obs["rgb"][0]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.uint8, copy=True)
                    )
                    obs_state, obs_rgb = delay_pipe.push_and_pop_obs(state_np, rgb_np)
                    resp = ipc_request(
                        conn, {"command": "act", "state": obs_state, "rgb": obs_rgb}
                    )
                    act_calls += 1
                    pol_act = np.clip(
                        np.asarray(resp["action"], dtype=np.float32), -1.0, 1.0
                    )
                    exec_act = delay_pipe.push_and_pop_action(pol_act)
                    if profile.has_latency_perturbation():
                        total_delayed_steps += 1
                    raw = torch.as_tensor(exec_act, dtype=torch.float32, device=task.device)
                    return torch.clamp(raw, min=act_low, max=act_high).unsqueeze(0)

                skill = LearnedScoopSkillAdapter(
                    task,
                    _policy_fn,
                    skill_name=f"act_{policy_mode}_{profile.name}",
                    observation_fn=_obs_fn,
                    policy_reset_fn=_policy_reset,
                    lift_boom_threshold_rad=args.lift_boom_threshold_rad,
                    stable_hold_s=args.stable_hold_s,
                )

                orig_step = skill.step

                def _wrapped_step(step_index: int):
                    nonlocal profile_max_dx_err, profile_max_dy_err, profile_max_yaw_err
                    action, result = orig_step(step_index)
                    if result is not None:
                        task.render_enabled = False
                        profile_max_dx_err = max(
                            profile_max_dx_err, float(odom_tracker.max_abs_dx_err_m)
                        )
                        profile_max_dy_err = max(
                            profile_max_dy_err, float(odom_tracker.max_abs_dy_err_m)
                        )
                        profile_max_yaw_err = max(
                            profile_max_yaw_err, float(odom_tracker.max_abs_yaw_err_rad)
                        )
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
                                "true_entry_dx_max_m": round(float(odom_tracker.true_max_dx_m), 3),
                                "obs_entry_dx_max_m": round(float(odom_tracker.max_dx_m), 3),
                                "max_abs_dx_err_m": round(float(odom_tracker.max_abs_dx_err_m), 4),
                                "max_abs_dy_err_m": round(float(odom_tracker.max_abs_dy_err_m), 4),
                            }
                        )
                    return action, result

                skill.step = _wrapped_step  # type: ignore[method-assign]

                planner = FixedTransferPlanner(
                    task,
                    skill,
                    config=FixedPlannerConfig(),
                    bucket_collisions=bucket_collisions,
                    bucket_radius_m=bucket_radius_m,
                    bucket_corners=bucket_corners,
                )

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
                        task.render_enabled = not first_render_done
                        obs, _ = env.reset(seed=seed)
                        first_render_done = True
                        task.render_enabled = False
                        if idx_s == 0:
                            live_probe = _probe_live_scene(task, profile)
                        latest_obs["policy"] = obs["policy"]
                        while not planner.is_done:
                            action = planner.step()
                            if action is None:
                                break
                            obs, _, terminated, truncated, _ = env.step(action)
                            latest_obs["policy"] = obs["policy"]
                            if bool(terminated[0]) or bool(truncated[0]):
                                planner.step()
                                break
                finally:
                    task._get_dones = orig_get_dones  # type: ignore[method-assign]

                summary = planner.summary()
                wall_s = round(time.perf_counter() - t_seed, 2)
                ev = summary["evaluation"]
                safety_flags = dict(summary["safety_flags"])
                failure_reason = summary.get("failure_reason")
                if pre_reset_done:
                    for k in (
                        "wheel_material_contact_violation",
                        "hopper_safety_violation",
                        "out_of_bounds",
                    ):
                        if pre_reset_done.get(k):
                            safety_flags[k] = True
                    if failure_reason is None and not bool(summary["passed"]):
                        if safety_flags.get("wheel_material_contact_violation"):
                            failure_reason = (
                                f"wheel_material_contact_violation@{pre_reset_done['stage']}"
                            )
                        elif safety_flags.get("hopper_safety_violation"):
                            failure_reason = (
                                f"hopper_safety_violation@{pre_reset_done['stage']}"
                            )
                        elif safety_flags.get("out_of_bounds"):
                            failure_reason = f"out_of_bounds@{pre_reset_done['stage']}"
                        elif pre_reset_done.get("truncated"):
                            failure_reason = f"episode_timeout@{pre_reset_done['stage']}"

                passed_flag = bool(summary["passed"]) and not any(safety_flags.values())
                entry = {
                    "seed": seed,
                    "passed": passed_flag,
                    "completed_cycles": len(summary.get("trip_records", [])),
                    "stage": str(summary.get("stage")),
                    "failure_reason": failure_reason,
                    "sim_time_s": round(float(summary["elapsed_s"]), 2),
                    "wall_s": wall_s,
                    "act_calls": act_calls,
                    "total_unique_delivered": int(ev["total_unique_delivered"]),
                    "trip_verdicts": ev["trip_verdicts"],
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
                per_seed_results.append(entry)
                print(
                    f"[stage3a:{profile.name}] seed={seed} passed={entry['passed']} "
                    f"deliv={entry['total_unique_delivered']} reason={entry['failure_reason']} "
                    f"attempts={len(scoop_attempts_log)} wall={wall_s:.1f}s",
                    flush=True,
                )

            passed_count = sum(1 for r in per_seed_results if r["passed"])
            safety_violations = sum(
                1 for r in per_seed_results if any(r["safety_flags"].values())
            )
            verification = {
                "applied_cfg": applied_cfg_meta if profile.requires_usd_scene_rebuild else {},
                "live_scene_probe_seed0": live_probe,
                "entry_rgb_mean_luminance": (
                    round(float(np.mean(entry_rgb_means)), 2) if entry_rgb_means else None
                ),
                "latency": {
                    "obs_delay_steps": profile.obs_delay_steps,
                    "action_delay_steps": profile.action_delay_steps,
                    "total_delayed_steps": total_delayed_steps,
                },
                "odom_error_peak": {
                    "max_abs_dx_err_m": round(profile_max_dx_err, 4),
                    "max_abs_dy_err_m": round(profile_max_dy_err, 4),
                    "max_abs_yaw_err_rad": round(profile_max_yaw_err, 4),
                },
            }
            if profile.has_odom_perturbation() and profile_max_dx_err < 0.05:
                raise RuntimeError(
                    f"Odometry perturbation {profile.name} produced suspiciously small peak dx error: {profile_max_dx_err}"
                )

            report = {
                "schema": "wheel_loader_stage3a_profile_eval_v1",
                "stage3a_suite_sha256": stage3a_suite_sha256(),
                "profile": asdict(profile),
                "mode": policy_mode,
                "state_layout": state_layout,
                "checkpoint_sha256": hello["checkpoint_sha256"],
                "plan_sha256": hello["plan_sha256"],
                "frozen_contract_sha256": frozen_contract_sha256(),
                "frozen_contract": frozen_contract_dict(),
                "adapter_params": {
                    "lift_boom_threshold_rad": float(args.lift_boom_threshold_rad),
                    "stable_hold_s": float(args.stable_hold_s),
                },
                "perturbation_verification": verification,
                "seeds": [int(s) for s in args.seeds],
                "passed_seeds": passed_count,
                "total_seeds": len(per_seed_results),
                "pass_rate": round(passed_count / max(1, len(per_seed_results)), 4),
                "safety_violation_seeds": safety_violations,
                "avg_unique_delivered": round(
                    float(np.mean([r["total_unique_delivered"] for r in per_seed_results])), 2
                ),
                "total_wall_s": round(time.perf_counter() - t_prof, 2),
                "per_seed": per_seed_results,
            }
            out_path = args.output_dir / f"{profile.name}.json"
            out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(
                f"[stage3a:{profile.name}] SUMMARY pass={passed_count}/{len(per_seed_results)} "
                f"violations={safety_violations} avg_deliv={report['avg_unique_delivered']} "
                f"rgb_mean={verification['entry_rgb_mean_luminance']} saved={out_path}",
                flush=True,
            )

        ipc_request(conn, {"command": "shutdown"})
        env.close()
    except Exception:
        traceback.print_exc()
        exit_code = 1
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        simulation_app.close()
    if exit_code != 0:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
