#!/usr/bin/env python3
"""Closed-loop evaluation of a trained local-scoop ACT policy on frozen V6 seeds.

Connects to `serve_two_scoop_act.py` over a local Unix socket and plugs the ACT policy
directly into `FixedTransferPlanner` via `LearnedScoopSkillAdapter` using the frozen
pre-registered evaluation contract (`seeds 42..46`, zero threshold overrides).
"""

from __future__ import annotations

import argparse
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
from two_scoop_act import (
    EntryLocalOdometryTracker,
    STATE_LAYOUT_V1,
    STATE_LAYOUT_V2,
)
from wheel_loader_task.scoop_skill_interface import (
    LearnedScoopSkillAdapter,
    ScoopSkillContext,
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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(FROZEN_EVAL_SEEDS))
    parser.add_argument("--cycles", type=int, default=2, help="Target cycles per episode (2 = frozen benchmark; >2 = stress test).")
    parser.add_argument("--episode-length-s", type=float, default=None, help="Optional episode time budget override for cycles > 2.")
    parser.add_argument("--lift-boom-threshold-rad", type=float, default=0.28)
    parser.add_argument("--stable-hold-s", type=float, default=0.50)
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(headless=True, enable_cameras=True, device="cuda:0", livestream=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
        import wheel_loader_task.hierarchical_transfer_planner as htp
        from wheel_loader_task.hierarchical_transfer_planner import (
            FixedPlannerConfig,
            FixedTransferPlanner,
        )
        from wheel_loader_task.two_scoop_asset_paths import (
            require_two_scoop_granule_asset,
            require_two_scoop_loader_asset,
        )
        from wheel_loader_task.two_scoop_transfer_contract import TripContract
        from wheel_loader_task.two_scoop_vision_env import TwoScoopVisionEnv, TwoScoopVisionEnvCfg
        from wheel_loader_task.wheel_loader_granular_multicycle_env import (
            WheelLoaderGranularMultiCycleEnv,
        )

        stress_mode = int(args.cycles) > 2
        if stress_mode:
            def _stress_trip_contract(trip_index: int) -> TripContract:
                if trip_index == 1:
                    return TripContract(trip=1, min_loaded=6, min_delivered_same_id=5, max_residual=4)
                return TripContract(trip=trip_index, min_loaded=4, min_delivered_same_id=2, max_residual=2)

            htp.trip_contract = _stress_trip_contract

            class _ContinuousVisionStressEnv(TwoScoopVisionEnv):
                supported_cycle_slots = tuple(range(1, max(12, int(args.cycles) + 2)))

                def __init__(self, cfg: TwoScoopVisionEnvCfg, **kwargs) -> None:
                    WheelLoaderGranularMultiCycleEnv.__init__(self, cfg, **kwargs)
                    self._stable_delivery_steps = torch.zeros_like(self._delivered, dtype=torch.long)
                    self.policy_camera = self.scene["policy_camera"]
                    self._last_camera_frame = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
                    self._camera_timestamp_s = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        # Connect to the isolated CPU ACT server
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
            f"[eval] connected to ACT server mode={policy_mode} layout={state_layout} "
            f"ckpt={hello['checkpoint_sha256'][:12]} seeds={args.seeds}",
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
        if stress_mode:
            cfg.target_cycles = int(args.cycles)
            cfg.episode_length_s = float(args.episode_length_s or max(300.0, 95.0 * int(args.cycles)))
            env = _ContinuousVisionStressEnv(cfg=cfg)
            task = env
        else:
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

        # Action space of DirectRLEnv / TwoScoopVisionEnv is normalized [-1.0, 1.0]^4.
        act_low = torch.full((4,), -1.0, dtype=torch.float32, device=task.device)
        act_high = torch.full((4,), 1.0, dtype=torch.float32, device=task.device)

        per_seed_results: list[dict[str, Any]] = []
        t_all = time.perf_counter()

        for idx_s, seed in enumerate(int(s) for s in args.seeds):
            t_seed = time.perf_counter()
            latest_obs: dict[str, Any] = {"policy": None}
            act_calls = 0
            scoop_attempts_log: list[dict[str, Any]] = []
            current_ctx: dict[str, Any] = {}
            odom_tracker = EntryLocalOdometryTracker()

            def _root_xy() -> tuple[float, float]:
                pos = task.loader.data.root_pos_w.torch[0] - task.scene.env_origins[0]
                return (float(pos[0]), float(pos[1]))

            def _policy_reset(ctx: ScoopSkillContext) -> None:
                fresh = task.sync_policy_camera()
                latest_obs["policy"] = fresh["policy"]
                if state_layout == STATE_LAYOUT_V2:
                    raw0 = latest_obs["policy"]["state"][0].detach().cpu().numpy().astype(np.float32, copy=True)
                    odom_tracker.reset(_root_xy(), (float(raw0[6]), float(raw0[7])))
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
                nonlocal act_calls
                raw_state = obs["state"][0].detach().cpu().numpy().astype(np.float32, copy=True)
                if state_layout == STATE_LAYOUT_V2:
                    state_np = odom_tracker.build_v2_state(raw_state, _root_xy())
                else:
                    state_np = raw_state
                rgb_np = obs["rgb"][0].detach().cpu().numpy().astype(np.uint8, copy=True)
                resp = ipc_request(conn, {"command": "act", "state": state_np, "rgb": rgb_np})
                act_calls += 1
                raw = torch.as_tensor(resp["action"], dtype=torch.float32, device=task.device)
                clamped = torch.clamp(raw, min=act_low, max=act_high)
                return clamped.unsqueeze(0)

            skill = LearnedScoopSkillAdapter(
                task,
                _policy_fn,
                skill_name=f"act_{policy_mode}",
                observation_fn=_obs_fn,
                policy_reset_fn=_policy_reset,
                lift_boom_threshold_rad=args.lift_boom_threshold_rad,
                stable_hold_s=args.stable_hold_s,
            )

            # Wrap step to disable RTX rendering outside EXECUTE_SCOOP_SKILL for speed
            # and record every scoop attempt verdict cleanly.
            orig_step = skill.step

            def _wrapped_step(step_index: int):
                action, result = orig_step(step_index)
                if result is not None:
                    task.render_enabled = False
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
                            "entry_dx_max_m": round(float(odom_tracker.max_dx_m), 3),
                            "entry_dx_end_m": round(float(odom_tracker.last_dx_m), 3),
                        }
                    )
                return action, result

            skill.step = _wrapped_step  # type: ignore[method-assign]

            planner_cfg = (
                FixedPlannerConfig(
                    target_cycles=int(args.cycles),
                    episode_budget_s=float(cfg.episode_length_s),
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
                    task.render_enabled = idx_s == 0
                    obs, _ = env.reset(seed=seed)
                    task.render_enabled = False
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
            total_unique_deliv = (
                len({int(pid) for r in summary.get("trip_records", []) for pid in r.get("new_delivered_ids", ())})
                if stress_mode
                else int(ev["total_unique_delivered"])
            )
            passed_flag = (
                (str(summary.get("stage")) == "complete" and len(summary.get("trip_records", [])) >= int(args.cycles))
                if stress_mode
                else bool(summary["passed"])
            ) and not any(safety_flags.values())
            entry = {
                "seed": seed,
                "passed": passed_flag,
                "target_cycles": int(args.cycles),
                "completed_cycles": len(summary.get("trip_records", [])),
                "stage": str(summary.get("stage")),
                "failure_reason": failure_reason,
                "sim_time_s": round(float(summary["elapsed_s"]), 2),
                "wall_s": wall_s,
                "act_calls": act_calls,
                "total_unique_delivered": total_unique_deliv,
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
                f"[eval:{policy_mode}] seed={seed} passed={entry['passed']} "
                f"deliv={entry['total_unique_delivered']} reason={entry['failure_reason']} "
                f"act_calls={act_calls} wall={wall_s:.1f}s",
                flush=True,
            )

        passed_count = sum(1 for r in per_seed_results if r["passed"])
        report = {
            "schema": "wheel_loader_two_scoop_act_closed_loop_eval_v1",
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
            "seeds": [int(s) for s in args.seeds],
            "passed_seeds": passed_count,
            "total_seeds": len(per_seed_results),
            "pass_rate": round(passed_count / max(1, len(per_seed_results)), 4),
            "avg_unique_delivered": round(
                float(np.mean([r["total_unique_delivered"] for r in per_seed_results])), 2
            ),
            "total_wall_s": round(time.perf_counter() - t_all, 2),
            "per_seed": per_seed_results,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(
            f"[eval:{policy_mode}] SUMMARY pass={passed_count}/{len(per_seed_results)} "
            f"avg_deliv={report['avg_unique_delivered']} saved={args.output}",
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
