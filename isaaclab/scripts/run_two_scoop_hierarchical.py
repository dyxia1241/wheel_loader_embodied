#!/usr/bin/env python3
"""Run the frozen two-scoop short-transfer task with hierarchical control.

FixedTransferPlanner owns settle, source entry preparation, reverse-clear,
receiver transit, dump/verification, and open-yard return. Only the bounded
local scoop window is delegated to the selected ScoopSkillPolicy.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import sys

ISAACLAB_DIR = Path(__file__).resolve().parents[1]
if str(ISAACLAB_DIR) not in sys.path:
    sys.path.insert(0, str(ISAACLAB_DIR))


def parse_args() -> argparse.Namespace:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of evaluation seeds to run sequentially in one simulation session.",
    )
    parser.add_argument(
        "--eval-frozen-seeds",
        action="store_true",
        help="Run all frozen contract evaluation seeds (42..46) in one session.",
    )
    parser.add_argument(
        "--scoop-skill",
        choices=("expert_low_apron", "expert_apron_pitch"),
        default="expert_low_apron",
        help="Local scoop skill plugged into FixedTransferPlanner.",
    )
    parser.add_argument(
        "--maximum-cut-x",
        type=float,
        default=None,
        help="Optional override for greedy local cut depth (m).",
    )
    parser.add_argument(
        "--trace-telemetry",
        action="store_true",
        help="Print periodic 3-second pose/telemetry updates in addition to stage transitions.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ISAACLAB_DIR / "reports" / "two_scoop_hierarchical_run.json",
    )
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(headless=True, enable_cameras=False, device="cuda:0", livestream=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    try:
        import gymnasium as gym
        import torch

        from scripts.build_two_scoop_assets import audit_two_scoop_assets
        from wheel_loader_task import TWO_SCOOP_TRANSFER_TASK_ID
        from wheel_loader_task.hierarchical_transfer_planner import (
            FixedPlannerConfig,
            FixedTransferPlanner,
        )
        from wheel_loader_task.scoop_skill_interface import ExpertScoopSkillAdapter
        from wheel_loader_task.two_scoop_asset_paths import (
            require_two_scoop_granule_asset,
            require_two_scoop_loader_asset,
        )
        from wheel_loader_task.two_scoop_transfer_contract import (
            FROZEN_EVAL_SEEDS,
            frozen_contract_dict,
        )
        from wheel_loader_task.two_scoop_transfer_env_cfg import TwoScoopTransferEnvCfg

        if args.eval_frozen_seeds:
            run_seeds = list(FROZEN_EVAL_SEEDS)
        elif args.seeds is not None:
            run_seeds = list(args.seeds)
        else:
            run_seeds = [int(args.seed)]

        loader_usd = require_two_scoop_loader_asset()
        granule_usd = require_two_scoop_granule_asset()
        asset_audit = audit_two_scoop_assets(loader_usd, granule_usd)
        if not asset_audit["passed"]:
            raise RuntimeError("V6 two-scoop assets failed composed geometry audit.")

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

        cfg = TwoScoopTransferEnvCfg()
        cfg.seed = run_seeds[0]
        cfg.sim.device = args.device
        env = gym.make(TWO_SCOOP_TRANSFER_TASK_ID, cfg=cfg)
        task = env.unwrapped
        task.render_enabled = False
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

        asset_summary = {
            key: asset_audit[key]
            for key in (
                "passed",
                "has_thin_cutting_wedge",
                "legacy_obstructor_colliders",
                "cutting_lip_calibration_error_m",
                "granule_collider_name",
                "granule_vertex_count",
                "granule_extent_xyz_m",
            )
        }

        def run_one_seed(seed: int) -> dict[str, object]:
            skill = ExpertScoopSkillAdapter(
                task,
                maximum_cut_x_m=args.maximum_cut_x,
                low_apron_entry=True,
                match_apron_pitch=(args.scoop_skill == "expert_apron_pitch"),
            )
            planner = FixedTransferPlanner(
                task,
                skill,
                config=FixedPlannerConfig(),
                bucket_collisions=bucket_collisions,
                bucket_radius_m=bucket_radius_m,
                bucket_corners=bucket_corners,
            )

            print(f"\n=== Seed {seed} ===", flush=True)
            with torch.inference_mode():
                env.reset(seed=seed)
                last_logged = 0
                while not planner.is_done:
                    action = planner.step()
                    while last_logged < len(planner.stage_history):
                        entry = planner.stage_history[last_logged]
                        snap = planner.accessor.read_snapshot()
                        print(
                            f"[seed={seed} t={entry['elapsed_s']:6.2f}s trip={entry['trip']}] "
                            f"{entry['from']} -> {entry['to']} ({entry['note']}) "
                            f"pose=({snap.root_x_m:.2f},{snap.root_y_m:.2f},hdg={snap.front_heading_rad:.2f},"
                            f"clr={snap.hopper_clearance_m:.2f},cnt={len(snap.contained_ids)},"
                            f"deliv={len(snap.stable_delivered_ids)})",
                            flush=True,
                        )
                        last_logged += 1
                    if action is None:
                        break
                    if args.trace_telemetry and planner.total_steps % 90 == 0:
                        snap = planner.accessor.read_snapshot()
                        print(
                            f"  [t={planner.elapsed_s:6.2f}s {planner.stage.value}] "
                            f"xy=({snap.root_x_m:.2f},{snap.root_y_m:.2f}) spd={snap.root_speed_m_s:.2f} "
                            f"hdg={snap.front_heading_rad:.2f} steer={snap.steering_rad:.2f} "
                            f"boom={snap.boom_rad:.2f} bkt={snap.bucket_rad:.2f} "
                            f"clr={snap.hopper_clearance_m:.2f} cnt={len(snap.contained_ids)} "
                            f"deliv={len(snap.stable_delivered_ids)} over={snap.payload_over_receiver_count}",
                            flush=True,
                        )
                    _, _, terminated, truncated, _ = env.step(action)
                    if bool(terminated[0]) or bool(truncated[0]):
                        # Let the planner consume the pre-auto-reset extras snapshot
                        # so Trip 2 completion or safety failures are cleanly recorded.
                        planner.step()
                        while last_logged < len(planner.stage_history):
                            entry = planner.stage_history[last_logged]
                            print(
                                f"[seed={seed} t={entry['elapsed_s']:6.2f}s trip={entry['trip']}] "
                                f"{entry['from']} -> {entry['to']} ({entry['note']})",
                                flush=True,
                            )
                            last_logged += 1
                        break

            summary = planner.summary()
            verdict = {
                "seed": seed,
                "passed": summary["passed"],
                "stage": summary["stage"],
                "failure_reason": summary["failure_reason"],
                "elapsed_s": summary["elapsed_s"],
                "completed_trips": len(summary["trip_records"]),
                "total_unique_delivered": summary["evaluation"]["total_unique_delivered"],
                "trip_verdicts": summary["evaluation"]["trip_verdicts"],
                "safety_flags": summary["safety_flags"],
            }
            print(json.dumps(verdict, indent=2), flush=True)
            return {
                "seed": seed,
                "planner": summary,
            }

        seed_runs = [run_one_seed(seed) for seed in run_seeds]
        args.report.parent.mkdir(parents=True, exist_ok=True)
        if len(seed_runs) == 1:
            report = {
                "seed": run_seeds[0],
                "task_id": TWO_SCOOP_TRANSFER_TASK_ID,
                "contract": frozen_contract_dict(),
                "asset_audit": asset_summary,
                "planner": seed_runs[0]["planner"],
            }
            args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        else:
            passed_count = sum(1 for item in seed_runs if item["planner"]["passed"])
            multi_report = {
                "schema": "wheel_loader_two_scoop_multiseed_eval_v1",
                "task_id": TWO_SCOOP_TRANSFER_TASK_ID,
                "scoop_skill": args.scoop_skill,
                "contract": frozen_contract_dict(),
                "asset_audit": asset_summary,
                "seeds": run_seeds,
                "passed_count": passed_count,
                "total_count": len(seed_runs),
                "pass_rate": round(passed_count / max(1, len(seed_runs)), 4),
                "runs": seed_runs,
            }
            args.report.write_text(json.dumps(multi_report, indent=2) + "\n", encoding="utf-8")
            print(
                "\n=== Multi-seed summary ===\n"
                + json.dumps(
                    {
                        "seeds": run_seeds,
                        "passed_count": passed_count,
                        "total_count": len(seed_runs),
                        "pass_rate": multi_report["pass_rate"],
                    },
                    indent=2,
                ),
                flush=True,
            )
        env.close()
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
