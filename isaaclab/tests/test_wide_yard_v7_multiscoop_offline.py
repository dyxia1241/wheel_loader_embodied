#!/usr/bin/env python3
"""Offline unit tests for V7 W4 smooth hydraulics, multi-scoop contract, and V-cycle planner.

Pure CPU (zero Isaac Sim dependency), runs in <1 second and verifies:
1. Smooth hydraulic slew-rate limiter + Z-bar rack-back spill guard prevent instantaneous
   catapult jumps and backward over-tilt past -60 deg.
2. RockFlightMonitor accurately detects flying/catapulted free rocks while ignoring rocks
   carried safely inside the bucket.
3. Multi-scoop contract & hopper containment/clearance math match exact V7 layout bounds.
4. Full 3-cycle closed-loop kinematic simulation of WideYardV7VCyclePlanner on an articulated
   wheel loader starting from left-eccentric, center, and right-eccentric scoop exit lanes
   completes all 3 cycles with zero hopper collision and exact apron re-alignment!
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

ISAACLAB_DIR = Path(__file__).resolve().parents[1]
if str(ISAACLAB_DIR) not in sys.path:
    sys.path.insert(0, str(ISAACLAB_DIR))

from wheel_loader_task.wide_yard_v7_heightmap_teacher import (
    WideYardV7HeightmapMultiScoopTeacher,
)
from wheel_loader_task.wide_yard_v7_multiscoop_contract import (
    DEFAULT_V7_MULTISCOOP_CONTRACT,
    HOPPER_INTERIOR_X_BOUNDS,
    HOPPER_INTERIOR_Y_BOUNDS,
    V7MultiScoopContract,
    compute_bucket_center_world_xy,
    compute_bucket_lip_z_m,
    compute_hopper_chassis_clearance_m,
    compute_hopper_delivered_rocks,
    evaluate_v7_multiscoop_episode,
)
from wheel_loader_task.wide_yard_v7_smooth_control import (
    RockFlightMonitor,
    V7HydraulicActionFilter,
    V7_BOOM_RANGE,
    V7_BUCKET_RANGE,
    V7_SMOOTH_HYDRAULIC_CFG,
    V7_UNFILTERED_HYDRAULIC_CFG,
    norm_to_phys,
)
from wheel_loader_task.wide_yard_v7_vcycle_planner import (
    V7PhysicalCommand,
    V7VCyclePlannerConfig,
    V7VCycleSnapshot,
    V7VCycleStage,
    WideYardV7VCyclePlanner,
)


class _KinematicArticulatedLoader:
    """Pure-Python 10 Hz articulated wheel-loader simulator matching URDF wheelbase (4.5 m)."""

    def __init__(self, x: float = -3.10, y: float = 0.0, yaw: float = 0.0, turn_gain: float = 1.45) -> None:
        self.x = float(x)
        self.y = float(y)
        self.rear_yaw = float(yaw)
        self.turn_gain = float(turn_gain)
        self.steer = 0.0
        self.boom = -0.10
        self.bucket = 0.45
        self.wheel_vel = 0.0
        self.speed = 0.0
        self.contained_mass_kg = 0.0
        self.hopper_ids: set[int] = set()
        self.hopper_mass_kg = 0.0
        self._next_rock_id = 0

    @property
    def front_yaw(self) -> float:
        return math.atan2(
            math.sin(self.rear_yaw + self.steer),
            math.cos(self.rear_yaw + self.steer),
        )

    def step(self, cmd: V7PhysicalCommand, dt: float = 0.10) -> None:
        # Realistic actuator tracking limits.
        self.steer += max(-0.8 * dt, min(0.8 * dt, cmd.steer_rad - self.steer))
        bm_lim = 0.30 * dt
        bk_lim = (0.85 if cmd.dump_valve_fast else 0.36) * dt
        self.boom += max(-bm_lim, min(bm_lim, cmd.boom_rad - self.boom))
        self.bucket += max(-bk_lim, min(bk_lim, cmd.bucket_rad - self.bucket))
        self.wheel_vel = cmd.wheel_vel_rad_s

        # Wheel radius = 0.80 m, half-wheelbase L/2 = 2.25 m, effective diff turning gain.
        v = 0.80 * self.wheel_vel
        self.speed = abs(v)
        # Articulated kinematics: yaw_dot = v * sin(steer) / (2.25 * (1 + cos(steer))) * 1.45
        denom = max(0.5, 2.25 * (1.0 + math.cos(self.steer)))
        yaw_dot = self.turn_gain * v * math.sin(self.steer) / denom
        mid_yaw = self.rear_yaw + 0.5 * self.steer
        self.x += v * math.cos(mid_yaw) * dt
        self.y += v * math.sin(mid_yaw) * dt
        self.rear_yaw = math.atan2(
            math.sin(self.rear_yaw + yaw_dot * dt),
            math.cos(self.rear_yaw + yaw_dot * dt),
        )

        # Simulate dumping into hopper when bucket is over interior & tilted open.
        bx, by, _bz = compute_bucket_center_world_xy(
            self.x, self.y, self.front_yaw, self.boom, self.bucket
        )
        hx0, hx1 = HOPPER_INTERIOR_X_BOUNDS
        hy0, hy1 = HOPPER_INTERIOR_Y_BOUNDS
        if self.contained_mass_kg > 1.0 and self.bucket > 1.05 and hx0 <= bx <= hx1 and hy0 <= by <= hy1:
            drop_kg = min(self.contained_mass_kg, 220.0)
            n_rocks = max(1, int(round(drop_kg / 1.54)))
            for _ in range(n_rocks):
                self.hopper_ids.add(self._next_rock_id)
                self._next_rock_id += 1
            self.contained_mass_kg -= drop_kg
            self.hopper_mass_kg += drop_kg


class TestWideYardV7MultiScoopOffline(unittest.TestCase):
    def test_smooth_hydraulic_filter_and_zbar_guard(self) -> None:
        flt = V7HydraulicActionFilter(V7_SMOOTH_HYDRAULIC_CFG)
        flt.reset(wheel_vel=3.0, steer_pos=0.0, boom_pos=-0.10, bucket_pos=0.45)

        # Policy demands an instantaneous W3-style catapult jump: reverse full, boom max, bucket full curl.
        catapult_raw = np.array([-1.0, 0.0, 1.0, -1.0], dtype=np.float32)
        out1 = flt.filter_normalized_action(catapult_raw, boom_pos=-0.10)
        bm1 = norm_to_phys(float(out1[2]), V7_BOOM_RANGE)
        bk1 = norm_to_phys(float(out1[3]), V7_BUCKET_RANGE)
        # Single-step jump must be strictly bounded by smooth slew limits!
        self.assertLessEqual(abs(bm1 - (-0.10)), V7_SMOOTH_HYDRAULIC_CFG.max_boom_up_delta_rad + 1e-5)
        self.assertLessEqual(abs(bk1 - 0.45), V7_SMOOTH_HYDRAULIC_CFG.max_bucket_curl_delta_rad + 1e-5)

        # At high boom (0.42 rad), Z-bar guard prevents bucket from tilting past -1.04 rad world pitch!
        flt_hi = V7HydraulicActionFilter(V7_SMOOTH_HYDRAULIC_CFG)
        flt_hi.reset(wheel_vel=0.0, steer_pos=0.0, boom_pos=0.42, bucket_pos=-0.60)
        for _ in range(30):
            out_hi = flt_hi.filter_normalized_action(np.array([0.0, 0.0, 1.0, -1.0]), boom_pos=0.42)
        bk_hi = norm_to_phys(float(out_hi[3]), V7_BUCKET_RANGE)
        world_pitch = bk_hi - 0.42
        self.assertGreaterEqual(world_pitch, -V7_SMOOTH_HYDRAULIC_CFG.max_backward_world_pitch_rad - 1e-3)
        # Still satisfies W2/W3 -0.58 rad lock threshold!
        self.assertLessEqual(bk_hi, -0.58)

        # Unfiltered preset passes raw action straight through unchanged.
        unflt = V7HydraulicActionFilter(V7_UNFILTERED_HYDRAULIC_CFG)
        raw_out = unflt.filter_normalized_action(catapult_raw, boom_pos=0.42)
        np.testing.assert_allclose(raw_out, catapult_raw, atol=1e-6)

    def test_rock_flight_monitor_ignores_carried_and_catches_flung(self) -> None:
        mon = RockFlightMonitor()
        pos = np.array(
            [
                [7.0, 0.0, 0.50],  # stationary pile rock
                [3.0, 0.0, 2.30],  # carried inside raised bucket (should be ignored!)
                [6.0, 0.5, 2.25],  # free high-flung rock!
                [6.5, -0.2, 1.10],  # free fast catapulted rock!
            ],
            dtype=np.float32,
        )
        vel = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.5],
                [1.0, 0.0, 2.2],
                [3.8, 0.0, 1.6],
            ],
            dtype=np.float32,
        )
        contained = np.array([False, True, False, False], dtype=bool)
        mon.update(pos, vel, contained)
        s = mon.summary()
        self.assertEqual(s["airborne_rock_steps"], 2)
        self.assertEqual(s["high_flung_rock_steps"], 2)
        self.assertEqual(s["unique_high_flung_rocks"], 2)
        self.assertAlmostEqual(s["max_free_rock_z_m"], 2.25, places=2)

    def test_hopper_geometry_clearance_and_contract_eval(self) -> None:
        # At dump pose (1.60, -2.20, heading=-pi/2, boom=0.68, bucket=1.28):
        # chassis clears hopper wall by >0.70 m, bucket center is inside hopper, lip clears 1.35 m rim!
        clr = compute_hopper_chassis_clearance_m(1.60, -2.20, -0.5 * math.pi, -0.5 * math.pi)
        self.assertGreater(clr, 0.70)
        bx, by, _bz = compute_bucket_center_world_xy(1.60, -2.20, -0.5 * math.pi, 0.68, 1.28)
        self.assertAlmostEqual(bx, 1.60, places=2)
        self.assertGreaterEqual(by, HOPPER_INTERIOR_Y_BOUNDS[0] + 0.5)
        self.assertLessEqual(by, HOPPER_INTERIOR_Y_BOUNDS[1] - 0.5)
        lip_z = compute_bucket_lip_z_m(0.68, 1.28)
        self.assertGreater(lip_z, 1.75)  # clears 1.35 m hopper wall by >40 cm!

        # Delivery count verifies position + velocity settling.
        pts = np.array([[1.60, -7.80, 0.30], [1.60, -7.80, 0.50], [8.00, 0.00, 0.30]], dtype=np.float32)
        vels = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.5], [0.0, 0.0, 0.0]], dtype=np.float32)
        masses = np.array([1.5, 1.5, 1.5], dtype=np.float32)
        mask, cnt, mkg = compute_hopper_delivered_rocks(pts, vels, masses)
        self.assertEqual(cnt, 1)
        self.assertAlmostEqual(mkg, 1.5, places=3)
        self.assertTrue(bool(mask[0]) and not bool(mask[1]) and not bool(mask[2]))

        # Contract evaluation passes clean 3-cycle run and rejects missing / unsafe cycles.
        c = DEFAULT_V7_MULTISCOOP_CONTRACT
        self.assertEqual(len(c.sha256()), 64)
        good_cycles = [
            {
                "cycle": i + 1,
                "scooped_mass_kg": 480.0,
                "new_delivered_ids": list(range(i * 300, (i + 1) * 300)),
                "new_delivered_mass_kg": 450.0,
                "residual_mass_kg": 5.0,
                "lost_earlier_mass_kg": 0.0,
                "min_bay_wall_clearance_m": 0.35,
            }
            for i in range(3)
        ]
        verdict = evaluate_v7_multiscoop_episode(
            cycle_records=good_cycles,
            safety_flags={"loader_flipped": False, "loader_oob": False, "hopper_collision": False},
            elapsed_s=140.0,
            total_pile_mass_kg=2464.0,
            contract=c,
        )
        self.assertTrue(verdict["passed"])
        self.assertAlmostEqual(verdict["total_delivered_mass_kg"], 1350.0, places=1)

        bad_verdict = evaluate_v7_multiscoop_episode(
            cycle_records=good_cycles,
            safety_flags={"loader_flipped": False, "loader_oob": False, "hopper_collision": True},
            elapsed_s=140.0,
            total_pile_mass_kg=2464.0,
            contract=c,
        )
        self.assertFalse(bad_verdict["passed"])
        self.assertIn("safety_violation:hopper_collision", bad_verdict["reasons"])

    def test_vcycle_planner_3cycle_kinematic_closed_loop_all_lanes(self) -> None:
        """Simulate full 3-cycle V-cycle across BOTH agile (R~6.5m) AND heavy-loaded (R~9.2m) physics!"""
        lane_targets_y = [2.20, 0.0, -2.20]
        for turn_gain in (1.45, 1.00):
            sim = _KinematicArticulatedLoader(-3.10, 0.0, 0.0, turn_gain=turn_gain)
            cfg = V7VCyclePlannerConfig(target_cycles=3)
            planner = WideYardV7VCyclePlanner(cfg=cfg)

            scoop_phase = "drive_in"
            scoop_step = 0
            scoop_origin_x = sim.x
            scoop_max_dx = 0.0
            min_hopper_clr = 99.0

            for _ in range(2800):
                if planner.is_done:
                    break
                if planner.just_entered_scoop:
                    scoop_phase = "drive_in"
                    scoop_step = 0
                    scoop_origin_x = sim.x
                    scoop_max_dx = 0.0
                    if planner.cycle_index > 1:
                        self.assertLessEqual(abs(sim.x - (-3.10)), 0.45, f"turn_gain={turn_gain}")
                        self.assertLessEqual(abs(sim.y), 0.45, f"turn_gain={turn_gain}")
                        self.assertLessEqual(abs(sim.front_yaw), 0.14, f"turn_gain={turn_gain}")

                h_clr = compute_hopper_chassis_clearance_m(sim.x, sim.y, sim.rear_yaw, sim.front_yaw)
                min_hopper_clr = min(min_hopper_clr, h_clr)
                self.assertGreater(
                    h_clr, 0.0, f"Hopper collision (turn_gain={turn_gain}) at ({sim.x:.2f},{sim.y:.2f}) stage={planner.stage}"
                )

                scoop_max_dx = max(scoop_max_dx, sim.x - scoop_origin_x)
                snap = V7VCycleSnapshot(
                    root_x_m=sim.x,
                    root_y_m=sim.y,
                    root_speed_m_s=sim.speed,
                    rear_heading_rad=sim.rear_yaw,
                    front_heading_rad=sim.front_yaw,
                    steering_rad=sim.steer,
                    boom_rad=sim.boom,
                    bucket_rad=sim.bucket,
                    wheel_vel_mean=sim.wheel_vel,
                    contained_mass_kg=sim.contained_mass_kg,
                    bay_wall_clearance_m=0.50,
                    hopper_chassis_clearance_m=h_clr,
                    scoop_odom_max_dx_m=scoop_max_dx,
                    stable_hopper_ids=frozenset(sim.hopper_ids),
                    stable_hopper_mass_kg=sim.hopper_mass_kg,
                    safety_flags={"loader_flipped": False, "loader_oob": False, "hopper_collision": h_clr <= 0.0},
                )

                scoop_cmd = None
                if planner.stage == V7VCycleStage.EXECUTE_SCOOP:
                    scoop_step += 1
                    ty = lane_targets_y[(planner.cycle_index - 1) % len(lane_targets_y)]
                    if scoop_phase == "drive_in":
                        hdg_des = math.atan2(ty - sim.y, max(2.0, 5.5 - sim.x))
                        st = max(-0.45, min(0.45, 1.5 * math.atan2(math.sin(hdg_des - sim.front_yaw), math.cos(hdg_des - sim.front_yaw))))
                        scoop_cmd = V7PhysicalCommand(3.0, st, -0.10, 0.45)
                        if sim.x >= 4.2:
                            sim.contained_mass_kg = 520.0
                            scoop_phase = "curl_retract"
                    else:
                        scoop_cmd = V7PhysicalCommand(-2.2 if sim.x > 2.4 else 0.0, 0.0, 0.36, -0.68)

                cmd = planner.step(snap, scoop_cmd=scoop_cmd)
                if cmd is not None:
                    sim.step(cmd, dt=cfg.step_dt)

            self.assertEqual(
                planner.stage,
                V7VCycleStage.COMPLETE,
                f"Planner failed (turn_gain={turn_gain}): {planner.failure_reason} history={planner.stage_history}",
            )
            self.assertEqual(len(planner.cycle_records), 3)
            # Zero premature resquare jitter events on all normal lanes!
            for rec in planner.cycle_records:
                self.assertEqual(
                    int(rec["haul_resquare_count"]),
                    0,
                    f"Unexpected resquare jitter on turn_gain={turn_gain} cycle {rec['cycle']}: {planner.stage_history}",
                )
            verdict = evaluate_v7_multiscoop_episode(
                cycle_records=planner.cycle_records,
                safety_flags=planner.safety_flags,
                elapsed_s=planner.elapsed_s,
                total_pile_mass_kg=2464.0,
                contract=V7MultiScoopContract(target_cycles=3),
            )
            self.assertTrue(verdict["passed"], f"Contract failed (turn_gain={turn_gain}): {verdict['reasons']}")
            self.assertGreater(verdict["total_delivered_mass_kg"], 1400.0)
            self.assertGreater(min_hopper_clr, 0.30)

    def test_haul_recovers_from_far_west_shallow_apex(self) -> None:
        """Regression test for twin_peak far-left exit at (-8.47, 1.92, yaw=-45.3 deg)."""
        sim = _KinematicArticulatedLoader(-8.47, 1.92, math.radians(-45.3), turn_gain=1.00)
        sim.boom = 0.40
        sim.bucket = -0.82
        sim.contained_mass_kg = 420.0
        cfg = V7VCyclePlannerConfig(target_cycles=1)
        planner = WideYardV7VCyclePlanner(cfg=cfg)
        planner._enter_stage(V7VCycleStage.HAUL_TO_HOPPER, note="regression_far_west")

        for _ in range(600):
            if planner.is_done:
                break
            h_clr = compute_hopper_chassis_clearance_m(sim.x, sim.y, sim.rear_yaw, sim.front_yaw)
            self.assertGreater(h_clr, 0.0, f"Hopper collision at ({sim.x:.2f},{sim.y:.2f})")
            snap = V7VCycleSnapshot(
                root_x_m=sim.x,
                root_y_m=sim.y,
                root_speed_m_s=sim.speed,
                rear_heading_rad=sim.rear_yaw,
                front_heading_rad=sim.front_yaw,
                steering_rad=sim.steer,
                boom_rad=sim.boom,
                bucket_rad=sim.bucket,
                wheel_vel_mean=sim.wheel_vel,
                contained_mass_kg=sim.contained_mass_kg,
                bay_wall_clearance_m=0.50,
                hopper_chassis_clearance_m=h_clr,
                scoop_odom_max_dx_m=6.0,
                stable_hopper_ids=frozenset(sim.hopper_ids),
                stable_hopper_mass_kg=sim.hopper_mass_kg,
                safety_flags={"loader_flipped": False, "loader_oob": False, "hopper_collision": h_clr <= 0.0},
            )
            cmd = planner.step(snap)
            if cmd is not None:
                sim.step(cmd, dt=cfg.step_dt)

        self.assertEqual(
            planner.stage,
            V7VCycleStage.COMPLETE,
            f"Far-west recovery failed: {planner.failure_reason} history={planner.stage_history}",
        )

    def test_heightmap_teacher_switches_peaks_and_stays_in_safe_lanes(self) -> None:
        teacher = WideYardV7HeightmapMultiScoopTeacher()
        rng = np.random.default_rng(7)
        left = np.column_stack([rng.uniform(7.0, 10.0, 200), rng.uniform(1.8, 3.4, 200), rng.uniform(0.1, 0.8, 200)])
        right = np.column_stack([rng.uniform(7.0, 10.0, 200), rng.uniform(-3.4, -1.8, 200), rng.uniform(0.1, 0.8, 200)])
        rocks = np.vstack([left, right]).astype(np.float32)
        masses = np.full((len(rocks),), 1.55, dtype=np.float32)
        empty = np.zeros((len(rocks),), dtype=bool)

        act1 = teacher.act_normalized(
            rock_pos_local=rocks, rock_masses_kg=masses, contained_mask=empty,
            contained_mass_kg=0.0, root_x=-3.1, root_y=0.0, front_yaw=0.0,
            lip_x=3.8, lip_y=0.0, boom_rad=-0.10, bucket_rad=0.45, bay_wall_clearance_m=2.0,
        )
        self.assertEqual(act1.shape, (4,))
        self.assertTrue(bool(np.isfinite(act1).all()))
        self.assertGreater(teacher.target_y_m, 1.5)
        self.assertLessEqual(abs(teacher.target_y_m), 2.45 + 1e-6)

        teacher.reset()
        rocks_c2 = rocks.copy()
        rocks_c2[:160, 0] = 1.60
        rocks_c2[:160, 1] = -7.80
        act2 = teacher.act_normalized(
            rock_pos_local=rocks_c2, rock_masses_kg=masses, contained_mask=empty,
            contained_mass_kg=0.0, root_x=-3.1, root_y=0.0, front_yaw=0.0,
            lip_x=3.8, lip_y=0.0, boom_rad=-0.10, bucket_rad=0.45, bay_wall_clearance_m=2.0,
        )
        self.assertTrue(bool(np.isfinite(act2).all()))
        self.assertLess(teacher.target_y_m, -1.5)
        self.assertLessEqual(abs(teacher.target_y_m), 2.45 + 1e-6)

        # Verify W4.2 quarry deep-clearing preset sweeps U-rim wings up to +/-2.58 m safely.
        from wheel_loader_task.wide_yard_v7_heightmap_teacher import V7_QUARRY_CLEARING_TEACHER_CFG

        q_teacher = WideYardV7HeightmapMultiScoopTeacher(cfg=V7_QUARRY_CLEARING_TEACHER_CFG)
        act_q = q_teacher.act_normalized(
            rock_pos_local=rocks_c2, rock_masses_kg=masses, contained_mask=empty,
            contained_mass_kg=0.0, root_x=-3.1, root_y=0.0, front_yaw=0.0,
            lip_x=3.8, lip_y=0.0, boom_rad=-0.10, bucket_rad=0.45, bay_wall_clearance_m=2.0,
        )
        self.assertEqual(act_q.shape, (4,))
        self.assertLess(q_teacher.target_y_m, -1.5)
        self.assertLessEqual(abs(q_teacher.target_y_m), 2.58 + 1e-6)

    def test_quarry_bucket_upgrade_preserves_width_and_convex_plates(self) -> None:
        from wheel_loader_task.wide_yard_v7_assets import (
            build_extruded_xz_prism,
            v7_quarry_bucket_plate_specs,
        )

        specs = v7_quarry_bucket_plate_specs()
        self.assertEqual(len(specs), 5)
        for name, cfg in specs.items():
            y0, y1 = cfg["y_bounds"]
            mesh = build_extruded_xz_prism(cfg["xz"], y0, y1, name=name)
            self.assertGreater(mesh.volume_m3(), 0.01, name)
            lo, hi = mesh.bounding_box()
            # Strictly preserves 2.80 m outer width and cutting lip reach <= 2.21 m!
            self.assertGreaterEqual(lo[1], -1.4001, name)
            self.assertLessEqual(hi[1], 1.4001, name)
            self.assertLessEqual(hi[0], 2.215, name)
            # Never protrudes below bucket floor underside (-0.45 m).
            self.assertGreaterEqual(lo[2], -0.45, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
