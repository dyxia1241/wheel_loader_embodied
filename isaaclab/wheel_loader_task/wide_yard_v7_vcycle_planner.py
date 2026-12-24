"""Standalone Short V-Cycle Multi-Scoop Transfer Planner for V7 Wide Yard.

Pure Python / NumPy (zero Isaac Sim imports) so the entire 5-stage state machine,
Stanley corridor alignment, Z-bar self-leveling lift, hopper dump verification, and
apron return-to-scoop pose alignment can be unit-tested offline on a kinematic articulated
wheel loader before launching Isaac Sim.

Responsibility split (mirrors V6's proven hierarchical architecture, zero V6 edits):
1. EXECUTE_VISION_SCOOP   <-- 100% delegated to zero-privileged V7 Pure-Vision ACT
                              (or Blind ACT / Single-Step BC / Straight Baseline) with
                              smooth hydraulic proportional-valve filtering!
2. REVERSE_TO_V_APEX      <-- Back out of any wide-bay lane (y in [-3.0, +3.0]) to the
                              north-west V-apex while swinging the nose toward the side
                              receiving hopper at (1.60, -7.80).
3. HAUL_TO_HOPPER         <-- Closed-loop Stanley path-following onto the x = 1.60 m south
                              corridor (heading = -pi/2) with Z-bar self-leveling pre-lift
                              (boom -> 0.68 rad while keeping bucket world pitch steady at
                              ~-55 deg so zero rocks spill backward!). Built-in 3-point
                              re-square guard guarantees safe clearance to the hopper wall.
4. DUMP_AND_CLEAR         <-- Smoothly tip bucket (+1.28 rad) 55 cm above the 1.35 m hopper
                              rim, perform 2 gentle dump shakes, back clear of the hopper,
                              and verify newly delivered rock mass & clean bucket empty.
5. RETURN_TO_APRON        <-- Reverse-curve west-northwest from the hopper back to the open
                              apron, lower bucket to exact V7 scoop-ready pose (-0.10, +0.45),
                              and pull forward along y = 0.0 to (-3.10, 0.0, yaw=0.0) for the
                              next pure-vision adaptive scoop on the real residual pile!
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any

import numpy as np

from .wide_yard_v7_layout import HOPPER_CENTER_XY
from .wide_yard_v7_multiscoop_contract import (
    HOPPER_INTERIOR_X_BOUNDS,
    HOPPER_INTERIOR_Y_BOUNDS,
    V7MultiScoopContract,
    compute_bucket_center_world_xy,
    compute_hopper_chassis_clearance_m,
)


def _wrap_angle(angle_rad: float) -> float:
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def _clamp(value: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, float(value)))


class V7VCycleStage(str, Enum):
    EXECUTE_SCOOP = "execute_scoop"
    REVERSE_TO_V_APEX = "reverse_to_v_apex"
    HAUL_TO_HOPPER = "haul_to_hopper"
    DUMP_AND_CLEAR = "dump_and_clear"
    RETURN_TO_APRON = "return_to_apron"
    COMPLETE = "complete"
    FAILED = "failed"


@dataclass(frozen=True)
class V7VCycleSnapshot:
    """Per-step vehicle pose & physical delivery telemetry read by V7VCyclePlanner."""

    root_x_m: float
    root_y_m: float
    root_speed_m_s: float
    rear_heading_rad: float
    front_heading_rad: float
    steering_rad: float
    boom_rad: float
    bucket_rad: float
    wheel_vel_mean: float
    contained_mass_kg: float
    bay_wall_clearance_m: float
    hopper_chassis_clearance_m: float
    # Onboard-observable scoop handoff cues (NO privileged mass used for phase handoff!)
    scoop_odom_max_dx_m: float
    # Physical delivery snapshot (used ONLY for post-dump verification & logging)
    stable_hopper_ids: frozenset[int]
    stable_hopper_mass_kg: float
    safety_flags: dict[str, bool]


@dataclass(frozen=True)
class V7PhysicalCommand:
    """Explicit physical targets for wheel velocity, steering, boom, and bucket."""

    wheel_vel_rad_s: float
    steer_rad: float
    boom_rad: float
    bucket_rad: float
    dump_valve_fast: bool = False


@dataclass(frozen=True)
class V7VCyclePlannerConfig:
    """Tuned geometric waypoints, hydraulic carry poses, and timeouts for V7 short V-cycle."""

    step_dt: float = 0.10  # 10 Hz V7 control loop
    target_cycles: int = 3
    episode_budget_s: float = 280.0
    local_scoop_budget_s: float = 22.0

    # Zero-privileged onboard scoop completion handoff gate.
    scoop_handoff_min_odom_max_dx_m: float = 4.20
    scoop_handoff_max_root_x_m: float = 3.25
    scoop_handoff_min_boom_rad: float = 0.24
    scoop_handoff_max_bucket_rad: float = -0.54
    scoop_handoff_hold_s: float = 0.50

    # Carry & Z-bar self-leveling lift poses (zero forward OR backward spill!).
    # Match scoop exit boom (0.40 rad) and hold full carry curl (-0.84 rad) until pre-lift rises above 0.42;
    # at dump approach boom=0.68 -> bucket=-0.56 rad (steady cradle, zero spill!).
    carry_boom_rad: float = 0.40
    zbar_carry_world_pitch_rad: float = -1.24
    dump_boom_rad: float = 0.68  # approach height: clears 1.35 m rim by +55 cm
    dump_pour_boom_rad: float = 0.52  # pour dip once over mouth: world tilt = 1.30-0.52 = 44.7 deg > 39.4 deg friction angle!
    dump_bucket_open_rad: float = 1.30
    dump_bucket_shake_rad: float = 0.82

    # Stage 2: Turning-radius-invariant Direct Short V-Cycle Reverse!
    # Simply reverse with full left articulation (+0.48 rad -> nose swings clockwise toward south)
    # until `rear_heading` points directly at the hopper center (1.60, -7.80), then unwind steer!
    # Works identically across ANY turning radius R in [5.5, 11.0] m and ANY bay exit lane!
    v_apex_reverse_wheel: float = -2.35
    v_apex_aim_tol_rad: float = 0.14
    v_apex_min_hopper_angle_rad: float = -1.92  # -110 deg
    v_apex_max_hopper_angle_rad: float = -0.88  # -50 deg
    v_apex_timeout_s: float = 20.0

    # Stage 3: Direct Straight-In Short V-Cycle Haul to Hopper (1.60, -7.80)!
    # Because Stage 2 already pointed the nose straight at the hopper, Stage 3 glides almost
    # straight across the open apron (~5-8 s), completely clear of the concrete bay walls!
    hopper_line_x_m: float = HOPPER_CENTER_XY[0]  # 1.60 m
    hopper_center_y_m: float = HOPPER_CENTER_XY[1]  # -7.80 m
    hopper_aim_y_m: float = HOPPER_CENTER_XY[1] + 0.45  # -7.35 m (lip arcs +0.8m into hopper center, +0.55m tire clearance!)
    hopper_prelift_dist_m: float = 9.20  # distance from root to hopper center to start Z-bar pre-lift
    hopper_dump_min_boom_rad: float = 0.60
    hopper_dump_min_heading_rad: float = -2.00  # -115 deg
    hopper_dump_max_heading_rad: float = -0.82  # -47 deg
    hopper_dump_bucket_x_margin_m: float = 0.42  # bucket center within [0.22, 2.98]
    hopper_dump_bucket_y_target_range: tuple[float, float] = (-8.25, -6.68)
    hopper_min_safe_chassis_clr_m: float = 0.36
    haul_fast_wheel: float = 2.35
    haul_slow_wheel: float = 0.90
    haul_steer_gain: float = 1.90
    haul_timeout_s: float = 34.0

    # Stage 4: Dump, shake, lift-clear rim, back clear & verify delivery.
    dump_tip_min_s: float = 3.20
    dump_shake_s: float = 4.20
    dump_shake_half_period_s: float = 0.65
    dump_max_tip_s: float = 9.00
    dump_lift_clear_s: float = 0.80
    clear_hopper_min_root_y_m: float = -0.40
    clear_hopper_reverse_wheel: float = -1.80
    clear_hopper_settle_s: float = 1.20
    dump_clear_timeout_s: float = 26.0

    # Stage 5: Compact return to clean wide-bay apron pose (-3.10, 0.0, yaw=0.0)
    # matching the V7 pure-vision ACT in-distribution spawn box (y in [-0.48, +0.48], yaw in [-0.08, +0.08]).
    return_reverse_wheel: float = -2.30
    return_apron_x_m: float = -3.10
    return_apron_y_tol_m: float = 0.36
    return_apron_x_tol_m: float = 0.30
    return_apron_yaw_tol_rad: float = 0.085
    return_apron_steer_tol_rad: float = 0.07
    return_apron_speed_tol_m_s: float = 0.10
    return_forward_fast_wheel: float = 2.25
    return_forward_crawl_wheel: float = 0.90
    return_scoop_ready_boom_rad: float = -0.10
    return_scoop_ready_bucket_rad: float = 0.45
    return_timeout_s: float = 65.0

    # Slew limits for smooth non-scoop planner motions (physical units per 0.1 s step).
    planner_max_wheel_delta: float = 0.60
    planner_max_steer_delta: float = 0.12
    planner_max_boom_delta: float = 0.030
    planner_max_bucket_delta: float = 0.055
    planner_dump_bucket_delta: float = 0.130

    # Joint physical limits for planner commands.
    wheel_bounds: tuple[float, float] = (-3.20, 3.60)
    steer_bounds: tuple[float, float] = (-0.48, 0.48)
    boom_bounds: tuple[float, float] = (-0.17, 0.85)
    bucket_bounds: tuple[float, float] = (-0.88, 1.30)


class WideYardV7VCyclePlanner:
    """Deterministic short V-cycle multi-scoop supervisor for V7 Wide Yard."""

    def __init__(
        self,
        *,
        cfg: V7VCyclePlannerConfig | None = None,
        contract: V7MultiScoopContract | None = None,
    ) -> None:
        self.cfg = V7VCyclePlannerConfig() if cfg is None else cfg
        self.contract = contract or V7MultiScoopContract(
            target_cycles=int(self.cfg.target_cycles),
            episode_budget_s=float(self.cfg.episode_budget_s),
            local_scoop_budget_s=float(self.cfg.local_scoop_budget_s),
        )
        self.reset()

    def reset(self) -> None:
        self.stage: V7VCycleStage = V7VCycleStage.EXECUTE_SCOOP
        self.cycle_index: int = 1
        self.total_steps: int = 0
        self.stage_step: int = 0
        self.failure_reason: str | None = None

        self.stage_history: list[dict[str, Any]] = []
        self.cycle_records: list[dict[str, Any]] = []
        self.safety_flags: dict[str, bool] = {
            "loader_flipped": False,
            "loader_oob": False,
            "hopper_collision": False,
            "non_finite": False,
        }

        self._prev_cmd: V7PhysicalCommand | None = None
        self._scoop_hold_steps: int = 0
        self._cycle_start_step: int = 0
        self._cycle_baseline_hopper_ids: frozenset[int] = frozenset()
        self._cycle_baseline_hopper_mass_kg: float = 0.0
        self._cycle_baseline_captured: bool = False
        self._cycle_scooped_mass_kg: float = 0.0
        self._cycle_max_mass_kg: float = 0.0
        self._cycle_min_wall_clr_m: float = 5.0
        self._cycle_peak_abs_steer_rad: float = 0.0
        self._cycle_cut_lip_y_m: float = 0.0
        self._cycle_scoop_steps: int = 0

        # Substage tracking for V-apex, haul square-up, dump, and return.
        self._v_apex_unwinding: bool = False
        self._haul_leg: str = "north_gate"
        self._haul_resquare_steps: int = 0
        self._haul_stall_steps: int = 0
        self._dump_substage: str = "tip_and_shake"
        self._dump_substage_step: int = 0
        self._dump_clear_settle_steps: int = 0
        self._return_substage: str = "reverse_to_west"
        self._return_substage_step: int = 0
        self._return_still_steps: int = 0
        self._return_realign_count: int = 0

        # Signals consumed by the runner when entering a fresh scoop cycle.
        self.just_entered_scoop: bool = True
        self.just_finished_scoop: bool = False
        self.just_completed_cycle: bool = False
        self._pending_rock_flight_summary: dict[str, Any] = {}

    @property
    def is_done(self) -> bool:
        return self.stage in (V7VCycleStage.COMPLETE, V7VCycleStage.FAILED)

    @property
    def elapsed_s(self) -> float:
        return self.total_steps * float(self.cfg.step_dt)

    def attach_scoop_telemetry(
        self,
        *,
        cut_lip_y_m: float,
        rock_flight_summary: dict[str, Any],
    ) -> None:
        """Called by the eval runner right when scoop hands off to record diagnostics."""
        self._cycle_cut_lip_y_m = float(cut_lip_y_m)
        self._pending_rock_flight_summary = dict(rock_flight_summary)

    def _enter_stage(self, next_stage: V7VCycleStage, *, note: str = "") -> None:
        self.stage_history.append(
            {
                "from": self.stage.value,
                "to": next_stage.value,
                "cycle": self.cycle_index,
                "step": self.total_steps,
                "elapsed_s": round(self.elapsed_s, 2),
                "stage_steps": self.stage_step,
                "note": note,
            }
        )
        self.stage = next_stage
        self.stage_step = 0
        if next_stage == V7VCycleStage.EXECUTE_SCOOP:
            self._scoop_hold_steps = 0
            self._cycle_start_step = self.total_steps
            self._cycle_baseline_captured = False
            self._cycle_scooped_mass_kg = 0.0
            self._cycle_max_mass_kg = 0.0
            self._cycle_min_wall_clr_m = 5.0
            self._cycle_peak_abs_steer_rad = 0.0
            self._cycle_cut_lip_y_m = 0.0
            self._cycle_scoop_steps = 0
            self._pending_rock_flight_summary = {}
            self.just_entered_scoop = True
        elif next_stage == V7VCycleStage.REVERSE_TO_V_APEX:
            self._v_apex_unwinding = False
            self.just_finished_scoop = True
        elif next_stage == V7VCycleStage.HAUL_TO_HOPPER:
            self._haul_leg = "north_gate"
            self._haul_resquare_steps = 0
            self._haul_stall_steps = 0
        elif next_stage == V7VCycleStage.DUMP_AND_CLEAR:
            self._dump_substage = "tip_and_shake"
            self._dump_substage_step = 0
            self._dump_clear_settle_steps = 0
        elif next_stage == V7VCycleStage.RETURN_TO_APRON:
            self._return_substage = "reverse_to_west"
            self._return_substage_step = 0
            self._return_still_steps = 0
            self._return_realign_count = 0

    def _fail(self, reason: str) -> None:
        self.failure_reason = reason
        self._enter_stage(V7VCycleStage.FAILED, note=reason)

    def _zbar_carry_bucket(self, boom_pos: float) -> float:
        """Self-leveling bucket angle keeping a steady ~-54 deg cradle as boom rises."""
        return _clamp(
            float(boom_pos) + float(self.cfg.zbar_carry_world_pitch_rad),
            self.cfg.bucket_bounds[0],
            0.25,
        )

    def _smooth_cmd(
        self,
        snap: V7VCycleSnapshot,
        wheel: float,
        steer: float,
        boom: float,
        bucket: float,
        *,
        dump_valve_fast: bool = False,
    ) -> V7PhysicalCommand:
        if self._prev_cmd is None:
            self._prev_cmd = V7PhysicalCommand(
                wheel_vel_rad_s=_clamp(snap.wheel_vel_mean, *self.cfg.wheel_bounds),
                steer_rad=_clamp(snap.steering_rad, *self.cfg.steer_bounds),
                boom_rad=_clamp(snap.boom_rad, *self.cfg.boom_bounds),
                bucket_rad=_clamp(snap.bucket_rad, *self.cfg.bucket_bounds),
                dump_valve_fast=False,
            )
        p = self._prev_cmd
        bk_lim = (
            self.cfg.planner_dump_bucket_delta
            if dump_valve_fast
            else self.cfg.planner_max_bucket_delta
        )
        cmd = V7PhysicalCommand(
            wheel_vel_rad_s=_clamp(
                p.wheel_vel_rad_s
                + _clamp(wheel - p.wheel_vel_rad_s, -self.cfg.planner_max_wheel_delta, self.cfg.planner_max_wheel_delta),
                *self.cfg.wheel_bounds,
            ),
            steer_rad=_clamp(
                p.steer_rad
                + _clamp(steer - p.steer_rad, -self.cfg.planner_max_steer_delta, self.cfg.planner_max_steer_delta),
                *self.cfg.steer_bounds,
            ),
            boom_rad=_clamp(
                p.boom_rad
                + _clamp(boom - p.boom_rad, -self.cfg.planner_max_boom_delta, self.cfg.planner_max_boom_delta),
                *self.cfg.boom_bounds,
            ),
            bucket_rad=_clamp(
                p.bucket_rad
                + _clamp(bucket - p.bucket_rad, -bk_lim, bk_lim),
                *self.cfg.bucket_bounds,
            ),
            dump_valve_fast=bool(dump_valve_fast),
        )
        self._prev_cmd = cmd
        return cmd

    def step(
        self,
        snap: V7VCycleSnapshot,
        *,
        scoop_cmd: V7PhysicalCommand | None = None,
    ) -> V7PhysicalCommand | None:
        """Advance planner by 1 step (0.1 s).

        When `self.stage == V7VCycleStage.EXECUTE_SCOOP`, the caller supplies `scoop_cmd`
        computed by the zero-privileged V7 vision policy + smooth hydraulic filter.
        For all non-scoop stages, the planner generates the deterministic V-cycle command.
        """
        self.just_entered_scoop = False
        self.just_finished_scoop = False
        self.just_completed_cycle = False

        if self.is_done:
            return None

        # 1. Global safety & episode time-budget guards in EVERY stage.
        for key in self.safety_flags:
            if snap.safety_flags.get(key, False):
                self.safety_flags[key] = True
                self._fail(f"safety_violation:{key}")
                return None
        if self.elapsed_s >= self.cfg.episode_budget_s:
            self._fail("episode_budget_exceeded")
            return None

        cmd = self._dispatch(snap, scoop_cmd)
        if cmd is not None:
            self.total_steps += 1
            self.stage_step += 1
        return cmd

    def _dispatch(
        self,
        snap: V7VCycleSnapshot,
        scoop_cmd: V7PhysicalCommand | None,
    ) -> V7PhysicalCommand | None:
        stage_elapsed_s = self.stage_step * float(self.cfg.step_dt)

        if self.stage == V7VCycleStage.EXECUTE_SCOOP:
            if not self._cycle_baseline_captured:
                self._cycle_baseline_hopper_ids = snap.stable_hopper_ids
                self._cycle_baseline_hopper_mass_kg = float(snap.stable_hopper_mass_kg)
                self._cycle_baseline_captured = True
            return self._step_execute_scoop(snap, scoop_cmd, stage_elapsed_s)

        if self.stage == V7VCycleStage.REVERSE_TO_V_APEX:
            return self._step_reverse_to_v_apex(snap, stage_elapsed_s)

        if self.stage == V7VCycleStage.HAUL_TO_HOPPER:
            return self._step_haul_to_hopper(snap, stage_elapsed_s)

        if self.stage == V7VCycleStage.DUMP_AND_CLEAR:
            return self._step_dump_and_clear(snap, stage_elapsed_s)

        if self.stage == V7VCycleStage.RETURN_TO_APRON:
            return self._step_return_to_apron(snap, stage_elapsed_s)

        return None

    def _step_execute_scoop(
        self,
        snap: V7VCycleSnapshot,
        scoop_cmd: V7PhysicalCommand | None,
        stage_elapsed_s: float,
    ) -> V7PhysicalCommand | None:
        self._cycle_max_mass_kg = max(self._cycle_max_mass_kg, float(snap.contained_mass_kg))
        self._cycle_min_wall_clr_m = min(self._cycle_min_wall_clr_m, float(snap.bay_wall_clearance_m))
        self._cycle_peak_abs_steer_rad = max(self._cycle_peak_abs_steer_rad, abs(float(snap.steering_rad)))
        self._cycle_scoop_steps = self.stage_step + 1

        # Strictly onboard-observable handoff condition (zero privileged rock mass!).
        handoff_ready = (
            snap.scoop_odom_max_dx_m >= self.cfg.scoop_handoff_min_odom_max_dx_m
            and snap.root_x_m <= self.cfg.scoop_handoff_max_root_x_m
            and snap.boom_rad >= self.cfg.scoop_handoff_min_boom_rad
            and snap.bucket_rad <= self.cfg.scoop_handoff_max_bucket_rad
        )
        self._scoop_hold_steps = (self._scoop_hold_steps + 1) if handoff_ready else 0
        hold_req = max(1, round(self.cfg.scoop_handoff_hold_s / float(self.cfg.step_dt)))

        if self._scoop_hold_steps >= hold_req:
            self._cycle_scooped_mass_kg = float(snap.contained_mass_kg)
            self._prev_cmd = V7PhysicalCommand(
                wheel_vel_rad_s=_clamp(snap.wheel_vel_mean, *self.cfg.wheel_bounds),
                steer_rad=_clamp(snap.steering_rad, *self.cfg.steer_bounds),
                boom_rad=_clamp(snap.boom_rad, *self.cfg.boom_bounds),
                bucket_rad=_clamp(snap.bucket_rad, *self.cfg.bucket_bounds),
                dump_valve_fast=False,
            )
            self._enter_stage(
                V7VCycleStage.REVERSE_TO_V_APEX,
                note=f"scoop_done_mass={self._cycle_scooped_mass_kg:.1f}kg",
            )
            return self._dispatch(snap, None)

        if stage_elapsed_s >= self.cfg.local_scoop_budget_s:
            # If the policy ran out of time while holding a curled load near bay mouth,
            # let haul-and-dump run so actual delivered mass is transparently evaluated;
            # otherwise record an explicit scoop timeout failure.
            if (
                snap.scoop_odom_max_dx_m >= self.cfg.scoop_handoff_min_odom_max_dx_m
                and snap.bucket_rad <= -0.35
                and snap.root_x_m <= 5.5
            ):
                self._cycle_scooped_mass_kg = float(snap.contained_mass_kg)
                self._prev_cmd = V7PhysicalCommand(
                    wheel_vel_rad_s=0.0,
                    steer_rad=_clamp(snap.steering_rad, *self.cfg.steer_bounds),
                    boom_rad=_clamp(snap.boom_rad, *self.cfg.boom_bounds),
                    bucket_rad=_clamp(snap.bucket_rad, *self.cfg.bucket_bounds),
                    dump_valve_fast=False,
                )
                self._enter_stage(
                    V7VCycleStage.REVERSE_TO_V_APEX,
                    note=f"scoop_budget_handoff_mass={self._cycle_scooped_mass_kg:.1f}kg",
                )
                return self._dispatch(snap, None)
            self._fail(f"cycle_{self.cycle_index}_scoop_timeout_mass={snap.contained_mass_kg:.1f}kg")
            return None

        if scoop_cmd is None:
            raise ValueError("EXECUTE_SCOOP stage requires a non-None scoop_cmd from the policy.")
        self._prev_cmd = scoop_cmd
        return scoop_cmd

    def _step_reverse_to_v_apex(
        self,
        snap: V7VCycleSnapshot,
        stage_elapsed_s: float,
    ) -> V7PhysicalCommand | None:
        boom_target = self.cfg.carry_boom_rad
        bucket_target = self._zbar_carry_bucket(snap.boom_rad)

        # Compute bearing from current loader root directly to the hopper dump center!
        angle_to_hopper = math.atan2(
            self.cfg.hopper_aim_y_m - snap.root_y_m,
            self.cfg.hopper_line_x_m - snap.root_x_m,
        )
        dist_to_hopper = math.hypot(
            self.cfg.hopper_line_x_m - snap.root_x_m,
            self.cfg.hopper_aim_y_m - snap.root_y_m,
        )

        # Turning-radius-invariant V-apex gate:
        # Clear of bay (x <= 2.2), safe approach distance (>= 7.5 m), hopper bearing in [-110, -50] deg,
        # and loader's rear chassis heading already pointed within ~8 deg of the hopper!
        aimed_at_hopper = (
            snap.root_x_m <= 2.20
            and dist_to_hopper >= 7.50
            and self.cfg.v_apex_min_hopper_angle_rad <= angle_to_hopper <= self.cfg.v_apex_max_hopper_angle_rad
            and snap.rear_heading_rad <= (angle_to_hopper + self.cfg.v_apex_aim_tol_rad)
        )
        # Guard against backing off the west/north workpad edge (workpad spans x >= -11.0).
        edge_guard = (snap.root_x_m <= -9.20) or (snap.root_y_m >= 7.50)

        if aimed_at_hopper or edge_guard:
            self._v_apex_unwinding = True

        if self._v_apex_unwinding:
            if abs(snap.steering_rad) <= 0.10 or stage_elapsed_s >= self.cfg.v_apex_timeout_s:
                self._enter_stage(
                    V7VCycleStage.HAUL_TO_HOPPER,
                    note=(
                        f"apex=({snap.root_x_m:.2f},{snap.root_y_m:.2f}),"
                        f"ryaw={math.degrees(snap.rear_heading_rad):.1f}deg,"
                        f"hop_brg={math.degrees(angle_to_hopper):.1f}deg"
                    ),
                )
                return self._dispatch(snap, None)
            return self._smooth_cmd(snap, 0.0, 0.0, boom_target, bucket_target)

        if stage_elapsed_s >= self.cfg.v_apex_timeout_s:
            self._enter_stage(
                V7VCycleStage.HAUL_TO_HOPPER,
                note="v_apex_timeout_proceed",
            )
            return self._dispatch(snap, None)

        # If still deep in the bay (x > 3.6), back slightly straighter first so bucket exits walls;
        # otherwise apply full +0.48 rad left steer in reverse to swing the front nose smoothly
        # clockwise until rear_heading aims straight at the hopper!
        if snap.root_x_m > 3.60:
            steer_cmd = _clamp(-0.6 * snap.front_heading_rad, -0.22, 0.22)
        else:
            steer_cmd = 0.48
        return self._smooth_cmd(snap, self.cfg.v_apex_reverse_wheel, steer_cmd, boom_target, bucket_target)

    def _step_haul_to_hopper(
        self,
        snap: V7VCycleSnapshot,
        stage_elapsed_s: float,
    ) -> V7PhysicalCommand | None:
        if stage_elapsed_s >= self.cfg.haul_timeout_s:
            self._fail(
                f"cycle_{self.cycle_index}_haul_timeout_pos=({snap.root_x_m:.2f},{snap.root_y_m:.2f})"
            )
            return None

        # Onboard forward-kinematics estimate of bucket center relative to hopper interior.
        bkt_x, bkt_y, _bkt_z = compute_bucket_center_world_xy(
            snap.root_x_m,
            snap.root_y_m,
            snap.front_heading_rad,
            snap.boom_rad,
            snap.bucket_rad,
        )
        hx0, hx1 = HOPPER_INTERIOR_X_BOUNDS
        hy_lo, hy_hi = self.cfg.hopper_dump_bucket_y_target_range
        bkt_over_x = (hx0 + self.cfg.hopper_dump_bucket_x_margin_m) <= bkt_x <= (
            hx1 - self.cfg.hopper_dump_bucket_x_margin_m
        )
        bkt_over_y = hy_lo <= bkt_y <= hy_hi
        heading_ok = (
            self.cfg.hopper_dump_min_heading_rad
            <= snap.front_heading_rad
            <= self.cfg.hopper_dump_max_heading_rad
        )

        dist_root_to_hopper = math.hypot(
            self.cfg.hopper_line_x_m - snap.root_x_m,
            self.cfg.hopper_aim_y_m - snap.root_y_m,
        )
        dist_bkt_to_hopper = math.hypot(
            self.cfg.hopper_line_x_m - bkt_x,
            self.cfg.hopper_aim_y_m - bkt_y,
        )

        # Z-bar self-leveling pre-lift smoothly raises boom to 0.68 rad before reaching hopper rim!
        near_hopper = dist_root_to_hopper <= self.cfg.hopper_prelift_dist_m
        boom_target = self.cfg.dump_boom_rad if near_hopper else self.cfg.carry_boom_rad
        bucket_target = self._zbar_carry_bucket(snap.boom_rad)

        # Dump readiness: bucket cleanly centered over hopper interior, boom high enough
        # to clear 1.35 m wall, and chassis safely clear of hopper outer walls!
        if (
            bkt_over_x
            and bkt_over_y
            and heading_ok
            and snap.hopper_chassis_clearance_m >= self.cfg.hopper_min_safe_chassis_clr_m
        ):
            if snap.boom_rad >= self.cfg.hopper_dump_min_boom_rad:
                self._enter_stage(
                    V7VCycleStage.DUMP_AND_CLEAR,
                    note=(
                        f"bkt=({bkt_x:.2f},{bkt_y:.2f}),"
                        f"hdg={math.degrees(snap.front_heading_rad):.1f}deg,"
                        f"clr={snap.hopper_chassis_clearance_m:.2f}m"
                    ),
                )
                return self._dispatch(snap, None)
            # Hold wheels stationary while boom finishes lifting cleanly to >= 0.60 rad!
            return self._smooth_cmd(snap, 0.0, snap.steering_rad, self.cfg.dump_boom_rad, bucket_target)

        # Safety guard: if chassis nears hopper misaligned or loader stalls, back cleanly along
        # reverse bearing to re-aim straight at the hopper.
        if self._haul_resquare_steps == 0 and stage_elapsed_s >= 2.0 and snap.root_speed_m_s < 0.08:
            self._haul_stall_steps += 1
        else:
            self._haul_stall_steps = 0

        too_close_misaligned = (
            snap.hopper_chassis_clearance_m <= (self.cfg.hopper_min_safe_chassis_clr_m + 0.06)
            and (not (bkt_over_x and bkt_over_y and heading_ok))
        )
        stalled = self._haul_stall_steps >= 15
        if (too_close_misaligned or stalled) and self._haul_resquare_steps == 0:
            self._haul_resquare_steps = 28
            self._haul_stall_steps = 0

        if self._haul_resquare_steps > 0:
            self._haul_resquare_steps -= 1
            angle_to_hopper = math.atan2(
                self.cfg.hopper_aim_y_m - snap.root_y_m,
                self.cfg.hopper_line_x_m - snap.root_x_m,
            )
            # If we approached too shallow from the west (heading > -50 deg), back out with
            # +0.46 steer (CW nose swing) so we gain north/south alignment instead of retracing!
            if snap.front_heading_rad > (self.cfg.hopper_dump_max_heading_rad - 0.06):
                steer_rev = 0.46
            else:
                # In reverse, +steer decreases rear_heading (CW), -steer increases rear_heading (CCW).
                yaw_err = _wrap_angle(angle_to_hopper - snap.rear_heading_rad)
                steer_rev = _clamp(-1.8 * yaw_err, -0.46, 0.46)
            return self._smooth_cmd(snap, -1.90, steer_rev, self.cfg.carry_boom_rad, bucket_target)

        # Direct straight-in steering toward hopper dump center (1.60, -7.35), with an
        # automatic north-apron curve waypoint when starting far west (angle > -50 deg,
        # e.g., after a far-left twin-peak scoop) so the loader NEVER approaches the west
        # corner at a shallow angle!
        angle_to_hopper = math.atan2(
            self.cfg.hopper_aim_y_m - snap.root_y_m,
            self.cfg.hopper_line_x_m - snap.root_x_m,
        )
        if angle_to_hopper > -0.86 and snap.root_y_m > -0.20 and snap.root_x_m < -3.50:
            aim_x = self.cfg.hopper_line_x_m
            aim_y = -2.20
        else:
            aim_x = self.cfg.hopper_line_x_m
            aim_y = self.cfg.hopper_aim_y_m
        steer_target_angle = math.atan2(aim_y - snap.root_y_m, aim_x - snap.root_x_m)
        heading_err = _wrap_angle(steer_target_angle - snap.front_heading_rad)
        steer_cmd = _clamp(self.cfg.haul_steer_gain * heading_err, -0.48, 0.48)

        if dist_bkt_to_hopper < 2.20 or abs(heading_err) > 0.35:
            wheel_cmd = self.cfg.haul_slow_wheel
        else:
            wheel_cmd = self.cfg.haul_fast_wheel

        # If bucket slightly overshot past south margin while centered, crawl gently back.
        if bkt_y < hy_lo and bkt_over_x and heading_ok:
            wheel_cmd = -0.85
            steer_cmd = 0.0

        return self._smooth_cmd(snap, wheel_cmd, steer_cmd, boom_target, bucket_target)

    def _step_dump_and_clear(
        self,
        snap: V7VCycleSnapshot,
        stage_elapsed_s: float,
    ) -> V7PhysicalCommand | None:
        if stage_elapsed_s >= self.cfg.dump_clear_timeout_s:
            self._fail(f"cycle_{self.cycle_index}_dump_clear_timeout_sub={self._dump_substage}")
            return None

        sub_s = self._dump_substage_step * float(self.cfg.step_dt)

        if self._dump_substage == "tip_and_shake":
            # Hold wheels stationary over hopper mouth:
            # 1) Open bucket past +0.85 rad at boom=0.68 (high above 1.35 m rim),
            # 2) Dip boom smoothly to 0.52 rad while tipping bucket to +1.30 rad so world pitch
            #    reaches +44.7 deg (> 39.4 deg rock friction angle!) and empties 100% of load!
            # 3) Gently shake until bucket is empty (<= 25 kg) or max tip time reached.
            emptied_clean = (
                sub_s >= self.cfg.dump_tip_min_s
                and snap.contained_mass_kg <= 25.0
            )
            finished_shake = (
                sub_s >= (self.cfg.dump_tip_min_s + self.cfg.dump_shake_s)
                and snap.contained_mass_kg <= 45.0
            )
            if emptied_clean or finished_shake or sub_s >= self.cfg.dump_max_tip_s:
                self._dump_substage = "lift_clear_rim"
                self._dump_substage_step = 0
                return self._step_dump_and_clear(snap, stage_elapsed_s)

            boom_t = self.cfg.dump_pour_boom_rad if snap.bucket_rad >= 0.70 else self.cfg.dump_boom_rad
            if sub_s < self.cfg.dump_tip_min_s:
                bucket_target = self.cfg.dump_bucket_open_rad
            else:
                half_steps = max(1, round(self.cfg.dump_shake_half_period_s / float(self.cfg.step_dt)))
                shake_step = self._dump_substage_step - round(
                    self.cfg.dump_tip_min_s / float(self.cfg.step_dt)
                )
                shake_in = (max(0, shake_step) // half_steps) % 2 == 1
                bucket_target = (
                    self.cfg.dump_bucket_shake_rad if shake_in else self.cfg.dump_bucket_open_rad
                )
            self._dump_substage_step += 1
            # Instant zero-wheel brake (plus gentle reverse hold if chassis crept < 0.30 m)
            # so forward coasting or bucket CG shift can NEVER creep into the hopper wall!
            brake_wheel = -0.30 if snap.hopper_chassis_clearance_m < 0.30 else 0.0
            cmd = self._smooth_cmd(
                snap,
                brake_wheel,
                snap.steering_rad,
                boom_t,
                bucket_target,
                dump_valve_fast=True,
            )
            cmd = V7PhysicalCommand(
                wheel_vel_rad_s=brake_wheel,
                steer_rad=cmd.steer_rad,
                boom_rad=cmd.boom_rad,
                bucket_rad=cmd.bucket_rad,
                dump_valve_fast=True,
            )
            self._prev_cmd = cmd
            return cmd

        if self._dump_substage == "lift_clear_rim":
            # Briefly raise boom back to 0.66 & curl empty bucket to +0.45 so cutting lip clears
            # the 1.35 m hopper rim by >1.0 m before reversing back out!
            self._dump_substage_step += 1
            if sub_s >= self.cfg.dump_lift_clear_s or (snap.boom_rad >= 0.60 and snap.bucket_rad <= 0.70):
                self._dump_substage = "back_clear_and_verify"
                self._dump_substage_step = 0
                self._dump_clear_settle_steps = 0
                return self._step_dump_and_clear(snap, stage_elapsed_s)
            return self._smooth_cmd(
                snap,
                0.0,
                0.0,
                self.cfg.dump_boom_rad,
                0.45,
                dump_valve_fast=True,
            )

        # Substage: back_clear_and_verify (reverse straight out of hopper zone, then settle & log).
        self._dump_substage_step += 1
        clear_of_hopper = snap.root_y_m >= self.cfg.clear_hopper_min_root_y_m
        if not clear_of_hopper:
            boom_t = self.cfg.dump_boom_rad if snap.root_y_m < -0.90 else 0.40
            return self._smooth_cmd(
                snap,
                self.cfg.clear_hopper_reverse_wheel,
                0.0,
                boom_t,
                0.45,
                dump_valve_fast=True,
            )

        # Hold briefly while dumped rocks finish settling inside hopper, then record cycle!
        self._dump_clear_settle_steps += 1
        settle_req = max(1, round(self.cfg.clear_hopper_settle_s / float(self.cfg.step_dt)))
        if self._dump_clear_settle_steps < settle_req:
            return self._smooth_cmd(snap, 0.0, 0.0, 0.36, 0.55)

        # Verify & record completed cycle using unique rock IDs stably inside hopper.
        new_ids = sorted(snap.stable_hopper_ids - self._cycle_baseline_hopper_ids)
        lost_ids = sorted(self._cycle_baseline_hopper_ids - snap.stable_hopper_ids)
        new_mass_kg = max(0.0, float(snap.stable_hopper_mass_kg) - self._cycle_baseline_hopper_mass_kg)
        # Approximate lost mass proportionally if any earlier rocks were knocked out.
        if lost_ids and len(self._cycle_baseline_hopper_ids) > 0:
            avg_rock_mass = self._cycle_baseline_hopper_mass_kg / len(self._cycle_baseline_hopper_ids)
            lost_mass_kg = float(len(lost_ids)) * avg_rock_mass
        else:
            lost_mass_kg = 0.0

        rec = {
            "cycle": self.cycle_index,
            "scooped_mass_kg": round(self._cycle_scooped_mass_kg, 2),
            "max_scoop_mass_kg": round(self._cycle_max_mass_kg, 2),
            "new_delivered_ids": new_ids,
            "new_delivered_rocks": len(new_ids),
            "new_delivered_mass_kg": round(new_mass_kg, 2),
            "cumulative_hopper_mass_kg": round(float(snap.stable_hopper_mass_kg), 2),
            "residual_mass_kg": round(float(snap.contained_mass_kg), 2),
            "lost_earlier_rocks": len(lost_ids),
            "lost_earlier_mass_kg": round(lost_mass_kg, 2),
            "cut_lip_y_m": round(self._cycle_cut_lip_y_m, 3),
            "peak_abs_steer_deg": round(math.degrees(self._cycle_peak_abs_steer_rad), 2),
            "min_bay_wall_clearance_m": round(self._cycle_min_wall_clr_m, 3),
            "wall_safe": bool(self._cycle_min_wall_clr_m >= 0.0),
            "scoop_steps": int(self._cycle_scoop_steps),
            "cycle_steps": int(self.total_steps - self._cycle_start_step),
            "cycle_seconds": round((self.total_steps - self._cycle_start_step) * float(self.cfg.step_dt), 2),
            "rock_flight": dict(self._pending_rock_flight_summary),
        }
        self.cycle_records.append(rec)
        self.just_completed_cycle = True

        if self.cycle_index >= self.cfg.target_cycles:
            self._enter_stage(
                V7VCycleStage.COMPLETE,
                note=f"completed_{self.cycle_index}_cycles_total={snap.stable_hopper_mass_kg:.1f}kg",
            )
            return None

        self.cycle_index += 1
        self._enter_stage(
            V7VCycleStage.RETURN_TO_APRON,
            note=f"cycle_{self.cycle_index - 1}_deliv={new_mass_kg:.1f}kg_return_for_cycle_{self.cycle_index}",
        )
        return self._dispatch(snap, None)

    def _step_return_to_apron(
        self,
        snap: V7VCycleSnapshot,
        stage_elapsed_s: float,
    ) -> V7PhysicalCommand | None:
        if stage_elapsed_s >= self.cfg.return_timeout_s:
            self._fail(
                f"cycle_{self.cycle_index}_return_timeout_sub={self._return_substage}"
                f"_pos=({snap.root_x_m:.2f},{snap.root_y_m:.2f})"
            )
            return None

        self._return_substage_step += 1
        # Lower empty bucket smoothly toward V7 scoop-ready posture once clear of hopper.
        boom_t = self.cfg.return_scoop_ready_boom_rad if snap.root_y_m > -0.5 else 0.30
        bucket_t = self.cfg.return_scoop_ready_bucket_rad

        if self._return_substage == "reverse_to_west":
            # 5a) Reverse CCW from hopper (1.60, -0.4, ryaw~-60..-90) past ryaw=0 into slight
            # +yaw (+22 deg) so reversing pulls y back down toward y=0 while heading west to x <= -8.0 m,
            # then unwind gently back toward ryaw=0 so forward_to_apron launches cleanly east!
            if snap.rear_heading_rad < 0.0 and snap.root_x_m > -6.80:
                steer_cmd = -0.48
            elif snap.root_x_m > -8.20:
                des_rear_yaw = _clamp(math.atan2(0.95 * snap.root_y_m, 2.80), -0.46, 0.46)
                yaw_err = _wrap_angle(des_rear_yaw - snap.rear_heading_rad)
                steer_cmd = _clamp(-2.10 * yaw_err, -0.48, 0.48)
            else:
                yaw_err = _wrap_angle(0.0 - snap.rear_heading_rad)
                steer_cmd = _clamp(-2.20 * yaw_err, -0.48, 0.48)
            if (snap.root_x_m <= -8.40 and abs(snap.rear_heading_rad) <= 0.25) or (snap.root_x_m <= -9.60):
                self._return_substage = "unwind_west"
                self._return_substage_step = 0
                return self._step_return_to_apron(snap, stage_elapsed_s)
            return self._smooth_cmd(snap, self.cfg.return_reverse_wheel, steer_cmd, boom_t, bucket_t)

        if self._return_substage == "unwind_west":
            if abs(snap.steering_rad) <= 0.08 or self._return_substage_step >= 10:
                self._return_substage = "forward_to_apron"
                self._return_substage_step = 0
                return self._step_return_to_apron(snap, stage_elapsed_s)
            return self._smooth_cmd(snap, 0.0, 0.0, boom_t, bucket_t)

        if self._return_substage == "forward_to_apron":
            # 5b) Pure-pursuit along the y = 0.0 centerline from west staging (-8.2 -> +0.8 m).
            # Lookahead 3.6 m naturally flares front_heading -> 0.0 as y -> 0.0!
            # Carry empty bucket slightly raised (boom=0.12) while aligning, lower to -0.10 at settle.
            align_boom = 0.12 if snap.root_x_m > -2.50 else boom_t
            x_err = self.cfg.return_apron_x_m - snap.root_x_m
            des_hdg = math.atan2(-snap.root_y_m, 2.80)
            hdg_err = _wrap_angle(des_hdg - snap.front_heading_rad)
            steer_cmd = _clamp(2.10 * hdg_err, -0.48, 0.48)

            aligned_now = (
                abs(snap.root_y_m) <= self.cfg.return_apron_y_tol_m
                and abs(snap.front_heading_rad) <= self.cfg.return_apron_yaw_tol_rad
                and abs(snap.rear_heading_rad) <= self.cfg.return_apron_yaw_tol_rad
            )
            if x_err <= 0.08 and aligned_now:
                if snap.root_x_m <= self.cfg.return_apron_x_m + 0.25:
                    self._return_substage = "settle_at_apron"
                else:
                    self._return_substage = "straight_back_to_apron"
                self._return_substage_step = 0
                self._return_still_steps = 0
                return self._step_return_to_apron(snap, stage_elapsed_s)

            if snap.root_x_m >= 0.80:
                self._return_substage = "straight_back_to_apron"
                self._return_substage_step = 0
                return self._step_return_to_apron(snap, stage_elapsed_s)

            wheel_cmd = (
                self.cfg.return_forward_crawl_wheel
                if (x_err < 1.20 and aligned_now) or abs(hdg_err) > 0.45
                else self.cfg.return_forward_fast_wheel
            )
            return self._smooth_cmd(snap, wheel_cmd, steer_cmd, align_boom, bucket_t)

        if self._return_substage == "straight_back_to_apron":
            # 5c) Reverse pure-pursuit along y=0 back to x = -3.10 m.
            x_err = snap.root_x_m - self.cfg.return_apron_x_m
            if x_err <= 0.08:
                aligned_ok = (
                    abs(snap.root_y_m) <= self.cfg.return_apron_y_tol_m
                    and abs(snap.front_heading_rad) <= self.cfg.return_apron_yaw_tol_rad
                )
                if aligned_ok or self._return_realign_count >= 2:
                    self._return_substage = "settle_at_apron"
                    self._return_substage_step = 0
                    self._return_still_steps = 0
                    return self._step_return_to_apron(snap, stage_elapsed_s)
                self._return_realign_count += 1
                self._return_substage = "reverse_to_west"
                self._return_substage_step = 0
                return self._step_return_to_apron(snap, stage_elapsed_s)
            # Target point on y=0 at (x - 4.0, 0): desired_rev = atan2(-y, -4.0) => rear_yaw = atan2(y, 4.0).
            des_rear_yaw = math.atan2(snap.root_y_m, 4.00)
            yaw_err = _wrap_angle(des_rear_yaw - snap.rear_heading_rad)
            steer_cmd = _clamp(-1.90 * yaw_err, -0.42, 0.42)
            wheel_cmd = -0.85 if x_err < 1.20 else -1.90
            return self._smooth_cmd(snap, wheel_cmd, steer_cmd, boom_t, bucket_t)

        # Substage: settle_at_apron (stop wheels, unwind steer, verify exact V7 scoop-ready posture).
        ready_pose = (
            abs(snap.root_speed_m_s) <= self.cfg.return_apron_speed_tol_m_s
            and abs(snap.steering_rad) <= self.cfg.return_apron_steer_tol_rad
            and abs(snap.boom_rad - self.cfg.return_scoop_ready_boom_rad) <= 0.08
            and abs(snap.bucket_rad - self.cfg.return_scoop_ready_bucket_rad) <= 0.12
        )
        self._return_still_steps = (self._return_still_steps + 1) if ready_pose else 0
        if self._return_still_steps >= 3 or self._return_substage_step >= 25:
            self._enter_stage(
                V7VCycleStage.EXECUTE_SCOOP,
                note=(
                    f"apron_ready=({snap.root_x_m:.2f},{snap.root_y_m:.2f},"
                    f"yaw={math.degrees(snap.front_heading_rad):.1f}deg)"
                ),
            )
            # Return a clean stationary hold command (NOT None, which signals terminal done!)
            # so the next loop iteration enters Cycle K+1 EXECUTE_SCOOP cleanly!
            cmd = self._smooth_cmd(snap, 0.0, 0.0, boom_t, bucket_t)
            cmd = V7PhysicalCommand(0.0, cmd.steer_rad, cmd.boom_rad, cmd.bucket_rad, False)
            self._prev_cmd = cmd
            return cmd
        cmd = self._smooth_cmd(snap, 0.0, 0.0, boom_t, bucket_t)
        cmd = V7PhysicalCommand(0.0, cmd.steer_rad, cmd.boom_rad, cmd.bucket_rad, False)
        self._prev_cmd = cmd
        return cmd


__all__ = [
    "V7PhysicalCommand",
    "V7VCyclePlannerConfig",
    "V7VCycleSnapshot",
    "V7VCycleStage",
    "WideYardV7VCyclePlanner",
]
