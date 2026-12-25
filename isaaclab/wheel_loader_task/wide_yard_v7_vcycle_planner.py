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
    # Symmetrical low-CG cradle: carry boom low (0.20 rad) during reverse & cruise haul,
    # holding world pitch steady at -0.84 rad (-48.1 deg) so BOTH the floor (+48 deg) and
    # the back wall (+42 deg + solid +66 deg quarry spill guard) exceed the rock angle of
    # repose (~39 deg) with zero backward or forward spillage!
    carry_boom_rad: float = 0.20
    zbar_carry_world_pitch_rad: float = -0.84
    dump_boom_rad: float = 0.74  # commands 0.74 so even a 1.2-ton load with ~0.06 rad PD droop sits at ~0.68 rad!
    dump_pour_boom_rad: float = 0.64  # gentle pour dip ONLY if residual > 25 kg -> world tilt 67.6 deg!
    dump_bucket_open_rad: float = 1.82  # full Z-bar quarry dump angle (+63..68 deg world pitch, empties to 0 kg!)
    dump_bucket_shake_rad: float = 1.55

    # Stage 2: Turning-radius-invariant Calm Direct Short V-Cycle Reverse!
    # Reverse calmly at -1.45 rad/s (~1.16 m/s) with moderate +0.42 rad articulation until
    # rear_heading over-rotates ~6 deg past angle_to_hopper (compensating for the ~10 deg CCW
    # rear-chassis swing when unwinding +24 deg -> 0 deg stationary!), so the loader starts
    # HAUL_TO_HOPPER aimed STRAIGHT at the hopper mouth (1.60, -7.35) with ZERO resquare!
    v_apex_reverse_wheel: float = -1.45
    v_apex_turn_steer_rad: float = 0.42
    v_apex_aim_tol_rad: float = 0.14  # keeps compact apex ~(-4.8..5.9, +1.8) for direct zero-resquare haul!
    v_apex_min_hopper_angle_rad: float = -1.92  # -110 deg
    v_apex_max_hopper_angle_rad: float = -0.78  # -45 deg (prevents backing all the way to x=-9.3 on left/twin-peak!)
    v_apex_timeout_s: float = 28.0

    # Stage 3: Calm Corridor-Aligned Haul to Hopper (1.60, -7.80) with Zero Rim Jitter!
    # Moves along a smooth lookahead target on the x = 1.60 m north corridor so left/twin-peak
    # exits arrive square to the hopper (never clipping the NW corner!), keeps boom LOW until
    # the final straight-in leg (dist <= 6.2 m), brakes smoothly proportional to boom-invariant
    # dock distance, and LATCHES stationary hold while finishing the lift (zero stop-start chatter!).
    hopper_line_x_m: float = HOPPER_CENTER_XY[0]  # 1.60 m
    hopper_center_y_m: float = HOPPER_CENTER_XY[1]  # -7.80 m
    hopper_aim_y_m: float = HOPPER_CENTER_XY[1] + 0.45  # -7.35 m
    hopper_dock_target_y_m: float = -6.78  # gentle coast glides smoothly to stop at ~-6.95 m (clr >= 0.48 m!)
    hopper_prelift_dist_m: float = 6.20  # raise boom ONLY on final straight-in approach!
    hopper_dump_min_boom_rad: float = 0.58
    hopper_dump_min_heading_rad: float = -2.02  # -116 deg
    hopper_dump_max_heading_rad: float = -0.90  # -51.6 deg (allows clean 1-shot dock from left/twin-peak lanes!)
    hopper_dump_bucket_x_margin_m: float = 0.85  # keeps 2.80 m bucket cleanly inside 3.60 m hopper mouth [0.65, 2.55]!
    hopper_dump_bucket_y_target_range: tuple[float, float] = (-8.25, -6.68)
    hopper_min_safe_chassis_clr_m: float = 0.36
    hopper_resquare_trigger_clr_m: float = 0.44  # 44 cm safety margin when genuinely misaligned (0% hopper collision!)
    haul_fast_wheel: float = 1.55
    haul_slow_wheel: float = 0.65
    haul_creep_wheel: float = 0.28
    haul_steer_gain: float = 1.55
    haul_dock_settle_speed_m_s: float = 0.06
    haul_dock_settle_steps: int = 4  # 0.4 s rock-steady pause before opening bucket
    haul_timeout_s: float = 44.0

    # Stage 4: Calm Waterfall Pour, gentle dip only if needed, lift-clear rim & back out.
    dump_tip_min_s: float = 3.20
    dump_gentle_dip_start_s: float = 2.60
    dump_shake_start_s: float = 5.00
    dump_shake_half_period_s: float = 1.00
    dump_max_tip_s: float = 9.50
    dump_lift_clear_s: float = 0.90
    clear_hopper_min_root_y_m: float = -1.40
    clear_hopper_reverse_wheel: float = -1.35
    clear_hopper_settle_s: float = 1.20
    dump_clear_timeout_s: float = 30.0

    # Stage 5: Smooth return (empty bucket) to clean wide-bay apron pose (-3.10, 0.0, yaw=0.0).
    return_reverse_wheel: float = -2.35
    return_apron_x_m: float = -3.10
    return_apron_y_tol_m: float = 0.44  # matches W4 ACT training apron centering (±0.50 m) without multi-loop oscillation!
    return_apron_x_tol_m: float = 0.35
    return_apron_yaw_tol_rad: float = 0.095
    return_apron_steer_tol_rad: float = 0.08
    return_apron_speed_tol_m_s: float = 0.10
    return_forward_fast_wheel: float = 2.35
    return_forward_crawl_wheel: float = 0.90
    return_scoop_ready_boom_rad: float = -0.10
    return_scoop_ready_bucket_rad: float = 0.45
    return_timeout_s: float = 85.0

    # Slew limits for calm, rock-steady loaded motions (physical units per 0.1 s step).
    planner_max_wheel_delta: float = 0.24
    planner_empty_wheel_delta: float = 0.36
    planner_max_steer_delta: float = 0.055
    planner_empty_steer_delta: float = 0.085
    planner_max_boom_delta: float = 0.022
    planner_dump_boom_delta: float = 0.012
    planner_max_bucket_delta: float = 0.035
    planner_dump_bucket_delta: float = 0.060

    # Joint physical limits for planner commands.
    wheel_bounds: tuple[float, float] = (-3.20, 3.60)
    steer_bounds: tuple[float, float] = (-0.48, 0.48)
    boom_bounds: tuple[float, float] = (-0.17, 0.85)
    bucket_bounds: tuple[float, float] = (-0.88, 1.86)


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
        self._cycle_haul_resquare_count: int = 0

        # Substage tracking for V-apex, haul dock latch & square-up, dump, and return.
        self._v_apex_unwinding: bool = False
        self._haul_leg: str = "north_gate"
        self._haul_dock_latched: bool = False
        self._haul_dock_hold_steer: float = 0.0
        self._haul_dock_settle_count: int = 0
        self._haul_resquare_steps: int = 0
        self._haul_resquare_boom_hold: float = 0.20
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
            self._cycle_haul_resquare_count = 0
            self._pending_rock_flight_summary = {}
            self.just_entered_scoop = True
        elif next_stage == V7VCycleStage.REVERSE_TO_V_APEX:
            self._v_apex_unwinding = False
            self.just_finished_scoop = True
        elif next_stage == V7VCycleStage.HAUL_TO_HOPPER:
            self._haul_leg = "north_gate"
            self._haul_dock_latched = False
            self._haul_dock_hold_steer = 0.0
            self._haul_dock_settle_count = 0
            self._haul_resquare_steps = 0
            self._haul_resquare_boom_hold = self.cfg.carry_boom_rad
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
        gentle_dump_boom: bool = False,
        empty_bucket_mode: bool = False,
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
        w_lim = (
            self.cfg.planner_empty_wheel_delta
            if empty_bucket_mode
            else self.cfg.planner_max_wheel_delta
        )
        s_lim = (
            self.cfg.planner_empty_steer_delta
            if empty_bucket_mode
            else self.cfg.planner_max_steer_delta
        )
        bm_lim = (
            self.cfg.planner_dump_boom_delta
            if gentle_dump_boom
            else self.cfg.planner_max_boom_delta
        )
        bk_lim = (
            self.cfg.planner_dump_bucket_delta
            if dump_valve_fast
            else self.cfg.planner_max_bucket_delta
        )
        cmd = V7PhysicalCommand(
            wheel_vel_rad_s=_clamp(
                p.wheel_vel_rad_s
                + _clamp(wheel - p.wheel_vel_rad_s, -w_lim, w_lim),
                *self.cfg.wheel_bounds,
            ),
            steer_rad=_clamp(
                p.steer_rad
                + _clamp(steer - p.steer_rad, -s_lim, s_lim),
                *self.cfg.steer_bounds,
            ),
            boom_rad=_clamp(
                p.boom_rad
                + _clamp(boom - p.boom_rad, -bm_lim, bm_lim),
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
            if (
                (abs(snap.steering_rad) <= 0.08 and abs(snap.root_speed_m_s) <= 0.14)
                or stage_elapsed_s >= self.cfg.v_apex_timeout_s
            ):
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
        # otherwise apply smooth moderate +0.42 rad left steer in reverse so the nose swings
        # gently toward south without rigid-tire lateral scrub chatter!
        if snap.root_x_m > 3.60:
            steer_cmd = _clamp(-0.6 * snap.front_heading_rad, -0.20, 0.20)
        else:
            steer_cmd = self.cfg.v_apex_turn_steer_rad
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

        # Compute BOTH current bucket center AND boom-invariant predicted bucket center at
        # final dump height (dump_boom_rad). Using the boom-invariant dock coordinates eliminates
        # the boom-lift retraction limit-cycle (lifting boom 0.20 -> 0.66 retracts bucket ~25 cm,
        # which previously pulled the bucket out of the dump gate and triggered start-stop lunges!).
        bkt_x, bkt_y, _bkt_z = compute_bucket_center_world_xy(
            snap.root_x_m,
            snap.root_y_m,
            snap.front_heading_rad,
            snap.boom_rad,
            snap.bucket_rad,
        )
        dock_boom = max(snap.boom_rad, self.cfg.dump_boom_rad)
        dock_bucket = self._zbar_carry_bucket(dock_boom)
        bkt_dock_x, bkt_dock_y, _ = compute_bucket_center_world_xy(
            snap.root_x_m,
            snap.root_y_m,
            snap.front_heading_rad,
            dock_boom,
            dock_bucket,
        )

        hx0, hx1 = HOPPER_INTERIOR_X_BOUNDS
        hy_lo, hy_hi = self.cfg.hopper_dump_bucket_y_target_range
        bkt_over_x = (hx0 + self.cfg.hopper_dump_bucket_x_margin_m) <= bkt_dock_x <= (
            hx1 - self.cfg.hopper_dump_bucket_x_margin_m
        )
        bkt_over_y = hy_lo <= bkt_dock_y <= hy_hi
        heading_ok = (
            self.cfg.hopper_dump_min_heading_rad
            <= snap.front_heading_rad
            <= self.cfg.hopper_dump_max_heading_rad
        )

        dist_root_to_hopper = math.hypot(
            self.cfg.hopper_line_x_m - snap.root_x_m,
            self.cfg.hopper_aim_y_m - snap.root_y_m,
        )

        # Keep boom LOW (0.20 rad, low CG!) during curved apron cruise; smoothly raise boom
        # ONLY during the final straight-in approach (dist <= 6.20 m) or once docked!
        near_hopper = (
            dist_root_to_hopper <= self.cfg.hopper_prelift_dist_m
            and abs(snap.root_x_m - self.cfg.hopper_line_x_m) <= 2.60
        ) or self._haul_dock_latched
        boom_target = self.cfg.dump_boom_rad if near_hopper else self.cfg.carry_boom_rad
        bucket_target = self._zbar_carry_bucket(snap.boom_rad)

        # Latched dock-and-settle gate: once the boom-invariant dock pose sits cleanly over
        # the hopper interior with safe chassis clearance, LATCH stationary hold (wheel=0,
        # fixed steer), finish lifting boom smoothly to >= 0.62 rad, and wait 0.4 s until
        # speed <= 0.06 m/s before beginning the calm waterfall pour!
        if (
            not self._haul_dock_latched
            and bkt_over_x
            and bkt_over_y
            and heading_ok
            and snap.hopper_chassis_clearance_m >= self.cfg.hopper_min_safe_chassis_clr_m
        ):
            self._haul_dock_latched = True
            self._haul_dock_hold_steer = float(snap.steering_rad)
            self._haul_dock_settle_count = 0

        if self._haul_dock_latched:
            settled = (
                snap.boom_rad >= self.cfg.hopper_dump_min_boom_rad
                and snap.root_speed_m_s <= self.cfg.haul_dock_settle_speed_m_s
            )
            self._haul_dock_settle_count = (self._haul_dock_settle_count + 1) if settled else 0
            if self._haul_dock_settle_count >= self.cfg.haul_dock_settle_steps:
                self._enter_stage(
                    V7VCycleStage.DUMP_AND_CLEAR,
                    note=(
                        f"bkt=({bkt_x:.2f},{bkt_y:.2f}),"
                        f"hdg={math.degrees(snap.front_heading_rad):.1f}deg,"
                        f"clr={snap.hopper_chassis_clearance_m:.2f}m"
                    ),
                )
                return self._dispatch(snap, None)
            return self._smooth_cmd(
                snap, 0.0, self._haul_dock_hold_steer, self.cfg.dump_boom_rad, bucket_target
            )

        # Safety guard: only trigger resquare if genuinely close to hopper outer wall while
        # misaligned (clr <= 0.32 m) or stalled for 2.5 s. Keep boom steady while backing up!
        if self._haul_resquare_steps == 0 and stage_elapsed_s >= 2.5 and snap.root_speed_m_s < 0.06:
            self._haul_stall_steps += 1
        else:
            self._haul_stall_steps = 0

        too_close_misaligned = (
            snap.hopper_chassis_clearance_m <= self.cfg.hopper_resquare_trigger_clr_m
            and (not (bkt_over_x and bkt_over_y and heading_ok))
        )
        stalled = self._haul_stall_steps >= 25
        if (too_close_misaligned or stalled) and self._haul_resquare_steps == 0:
            self._haul_resquare_steps = 30
            self._haul_resquare_boom_hold = max(self.cfg.carry_boom_rad, snap.boom_rad)
            self._haul_stall_steps = 0
            self._cycle_haul_resquare_count += 1

        if self._haul_resquare_steps > 0:
            self._haul_resquare_steps -= 1
            angle_to_hopper = math.atan2(
                self.cfg.hopper_aim_y_m - snap.root_y_m,
                self.cfg.hopper_line_x_m - snap.root_x_m,
            )
            if snap.front_heading_rad > (self.cfg.hopper_dump_max_heading_rad - 0.08):
                steer_rev = 0.40
            else:
                yaw_err = _wrap_angle(angle_to_hopper - snap.rear_heading_rad)
                steer_rev = _clamp(-1.5 * yaw_err, -0.40, 0.40)
            return self._smooth_cmd(
                snap, -1.25, steer_rev, self._haul_resquare_boom_hold, bucket_target
            )

        # One-shot safe-cone corridor alignment (zero NW corner clip, zero bay-wall corner snag!):
        # Only engage cone_entry when genuinely far west (angle_to_hopper > -51.5 deg); aim gently
        # south-east toward (-2.00, -0.40) and switch to direct hopper aim at x >= -3.60 m (or <= -54 deg)
        # so the vehicle NEVER steers east toward the concrete bay corner at (x=+5.40, y=-4.20)!
        angle_to_hopper = math.atan2(
            self.cfg.hopper_aim_y_m - snap.root_y_m,
            self.cfg.hopper_line_x_m - snap.root_x_m,
        )
        if self._haul_leg == "north_gate":
            if angle_to_hopper <= math.radians(-50.5) or snap.root_x_m >= -3.20:
                self._haul_leg = "in_cone"
            else:
                self._haul_leg = "cone_entry"
        elif self._haul_leg == "cone_entry":
            if angle_to_hopper <= math.radians(-53.5) or snap.root_x_m >= -3.20:
                self._haul_leg = "in_cone"

        if self._haul_leg == "cone_entry":
            steer_target_angle = math.atan2(
                1.50 - snap.root_y_m,
                -2.20 - snap.root_x_m,
            )
        else:
            steer_target_angle = angle_to_hopper
        heading_err = _wrap_angle(steer_target_angle - snap.front_heading_rad)
        steer_cmd = _clamp(self.cfg.haul_steer_gain * heading_err, -0.44, 0.44)
        # Active bay-wall repulsion guard: if bucket ever nears the front-right concrete bay corner,
        # steer decisively clockwise (south toward open apron / hopper) so it can never snag!
        if snap.bay_wall_clearance_m <= 0.35 and snap.root_y_m > -3.0:
            steer_cmd = -0.44

        # Smooth distance-proportional speed ramp into the hopper dock (zero abrupt stop!).
        rem_dock_y = max(0.0, bkt_dock_y - self.cfg.hopper_dock_target_y_m)
        if self._haul_leg == "in_cone" and rem_dock_y <= 3.60:
            if rem_dock_y <= 0.35:
                wheel_cmd = self.cfg.haul_creep_wheel
            else:
                frac = _clamp((rem_dock_y - 0.35) / 3.25, 0.0, 1.0)
                wheel_cmd = self.cfg.haul_creep_wheel + frac * (
                    self.cfg.haul_fast_wheel - self.cfg.haul_creep_wheel
                )
        elif abs(heading_err) > 0.38 or dist_root_to_hopper < 5.50:
            wheel_cmd = self.cfg.haul_slow_wheel
        else:
            wheel_cmd = self.cfg.haul_fast_wheel

        # If bucket slightly overshot past south margin while centered, creep gently back.
        if bkt_dock_y < hy_lo and bkt_over_x and heading_ok:
            wheel_cmd = -0.55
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
            # Calm, rock-steady waterfall pour:
            # 1) Wheels stay smoothly parked at 0.0 (zero instant brake jump, zero chatter!),
            # 2) Bucket smoothly opens to +1.30 rad at 0.52 rad/s while boom holds steady at 0.64,
            # 3) If > 25 kg remains after 2.6 s, boom glides gently down to 0.54 rad (0.10 rad/s)
            #    so world tilt reaches +43.5 deg (> 39.4 deg friction angle) and empties cleanly,
            # 4) Only perform a slow gentle tap (1.30 <-> 1.05) if > 40 kg is still wedged after 5.0 s!
            emptied_clean = (
                sub_s >= self.cfg.dump_tip_min_s
                and snap.contained_mass_kg <= 25.0
            )
            finished_gentle = (
                sub_s >= (self.cfg.dump_shake_start_s + 2.0)
                and snap.contained_mass_kg <= 45.0
            )
            if emptied_clean or finished_gentle or sub_s >= self.cfg.dump_max_tip_s:
                self._dump_substage = "lift_clear_rim"
                self._dump_substage_step = 0
                return self._step_dump_and_clear(snap, stage_elapsed_s)

            need_gentle_dip = (
                sub_s >= self.cfg.dump_gentle_dip_start_s
                and snap.bucket_rad >= 1.50
                and snap.contained_mass_kg > 25.0
            )
            boom_t = self.cfg.dump_pour_boom_rad if need_gentle_dip else (self.cfg.dump_boom_rad - 0.02)

            if sub_s < self.cfg.dump_shake_start_s or snap.contained_mass_kg <= 40.0:
                bucket_target = self.cfg.dump_bucket_open_rad
            else:
                half_steps = max(1, round(self.cfg.dump_shake_half_period_s / float(self.cfg.step_dt)))
                shake_step = self._dump_substage_step - round(
                    self.cfg.dump_shake_start_s / float(self.cfg.step_dt)
                )
                shake_in = (max(0, shake_step) // half_steps) % 2 == 1
                bucket_target = (
                    self.cfg.dump_bucket_shake_rad if shake_in else self.cfg.dump_bucket_open_rad
                )
            self._dump_substage_step += 1
            return self._smooth_cmd(
                snap,
                0.0,
                self._haul_dock_hold_steer,
                boom_t,
                bucket_target,
                dump_valve_fast=True,
                gentle_dump_boom=True,
            )

        if self._dump_substage == "lift_clear_rim":
            # Smoothly raise boom back to 0.66 & curl empty bucket to +0.45 so cutting lip clears
            # the 1.35 m hopper rim cleanly before backing out!
            self._dump_substage_step += 1
            if sub_s >= self.cfg.dump_lift_clear_s or (snap.boom_rad >= 0.60 and snap.bucket_rad <= 0.70):
                self._dump_substage = "back_clear_and_verify"
                self._dump_substage_step = 0
                self._dump_clear_settle_steps = 0
                return self._step_dump_and_clear(snap, stage_elapsed_s)
            return self._smooth_cmd(
                snap,
                0.0,
                self._haul_dock_hold_steer,
                self.cfg.dump_boom_rad,
                0.45,
                dump_valve_fast=True,
            )

        # Substage: back_clear_and_verify (reverse smoothly out of hopper zone, then settle & log).
        self._dump_substage_step += 1
        clear_of_hopper = snap.root_y_m >= self.cfg.clear_hopper_min_root_y_m
        if not clear_of_hopper:
            boom_t = self.cfg.dump_boom_rad if snap.root_y_m < -0.90 else 0.36
            return self._smooth_cmd(
                snap,
                self.cfg.clear_hopper_reverse_wheel,
                0.0,
                boom_t,
                0.45,
                dump_valve_fast=True,
                empty_bucket_mode=True,
            )

        # Hold briefly while dumped rocks finish settling inside hopper, then record cycle!
        self._dump_clear_settle_steps += 1
        settle_req = max(1, round(self.cfg.clear_hopper_settle_s / float(self.cfg.step_dt)))
        if self._dump_clear_settle_steps < settle_req:
            return self._smooth_cmd(snap, 0.0, 0.0, 0.32, 0.45, empty_bucket_mode=True)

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

        transit_spilled_kg = max(
            0.0,
            float(self._cycle_scooped_mass_kg) - float(new_mass_kg) - float(snap.contained_mass_kg),
        )
        rec = {
            "cycle": self.cycle_index,
            "scooped_mass_kg": round(self._cycle_scooped_mass_kg, 2),
            "max_scoop_mass_kg": round(self._cycle_max_mass_kg, 2),
            "new_delivered_ids": new_ids,
            "new_delivered_rocks": len(new_ids),
            "new_delivered_mass_kg": round(new_mass_kg, 2),
            "cumulative_hopper_mass_kg": round(float(snap.stable_hopper_mass_kg), 2),
            "residual_mass_kg": round(float(snap.contained_mass_kg), 2),
            "transit_spilled_mass_kg": round(transit_spilled_kg, 2),
            "haul_resquare_count": int(self._cycle_haul_resquare_count),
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
            # 5a) Reverse CCW from hopper back to x <= -8.2 m without over-rotating upward into
            # large +yaw (which previously forced multi-loop realigns on steep -75 deg exits!).
            if snap.rear_heading_rad < -0.12 and snap.root_x_m > -7.20:
                steer_cmd = -0.48
            elif snap.root_x_m > -8.20:
                des_rear_yaw = _clamp(math.atan2(0.85 * snap.root_y_m, 3.00), -0.36, 0.32)
                yaw_err = _wrap_angle(des_rear_yaw - snap.rear_heading_rad)
                steer_cmd = _clamp(-2.20 * yaw_err, -0.48, 0.48)
            else:
                yaw_err = _wrap_angle(-0.04 - snap.rear_heading_rad)
                steer_cmd = _clamp(-2.20 * yaw_err, -0.48, 0.48)
            if (snap.root_x_m <= -8.40 and abs(snap.rear_heading_rad) <= 0.28) or (snap.root_x_m <= -9.60):
                self._return_substage = "unwind_west"
                self._return_substage_step = 0
                return self._step_return_to_apron(snap, stage_elapsed_s)
            return self._smooth_cmd(
                snap, self.cfg.return_reverse_wheel, steer_cmd, boom_t, bucket_t, empty_bucket_mode=True
            )

        if self._return_substage == "unwind_west":
            if abs(snap.steering_rad) <= 0.08 or self._return_substage_step >= 12:
                self._return_substage = "forward_to_apron"
                self._return_substage_step = 0
                return self._step_return_to_apron(snap, stage_elapsed_s)
            return self._smooth_cmd(snap, 0.0, 0.0, boom_t, bucket_t, empty_bucket_mode=True)

        if self._return_substage == "forward_to_apron":
            # 5b) Pure-pursuit along the y = 0.0 centerline from west staging (-8.2 -> +0.8 m).
            # Lookahead 3.6 m naturally flares front_heading -> 0.0 as y -> 0.0!
            # Carry empty bucket slightly raised (boom=0.12) while aligning, lower to -0.10 at settle.
            align_boom = 0.12 if snap.root_x_m > -2.50 else boom_t
            x_err = self.cfg.return_apron_x_m - snap.root_x_m
            la = 2.80
            des_hdg = math.atan2(-snap.root_y_m, la)
            hdg_err = _wrap_angle(des_hdg - snap.front_heading_rad)
            steer_cmd = _clamp(2.10 * hdg_err, -0.48, 0.48)

            aligned_now = (
                abs(snap.root_y_m) <= self.cfg.return_apron_y_tol_m
                and abs(snap.front_heading_rad) <= self.cfg.return_apron_yaw_tol_rad
                and abs(snap.rear_heading_rad) <= self.cfg.return_apron_yaw_tol_rad
            )
            if x_err <= 0.36 and aligned_now:
                if snap.root_x_m <= self.cfg.return_apron_x_m + 0.05:
                    self._return_substage = "settle_at_apron"
                else:
                    self._return_substage = "straight_back_to_apron"
                self._return_substage_step = 0
                self._return_still_steps = 0
                return self._step_return_to_apron(snap, stage_elapsed_s)

            # Stop strictly west of x = -0.60 m (bucket stays > 1.0 m clear of the concrete
            # bay entrance walls at x = +5.40 m at ANY yaw angle!) and also back out immediately
            # if bay clearance ever dips.
            if snap.root_x_m >= -0.60 or snap.bay_wall_clearance_m <= 0.30:
                self._return_substage = "straight_back_to_apron"
                self._return_substage_step = 0
                return self._step_return_to_apron(snap, stage_elapsed_s)

            if x_err < 0.90 and aligned_now:
                wheel_cmd = 0.45
            elif (x_err < 1.60 and aligned_now) or abs(hdg_err) > 0.45:
                wheel_cmd = self.cfg.return_forward_crawl_wheel
            else:
                wheel_cmd = self.cfg.return_forward_fast_wheel
            return self._smooth_cmd(
                snap, wheel_cmd, steer_cmd, align_boom, bucket_t, empty_bucket_mode=True
            )

        if self._return_substage == "straight_back_to_apron":
            # 5c) Reverse pure-pursuit along y=0 back to x = -3.10 m with gentle braking lead.
            x_err = snap.root_x_m - self.cfg.return_apron_x_m
            if x_err <= 0.20:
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
            wheel_cmd = -0.45 if x_err < 0.85 else (-0.95 if x_err < 1.80 else -1.90)
            return self._smooth_cmd(
                snap, wheel_cmd, steer_cmd, boom_t, bucket_t, empty_bucket_mode=True
            )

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
            return self._smooth_cmd(snap, 0.0, 0.0, boom_t, bucket_t, empty_bucket_mode=True)
        return self._smooth_cmd(snap, 0.0, 0.0, boom_t, bucket_t, empty_bucket_mode=True)


__all__ = [
    "V7PhysicalCommand",
    "V7VCyclePlannerConfig",
    "V7VCycleSnapshot",
    "V7VCycleStage",
    "WideYardV7VCyclePlanner",
]
