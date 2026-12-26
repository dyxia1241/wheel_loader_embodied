"""Privileged 2D-Heightmap Smooth Multi-Scoop Expert Teacher for V7 W4 Demo Collection.

Pure Python / NumPy (zero Isaac Sim imports) — used STRICTLY OFFLINE during training
demonstration collection (`collect_wide_yard_v7_multiscoop_demos.py`) so the distilled
V7 W4 Pure-Vision ACT student (which receives ZERO privileged inputs at inference time!)
learns unimodal, smooth, wall-safe, multi-cycle quarry clearing across:
  - Cycle 1 fresh piles (all 6 geometries)
  - Cycle 2 physically carved residual piles (automatically switches to untouched side bank!)
  - Cycle 3 deeply depleted back-wall / corner residual piles
  - Stratified light-slippery / nominal / heavy-rough rock physics DR

Every action is returned in V7 normalized [-1, 1]^4 space and passed through
`V7HydraulicActionFilter` (proportional-valve slew limits + Z-bar rack-back spill guard)
so recorded actions are 100% natively smooth and rock-flight-free.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .wide_yard_v7_layout import BAY_BACK_X_M, BAY_FRONT_X_M, BAY_INNER_HALF_WIDTH_M
from .wide_yard_v7_smooth_control import (
    V7_BOOM_RANGE,
    V7_BUCKET_RANGE,
    V7_STEER_RANGE,
    V7_WHEEL_RANGE,
    phys_to_norm,
)


def _clamp(v: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, float(v)))


def _wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


@dataclass(frozen=True)
class V7HeightmapTeacherConfig:
    """Deterministic multi-scoop excavation parameters for the 8.40 m wide quarry bay."""

    # Safe lateral lane envelope: bucket half-width is 1.40 m, bay half-width is 4.20 m.
    # Clamping lane center to +/-2.45 m leaves >= 0.35 m side-wall clearance when squared up!
    max_abs_lane_y_m: float = 2.45
    swath_half_width_m: float = 1.32
    lane_candidates: int = 25
    # Tiny deterministic left tie-breaker (kg equivalent) so perfectly symmetric twin peaks
    # cleanly select left peak on Cycle 1 and right peak on Cycle 2 without unimodal jitter.
    left_tiebreak_kg: float = 14.0

    # Deep penetration limits (bay spans x in [5.40, 11.40]; stop lip <= 10.95 m -> >= 0.45 m back clr).
    max_lip_x_m: float = 10.92
    target_fill_mass_kg: float = 640.0
    residual_fill_mass_kg: float = 460.0
    residual_deep_reach_min_x_m: float = 9.85
    max_approach_steps: int = 52
    max_fill_steps: int = 56
    max_curl_steps: int = 28

    # Smooth speeds & blade posture.
    approach_wheel_rad_s: float = 3.10
    fill_wheel_fast_rad_s: float = 2.35
    fill_wheel_slow_rad_s: float = 1.45
    curl_crowd_wheel_rad_s: float = 0.50
    retract_wheel_rad_s: float = -2.45
    retract_stop_root_x_m: float = 2.55

    approach_boom_rad: float = -0.135
    approach_bucket_rad: float = 0.46
    seal_boom_rad: float = 0.08
    seal_bucket_rad: float = -0.78
    carry_boom_rad: float = 0.40
    carry_bucket_rad: float = -0.76


# W4.2 Quarry Rock-Bucket 4-Cycle Near-Complete Clearing Teacher Preset:
# Exploits the solid quarry bucket's ~1,000+ kg retention, sweeps wider (+/-2.58 m -> +22 cm
# wall clearance) and deeper (lip_x <= 11.14 m -> +26 cm back-wall clearance) through U-shaped
# residual wings and back-wall strips, while running calmer quarry speeds for minimal rock flight
# and seamless low-CG carry handoff (carry_boom=0.30, carry_bucket=-0.68 -> world pitch -56 deg).
V7_QUARRY_CLEARING_TEACHER_CFG = V7HeightmapTeacherConfig(
    max_abs_lane_y_m=2.56,
    swath_half_width_m=1.34,
    lane_candidates=29,
    left_tiebreak_kg=18.0,
    max_lip_x_m=11.06,
    target_fill_mass_kg=940.0,
    residual_fill_mass_kg=760.0,
    residual_deep_reach_min_x_m=10.95,
    max_approach_steps=68,
    max_fill_steps=62,
    max_curl_steps=28,
    approach_wheel_rad_s=2.65,
    fill_wheel_fast_rad_s=2.05,
    fill_wheel_slow_rad_s=1.35,
    curl_crowd_wheel_rad_s=0.42,
    retract_wheel_rad_s=-1.95,
    retract_stop_root_x_m=2.50,
    approach_boom_rad=-0.135,
    approach_bucket_rad=0.46,
    seal_boom_rad=0.08,
    seal_bucket_rad=-0.78,
    carry_boom_rad=0.30,
    carry_bucket_rad=-0.68,
)


class WideYardV7HeightmapMultiScoopTeacher:
    """Stateful 4-phase privileged heightmap teacher for smooth 3-cycle bay clearing."""

    def __init__(self, cfg: V7HeightmapTeacherConfig | None = None) -> None:
        self.cfg = V7HeightmapTeacherConfig() if cfg is None else cfg
        self.reset()

    def reset(self) -> None:
        self.phase: str = "approach"
        self.phase_step: int = 0
        self.total_step: int = 0
        self.locked_target: bool = False
        self.target_y_m: float = 0.0
        self.target_x_front_m: float = 7.40
        self.target_x_deep_m: float = 10.40
        self.bay_total_mass_kg: float = 2400.0
        self.fill_goal_kg: float = self.cfg.target_fill_mass_kg
        self.peak_fill_mass_kg: float = 0.0
        self.stagnant_fill_steps: int = 0
        self.max_fill_lip_x_m: float = 0.0
        self.lip_stall_steps: int = 0

    def _select_lane_target(
        self,
        rock_pos_local: np.ndarray,
        rock_masses_kg: np.ndarray,
        exclude_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Select the highest-mass safe 2.64 m bucket swath inside the 8.40 m quarry bay."""
        pos = np.asarray(rock_pos_local, dtype=np.float64)
        masses = np.asarray(rock_masses_kg, dtype=np.float64)
        in_bay = (
            (pos[:, 0] >= BAY_FRONT_X_M - 0.10)
            & (pos[:, 0] <= BAY_BACK_X_M + 0.05)
            & (np.abs(pos[:, 1]) <= BAY_INNER_HALF_WIDTH_M + 0.05)
            & (pos[:, 2] >= -0.05)
            & (pos[:, 2] <= 2.80)
        )
        if exclude_mask is not None:
            in_bay = in_bay & (~np.asarray(exclude_mask, dtype=bool))

        bay_pos = pos[in_bay]
        bay_m = masses[in_bay]
        total_bay_kg = float(bay_m.sum()) if len(bay_m) > 0 else 0.0
        if len(bay_m) == 0:
            return {
                "target_y_m": 0.0,
                "target_x_front_m": 7.50,
                "target_x_deep_m": 10.60,
                "bay_total_mass_kg": 0.0,
                "swath_mass_kg": 0.0,
            }

        ys = np.linspace(
            -self.cfg.max_abs_lane_y_m,
            self.cfg.max_abs_lane_y_m,
            int(self.cfg.lane_candidates),
        )
        best_score = -1e9
        best_y = 0.0
        best_swath_mask = None
        best_swath_mass = 0.0

        for yc in ys:
            dy = np.abs(bay_pos[:, 1] - yc)
            in_swath = dy <= self.cfg.swath_half_width_m
            if not np.any(in_swath):
                continue
            # Slight center-of-swath weighting rewards aligning the bucket center directly
            # with the rock crest rather than skimming the pile flank!
            w_center = 1.0 - 0.28 * (dy[in_swath] / self.cfg.swath_half_width_m)
            swath_mass = float(bay_m[in_swath].sum())
            weighted_mass = float(np.sum(bay_m[in_swath] * w_center))
            # Mild deterministic left tie-breaker so symmetric twin peaks break cleanly left->right.
            tie_break = self.cfg.left_tiebreak_kg * (float(yc) / max(self.cfg.max_abs_lane_y_m, 1e-6))
            score = weighted_mass + tie_break
            if score > best_score:
                best_score = score
                best_y = float(yc)
                best_swath_mask = in_swath
                best_swath_mass = swath_mass

        if best_swath_mask is None or not np.any(best_swath_mask):
            x_front = 7.50
            x_deep = 10.60
        else:
            xs = bay_pos[best_swath_mask, 0]
            # Refine lane center gently toward the mass-weighted Y centroid inside the chosen swath
            # (still strictly clamped within +/-max_abs_lane_y_m for guaranteed wall clearance!).
            sw_y = bay_pos[best_swath_mask, 1]
            sw_m = bay_m[best_swath_mask]
            y_centroid = float(np.sum(sw_y * sw_m) / max(float(sw_m.sum()), 1e-6))
            best_y = _clamp(0.55 * best_y + 0.45 * y_centroid, -self.cfg.max_abs_lane_y_m, self.cfg.max_abs_lane_y_m)
            x_front = float(np.percentile(xs, 12))
            x_deep = float(np.percentile(xs, 88))

        return {
            "target_y_m": best_y,
            "target_x_front_m": _clamp(x_front, 5.50, 9.80),
            "target_x_deep_m": _clamp(x_deep, 8.60, self.cfg.max_lip_x_m),
            "bay_total_mass_kg": total_bay_kg,
            "swath_mass_kg": best_swath_mass,
        }

    def _compute_lane_steer(
        self,
        *,
        lip_x: float,
        lip_y: float,
        front_yaw: float,
        target_y: float,
        in_fill: bool,
    ) -> float:
        """Smooth S-curve pure-pursuit onto lane `y = target_y` with active wall-safety guard."""
        y_err = float(target_y) - float(lip_y)
        # Shorter lookahead before entering the bay to carve brisk lateral S-curve,
        # then square parallel BEFORE crossing the concrete bay mouth (x = 5.40 m) so the
        # outer corner never grazes the side wall on eccentric/twin-peak approaches!
        lookahead = 4.60 if (in_fill or lip_x >= 5.20) else 2.25
        max_yaw = 0.18 if (in_fill or lip_x >= 5.40) else 0.50
        des_yaw = _clamp(math.atan2(y_err, lookahead), -max_yaw, max_yaw)
        # Once inside the bay and nearly aligned laterally, square heading straight (yaw -> 0).
        if lip_x >= 5.60 and abs(y_err) < 0.25:
            des_yaw *= 0.40
        gain = 1.85 if (in_fill or lip_x >= 5.40) else 2.15
        steer = _clamp(gain * _wrap_angle(des_yaw - front_yaw), -0.46, 0.46)

        # Hard side-wall guard inside/near the bay (bay walls at y = +/-4.20 m, bucket half-width 1.40 m).
        guard_y = min(2.64, self.cfg.max_abs_lane_y_m + 0.03)
        if lip_x >= BAY_FRONT_X_M - 0.60:
            if lip_y > guard_y and (front_yaw > -0.02 or steer > -0.05):
                steer = min(steer, -0.22)
            elif lip_y < -guard_y and (front_yaw < 0.02 or steer < 0.05):
                steer = max(steer, 0.22)
        return float(steer)

    def act_normalized(
        self,
        *,
        rock_pos_local: np.ndarray,
        rock_masses_kg: np.ndarray,
        contained_mask: np.ndarray,
        contained_mass_kg: float,
        root_x: float,
        root_y: float,
        front_yaw: float,
        lip_x: float,
        lip_y: float,
        boom_rad: float,
        bucket_rad: float,
        bay_wall_clearance_m: float,
    ) -> np.ndarray:
        """Return 4-D normalized V7 action [-1, 1]^4 (to be filtered by V7HydraulicActionFilter)."""
        if not self.locked_target:
            info = self._select_lane_target(rock_pos_local, rock_masses_kg, exclude_mask=contained_mask)
            self.target_y_m = float(info["target_y_m"])
            self.target_x_front_m = float(info["target_x_front_m"])
            self.target_x_deep_m = float(info["target_x_deep_m"])
            self.bay_total_mass_kg = float(info["bay_total_mass_kg"])
            # Adaptive fill target: aim high on rich piles, slightly lower on deeply depleted residual piles
            # so we still drive deep and gather maximum remaining rocks before smoothly sealing!
            self.fill_goal_kg = (
                self.cfg.target_fill_mass_kg
                if self.bay_total_mass_kg >= 1600.0
                else self.cfg.residual_fill_mass_kg
            )
            self.locked_target = True

        self.total_step += 1
        self.phase_step += 1

        if self.phase == "approach":
            wheel = self.cfg.approach_wheel_rad_s
            # Gently decelerate slightly when making a wide S-curve turn so tires never scrub!
            if abs(self.target_y_m - lip_y) > 1.2 and lip_x < 5.5:
                wheel = min(wheel, 2.45)
            steer = self._compute_lane_steer(
                lip_x=lip_x, lip_y=lip_y, front_yaw=front_yaw, target_y=self.target_y_m, in_fill=False
            )
            boom = self.cfg.approach_boom_rad
            bucket = self.cfg.approach_bucket_rad

            if (
                lip_x >= (self.target_x_front_m - 0.30)
                or contained_mass_kg >= 90.0
                or self.phase_step >= self.cfg.max_approach_steps
            ):
                self.phase = "fill"
                self.phase_step = 0
                self.peak_fill_mass_kg = contained_mass_kg
                self.stagnant_fill_steps = 0
                self.max_fill_lip_x_m = float(lip_x)
                self.lip_stall_steps = 0

        elif self.phase == "fill":
            if contained_mass_kg > self.peak_fill_mass_kg + 12.0:
                self.peak_fill_mass_kg = contained_mass_kg
                self.stagnant_fill_steps = 0
            else:
                self.stagnant_fill_steps += 1
            if lip_x > self.max_fill_lip_x_m + 0.035:
                self.max_fill_lip_x_m = float(lip_x)
                self.lip_stall_steps = 0
            else:
                self.lip_stall_steps += 1

            steer = self._compute_lane_steer(
                lip_x=lip_x, lip_y=lip_y, front_yaw=front_yaw, target_y=self.target_y_m, in_fill=True
            )
            # Smooth progressive penetration + pre-curl as rocks load into the bowl!
            fill_frac = _clamp(contained_mass_kg / max(self.fill_goal_kg, 1.0), 0.0, 1.0)
            wheel = self.cfg.fill_wheel_fast_rad_s * (1.0 - 0.38 * fill_frac)
            if lip_x >= self.cfg.max_lip_x_m - 0.40:
                wheel = min(wheel, 1.05)
            boom = self.cfg.approach_boom_rad + 0.055 * fill_frac
            # Start gently pitching bucket toe up as load builds (>220 kg) so low-friction rocks pack cleanly!
            pre_curl = _clamp((contained_mass_kg - 220.0) / 480.0, 0.0, 1.0)
            bucket = self.cfg.approach_bucket_rad - 0.34 * pre_curl

            # Finish filling once rich payload reached, OR deep back-wall reach achieved, OR wall near!
            min_reach_x = (
                self.cfg.residual_deep_reach_min_x_m
                if self.bay_total_mass_kg < 1800.0
                else 9.85
            )
            reach_target_x = min(self.cfg.max_lip_x_m, max(self.target_x_deep_m + 0.50, min_reach_x))
            stagnant_mass_floor = max(360.0, 0.65 * self.fill_goal_kg)
            near_wall_stop = (
                (bay_wall_clearance_m <= 0.13 and lip_x >= 10.3)
                or (bay_wall_clearance_m <= 0.055 and lip_x >= 7.0)
            )
            deep_physical_stall = (lip_x >= 9.0 and self.lip_stall_steps >= 8)
            done_fill = (
                (contained_mass_kg >= self.fill_goal_kg and lip_x >= self.target_x_front_m + 0.55)
                or (lip_x >= reach_target_x)
                or near_wall_stop
                or deep_physical_stall
                or (contained_mass_kg >= stagnant_mass_floor and self.stagnant_fill_steps >= 16 and lip_x >= 9.0)
                or (self.phase_step >= self.cfg.max_fill_steps)
            )
            if done_fill:
                self.phase = "seal_curl"
                self.phase_step = 0

        elif self.phase == "seal_curl":
            # Gentle forward tuck for first 0.7 s while curling (packs loose/slippery rocks into bucket!),
            # unless close to the back wall.
            if self.phase_step <= 7 and lip_x < (self.cfg.max_lip_x_m - 0.15) and bay_wall_clearance_m > 0.16:
                wheel = self.cfg.curl_crowd_wheel_rad_s
            else:
                wheel = 0.0
            steer = _clamp(-0.5 * front_yaw, -0.20, 0.20)
            boom = self.cfg.seal_boom_rad if bucket_rad <= -0.15 else -0.06
            bucket = self.cfg.seal_bucket_rad

            if bucket_rad <= -0.60 or self.phase_step >= self.cfg.max_curl_steps:
                self.phase = "lift_retract"
                self.phase_step = 0

        else:  # lift_retract
            # Wait until bucket is fully curled before reversing at speed (zero front spill!).
            if root_x > self.cfg.retract_stop_root_x_m:
                wheel = self.cfg.retract_wheel_rad_s if bucket_rad <= -0.52 else -0.60
            else:
                wheel = 0.0
            # Straighten gently toward 0 yaw as we back clear of the concrete bay.
            steer = _clamp(-0.45 * front_yaw, -0.22, 0.22)
            boom = self.cfg.carry_boom_rad
            bucket = self.cfg.carry_bucket_rad

        return np.array(
            [
                phys_to_norm(wheel, V7_WHEEL_RANGE),
                phys_to_norm(steer, V7_STEER_RANGE),
                phys_to_norm(boom, V7_BOOM_RANGE),
                phys_to_norm(bucket, V7_BUCKET_RANGE),
            ],
            dtype=np.float32,
        )


__all__ = [
    "V7HeightmapTeacherConfig",
    "V7_QUARRY_CLEARING_TEACHER_CFG",
    "WideYardV7HeightmapMultiScoopTeacher",
]
