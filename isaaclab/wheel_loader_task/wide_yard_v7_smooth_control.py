"""Hydraulic smoothing filter, Z-bar spill guard, and rock-flight diagnostics for V7 W4.

Pure Python / NumPy (zero Isaac Sim imports) so both `env_isaaclab` and unit tests
enforce identical proportional-valve slew limits, Z-bar bucket world-pitch protection,
and objective rock-flight / agitation telemetry without touching any frozen V6 file.

Root cause of W3 flying rocks during scooping:
- W2/W3 allowed unrestricted 10 Hz target jumps (|da_boom| up to 1.07, |da_bucket| up to 0.82)
  against stiff actuators (boom 0.40 rad/s, bucket 0.65 rad/s), catapulting loose rocks when
  boom + bucket snapped instantaneously into full curl (-0.88 rad) + full lift (+0.46 rad)
  while reversing at -3.2 rad/s.
- Moreover, bucket=-0.88 rad at boom=+0.46 rad tilts the bucket to -1.34 rad (-77 deg)
  relative to horizontal, tipping overburden backward over the rear spill guard.

This module adds physically faithful quarry hydraulic proportional-valve rate limits and
a Z-bar self-leveling rack-back guard so scooping remains brisk yet rock-steady.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np


# Exact V7 action bounds matching WideYardV7RLEnvCfg.
V7_WHEEL_RANGE: tuple[float, float] = (-3.20, 3.60)
V7_STEER_RANGE: tuple[float, float] = (-0.48, 0.48)
V7_BOOM_RANGE: tuple[float, float] = (-0.17, 0.46)
V7_BUCKET_RANGE: tuple[float, float] = (-0.88, 0.60)


def _clamp(value: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, float(value)))


def norm_to_phys(val: float, bounds: tuple[float, float]) -> float:
    lo, hi = bounds
    return lo + 0.5 * (_clamp(val, -1.0, 1.0) + 1.0) * (hi - lo)


def phys_to_norm(val: float, bounds: tuple[float, float]) -> float:
    lo, hi = bounds
    return _clamp(2.0 * (float(val) - lo) / max(hi - lo, 1e-9) - 1.0, -1.0, 1.0)


@dataclass(frozen=True)
class V7SmoothHydraulicConfig:
    """Physically faithful quarry hydraulic slew limits & Z-bar rack-back guard."""

    enabled: bool = True
    # Physical actuator velocity limits applied to the isolated V7 W4 scene copy.
    scoop_boom_vel_limit_rad_s: float = 0.25
    scoop_bucket_vel_limit_rad_s: float = 0.36
    dump_boom_vel_limit_rad_s: float = 0.32
    dump_bucket_vel_limit_rad_s: float = 0.85

    # Per-step (10 Hz, dt=0.1 s) proportional-valve target slew limits in physical units.
    # Wheel accel <= 1.15 rad/s per 0.1 s (~11.5 rad/s^2) removes sudden reverse whip.
    max_wheel_delta_rad_s: float = 1.15
    max_steer_delta_rad: float = 0.14
    max_boom_up_delta_rad: float = 0.026
    max_boom_down_delta_rad: float = 0.036
    max_bucket_curl_delta_rad: float = 0.038
    max_bucket_open_delta_rad: float = 0.060

    # Z-bar mechanical rack-back guard: keep world bucket pitch (bucket - boom) >= -max_rack_rad
    # so raising the boom does not tip the bucket past -60 deg backward and fling rocks out.
    enable_zbar_spill_guard: bool = True
    max_backward_world_pitch_rad: float = 1.04  # ~59.6 deg racked back from horizontal
    min_scoop_bucket_rad: float = -0.78  # well below -0.58 rad hold threshold, avoids hard stop slam

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Preset for unfiltered W3 comparison baseline (used strictly for before/after ablation!).
V7_UNFILTERED_HYDRAULIC_CFG = V7SmoothHydraulicConfig(
    enabled=False,
    scoop_boom_vel_limit_rad_s=0.40,
    scoop_bucket_vel_limit_rad_s=0.65,
    dump_boom_vel_limit_rad_s=0.40,
    dump_bucket_vel_limit_rad_s=0.85,
    enable_zbar_spill_guard=False,
)

# Default V7 W4 smooth quarry hydraulic configuration.
V7_SMOOTH_HYDRAULIC_CFG = V7SmoothHydraulicConfig()


class V7HydraulicActionFilter:
    """Stateful 10 Hz proportional-valve smoother + Z-bar rack-back guard for V7 scooping."""

    def __init__(self, cfg: V7SmoothHydraulicConfig | None = None) -> None:
        self.cfg = V7_SMOOTH_HYDRAULIC_CFG if cfg is None else cfg
        self._prev_phys: np.ndarray | None = None

    def reset(
        self,
        *,
        wheel_vel: float = 0.0,
        steer_pos: float = 0.0,
        boom_pos: float = -0.10,
        bucket_pos: float = 0.45,
    ) -> None:
        self._prev_phys = np.array(
            [
                _clamp(wheel_vel, *V7_WHEEL_RANGE),
                _clamp(steer_pos, *V7_STEER_RANGE),
                _clamp(boom_pos, *V7_BOOM_RANGE),
                _clamp(bucket_pos, *V7_BUCKET_RANGE),
            ],
            dtype=np.float64,
        )

    def filter_normalized_action(
        self,
        raw_action: np.ndarray,
        *,
        boom_pos: float,
        bucket_pos: float | None = None,
        steer_pos: float | None = None,
        wheel_vel: float = 0.0,
    ) -> np.ndarray:
        """Filter a 4-D normalized action [-1, 1]^4 and return filtered normalized action."""
        raw = np.asarray(raw_action, dtype=np.float64).reshape(4)
        if not bool(np.isfinite(raw).all()):
            raise ValueError(f"Non-finite raw V7 action: {raw}")
        raw = np.clip(raw, -1.0, 1.0)
        if not self.cfg.enabled:
            return raw.astype(np.float32)

        desired = np.array(
            [
                norm_to_phys(raw[0], V7_WHEEL_RANGE),
                norm_to_phys(raw[1], V7_STEER_RANGE),
                norm_to_phys(raw[2], V7_BOOM_RANGE),
                norm_to_phys(raw[3], V7_BUCKET_RANGE),
            ],
            dtype=np.float64,
        )

        # Apply Z-bar rack-back guard on desired bucket target before slewing.
        if self.cfg.enable_zbar_spill_guard:
            min_bucket_zbar = max(
                float(self.cfg.min_scoop_bucket_rad),
                float(boom_pos) - float(self.cfg.max_backward_world_pitch_rad),
            )
            desired[3] = max(desired[3], min_bucket_zbar)

        if self._prev_phys is None:
            self.reset(
                wheel_vel=wheel_vel,
                steer_pos=0.0 if steer_pos is None else float(steer_pos),
                boom_pos=float(boom_pos),
                bucket_pos=0.45 if bucket_pos is None else float(bucket_pos),
            )
        assert self._prev_phys is not None
        prev = self._prev_phys

        dw = _clamp(desired[0] - prev[0], -self.cfg.max_wheel_delta_rad_s, self.cfg.max_wheel_delta_rad_s)
        ds = _clamp(desired[1] - prev[1], -self.cfg.max_steer_delta_rad, self.cfg.max_steer_delta_rad)
        dbm = _clamp(
            desired[2] - prev[2],
            -self.cfg.max_boom_down_delta_rad,
            self.cfg.max_boom_up_delta_rad,
        )
        dbk = _clamp(
            desired[3] - prev[3],
            -self.cfg.max_bucket_curl_delta_rad,
            self.cfg.max_bucket_open_delta_rad,
        )

        filt = np.array(
            [
                _clamp(prev[0] + dw, *V7_WHEEL_RANGE),
                _clamp(prev[1] + ds, *V7_STEER_RANGE),
                _clamp(prev[2] + dbm, *V7_BOOM_RANGE),
                _clamp(prev[3] + dbk, *V7_BUCKET_RANGE),
            ],
            dtype=np.float64,
        )
        # Re-enforce Z-bar guard after slew so rising boom smoothly tracks self-leveling floor.
        if self.cfg.enable_zbar_spill_guard:
            min_bucket_zbar = max(
                float(self.cfg.min_scoop_bucket_rad),
                float(boom_pos) - float(self.cfg.max_backward_world_pitch_rad),
            )
            if filt[3] < min_bucket_zbar:
                filt[3] = min(min_bucket_zbar, filt[3] + self.cfg.max_bucket_open_delta_rad)

        self._prev_phys = filt
        return np.array(
            [
                phys_to_norm(filt[0], V7_WHEEL_RANGE),
                phys_to_norm(filt[1], V7_STEER_RANGE),
                phys_to_norm(filt[2], V7_BOOM_RANGE),
                phys_to_norm(filt[3], V7_BUCKET_RANGE),
            ],
            dtype=np.float32,
        )


class RockFlightMonitor:
    """Objective per-scoop rock-flight and agitation telemetry tracker.

    Measures non-contained ("free") rocks that visibly catapult/fly upward or launch at
    unrealistic velocities during scooping.
    """

    def __init__(
        self,
        *,
        airborne_z_thresh_m: float = 1.65,
        high_fly_z_thresh_m: float = 2.00,
        airborne_vz_thresh_m_s: float = 1.40,
        fast_speed_thresh_m_s: float = 2.50,
        extreme_speed_thresh_m_s: float = 3.50,
    ) -> None:
        self.airborne_z_thresh_m = float(airborne_z_thresh_m)
        self.high_fly_z_thresh_m = float(high_fly_z_thresh_m)
        self.airborne_vz_thresh_m_s = float(airborne_vz_thresh_m_s)
        self.fast_speed_thresh_m_s = float(fast_speed_thresh_m_s)
        self.extreme_speed_thresh_m_s = float(extreme_speed_thresh_m_s)
        self.reset()

    def reset(self) -> None:
        self.steps: int = 0
        self.airborne_rock_steps: int = 0
        self.high_flung_rock_steps: int = 0
        self.peak_simultaneous_airborne: int = 0
        self.peak_simultaneous_high_flung: int = 0
        self.max_free_rock_speed_m_s: float = 0.0
        self.max_free_rock_vz_m_s: float = 0.0
        self.max_free_rock_z_m: float = 0.0
        self._p99_speeds: list[float] = []
        self._ever_high_flung_ids: set[int] = set()

    def update(
        self,
        rock_pos_local: np.ndarray,
        rock_lin_vel: np.ndarray,
        contained_mask: np.ndarray,
        bucket_pos_local: np.ndarray | None = None,
    ) -> None:
        pos = np.asarray(rock_pos_local, dtype=np.float32)
        vel = np.asarray(rock_lin_vel, dtype=np.float32)
        contained = np.asarray(contained_mask, dtype=bool)
        if pos.ndim != 2 or pos.shape[1] != 3 or vel.shape != pos.shape or contained.shape != (pos.shape[0],):
            raise ValueError(
                f"Invalid RockFlightMonitor inputs: pos={pos.shape}, vel={vel.shape}, contained={contained.shape}."
            )
        self.steps += 1
        free = ~contained
        # Exclude rocks riding calmly on top of the brimming bucket heap (within 2.35 m of bucket
        # pivot and low relative upward speed) so we measure TRUE catapulted/flying rocks!
        if bucket_pos_local is not None:
            bpos = np.asarray(bucket_pos_local, dtype=np.float32).reshape(1, 3)
            dist_to_bkt = np.linalg.norm(pos - bpos, axis=-1)
            riding_brim = (dist_to_bkt <= 2.40) & (vel[:, 2] <= 1.60) & (np.linalg.norm(vel, axis=-1) <= 3.00)
            free = free & (~riding_brim)
        if not np.any(free):
            return

        free_idx = np.nonzero(free)[0]
        fz = pos[free_idx, 2]
        fvz = vel[free_idx, 2]
        fspeed = np.linalg.norm(vel[free_idx], axis=-1)

        airborne = (
            (fz > self.airborne_z_thresh_m)
            | (fvz > self.airborne_vz_thresh_m_s)
            | (fspeed > self.fast_speed_thresh_m_s)
        )
        high_flung = (
            (fz > self.high_fly_z_thresh_m)
            | (fvz > 2.00)
            | (fspeed > self.extreme_speed_thresh_m_s)
        )

        n_air = int(np.sum(airborne))
        n_high = int(np.sum(high_flung))
        self.airborne_rock_steps += n_air
        self.high_flung_rock_steps += n_high
        if n_air > self.peak_simultaneous_airborne:
            self.peak_simultaneous_airborne = n_air
        if n_high > self.peak_simultaneous_high_flung:
            self.peak_simultaneous_high_flung = n_high
        if n_high > 0:
            self._ever_high_flung_ids.update(int(free_idx[i]) for i in np.nonzero(high_flung)[0])

        self.max_free_rock_speed_m_s = max(self.max_free_rock_speed_m_s, float(np.max(fspeed)))
        self.max_free_rock_vz_m_s = max(self.max_free_rock_vz_m_s, float(np.max(fvz)))
        self.max_free_rock_z_m = max(self.max_free_rock_z_m, float(np.max(fz)))
        self._p99_speeds.append(float(np.percentile(fspeed, 99.5)))

    def summary(self) -> dict[str, Any]:
        return {
            "steps": int(self.steps),
            "airborne_rock_steps": int(self.airborne_rock_steps),
            "high_flung_rock_steps": int(self.high_flung_rock_steps),
            "unique_high_flung_rocks": int(len(self._ever_high_flung_ids)),
            "peak_simultaneous_airborne": int(self.peak_simultaneous_airborne),
            "peak_simultaneous_high_flung": int(self.peak_simultaneous_high_flung),
            "max_free_rock_speed_m_s": round(float(self.max_free_rock_speed_m_s), 3),
            "max_free_rock_vz_m_s": round(float(self.max_free_rock_vz_m_s), 3),
            "max_free_rock_z_m": round(float(self.max_free_rock_z_m), 3),
            "peak_p995_free_rock_speed_m_s": round(
                float(max(self._p99_speeds)) if self._p99_speeds else 0.0, 3
            ),
        }


__all__ = [
    "RockFlightMonitor",
    "V7HydraulicActionFilter",
    "V7SmoothHydraulicConfig",
    "V7_BOOM_RANGE",
    "V7_BUCKET_RANGE",
    "V7_SMOOTH_HYDRAULIC_CFG",
    "V7_STEER_RANGE",
    "V7_UNFILTERED_HYDRAULIC_CFG",
    "V7_WHEEL_RANGE",
    "norm_to_phys",
    "phys_to_norm",
]
