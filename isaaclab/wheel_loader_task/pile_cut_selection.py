"""Choose one bounded longitudinal cut endpoint from the current source surface."""

from __future__ import annotations

import math

from .granular_multicycle_layout import (
    FEED_RAMP_CENTER, FEED_RAMP_PITCH_RAD, FEED_RAMP_SIZE,
    PICKUP_APRON_CENTER, PICKUP_APRON_PITCH_RAD, PICKUP_APRON_SIZE,
    PARTICLE_SIDE_M, RAISED_PICKUP_FRONT_X, RAISED_PICKUP_DECK_START_X,
    RAISED_PICKUP_DECK_END_X, RAISED_PICKUP_DECK_Z,
)


def source_support_height(x: float) -> float:
    if x < 6.18:
        return 0.0
    center, size, angle = PICKUP_APRON_CENTER, PICKUP_APRON_SIZE, PICKUP_APRON_PITCH_RAD
    front = center[0] - size[2] * math.sin(angle) / 2 - size[0] * math.cos(angle) / 2
    rear = center[0] - size[2] * math.sin(angle) / 2 + size[0] * math.cos(angle) / 2
    if x < front:
        return 0.015
    if x > rear:
        center, size, angle = FEED_RAMP_CENTER, FEED_RAMP_SIZE, FEED_RAMP_PITCH_RAD
    return center[2] + math.tan(angle) * (x - center[0]) + size[2] / (2 * math.cos(angle))


def raised_pickup_support_height(x: float) -> float:
    if RAISED_PICKUP_FRONT_X <= x <= RAISED_PICKUP_DECK_END_X:
        ramp_fraction = min(1.0, (x - RAISED_PICKUP_FRONT_X) /
            (RAISED_PICKUP_DECK_START_X - RAISED_PICKUP_FRONT_X))
        return RAISED_PICKUP_DECK_Z * ramp_fraction
    return source_support_height(x)


def select_cut_target(positions: list[list[float]], *, support_height=source_support_height) -> dict:
    """Use the front fifth of the low central bank, then allow 0.58 m for loading."""
    candidates = sorted(
        x for x, y, z in positions
        if 6.20 <= x <= 9.40 and abs(y) <= 1.25
        and 0.04 <= z - support_height(x) <= 0.60
    )
    if len(candidates) < 4:
        return {"target_x_m": 7.56, "candidate_count": len(candidates), "front_quantile_x_m": None,
                "reason": "insufficient_low_central_material"}
    index = 0.20 * (len(candidates) - 1)
    lower = math.floor(index)
    upper = math.ceil(index)
    front = candidates[lower] + (index - lower) * (candidates[upper] - candidates[lower])
    target = min(8.10, max(7.30, front + 0.58))
    # Resolve meaningful bank movement at half a nominal particle width.
    # Small coordinate changes should retain the established nominal cut.
    near_nominal = abs(target - 7.56) <= PARTICLE_SIDE_M / 2
    return {"target_x_m": 7.56 if near_nominal else target,
            "candidate_count": len(candidates), "front_quantile_x_m": front,
            "nominal_deadband_m": PARTICLE_SIDE_M / 2,
            "reason": "within_nominal_particle_scale" if near_nominal
            else "low_bank_front_quantile_plus_loading_distance"}


def recovery_cut_target(*, accepted: bool, attempt: int, previous_target_m: float) -> float | None:
    """After one rejected load, allow one deeper cut inside the proven guard band."""
    if attempt < 1 or not math.isfinite(previous_target_m) or not 7.30 <= previous_target_m <= 8.10:
        raise ValueError("Invalid scoop recovery state.")
    if accepted or attempt >= 2 or previous_target_m >= 8.10 - 1e-6:
        return None
    return min(8.10, previous_target_m + 0.30)


def select_recovery_lane(positions: list[list[float]], cut_target_m: float) -> dict:
    """Pick a supported bucket swath at the actual cut, excluding front outliers."""
    if not 7.30 <= cut_target_m <= 8.10:
        raise ValueError("Recovery lane selection requires a guarded cut endpoint.")
    candidates = [(x, y) for x, y, z in positions
                  if cut_target_m - 0.90 <= x <= cut_target_m + 0.25
                  and 0.04 <= z - source_support_height(x) <= 0.60]
    scores = [{"lane_y_m": lane, "material_count": sum(abs(y - lane) <= 1.15 for _, y in candidates)}
              for lane in (-0.28, -0.14, 0.0, 0.14, 0.28)]
    best = max(scores, key=lambda row: (row["material_count"], -abs(row["lane_y_m"])))
    return {"lane_y_m": best["lane_y_m"], "candidate_count": len(candidates), "scores": scores,
            "reason": "densest_supported_swath_at_recovery_cut"}


def entry_pose_ready(lip_clearance_m: float, floor_clearance_m: float, plate_pitch_rad: float) -> bool:
    return (0.045 <= lip_clearance_m <= 0.12 and floor_clearance_m >= 0.025
            and abs(plate_pitch_rad - 0.035) < 0.11)
