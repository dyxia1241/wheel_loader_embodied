"""Pre-locked multi-scoop short V-cycle acceptance contract & hopper geometry for V7 W4.

Pure Python / NumPy (zero Isaac Sim imports) so evaluators, planners, and offline unit tests
enforce identical delivery verification, safety bounds, and rock-flight diagnostics before
any closed-loop rollout begins. Never modifies any frozen V6 file.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any

import numpy as np

from .wide_yard_v7_layout import (
    ALL_PILE_MODES,
    BAY_BACK_X_M,
    BAY_FRONT_X_M,
    BAY_INNER_HALF_WIDTH_M,
    HOPPER_CENTER_XY,
    HOPPER_INNER_SIZE_XY,
    HOPPER_WALL_HEIGHT_M,
    HOPPER_WALL_THICKNESS_M,
    PileMode,
)


V7_MULTISCOOP_CONTRACT_SCHEMA = "wheel_loader_wide_yard_v7_multiscoop_contract_v1"

# Pre-locked V7 W4 Multi-Scoop Evaluation Parameters (LOCKED BEFORE RUNNING).
V7_MULTISCOOP_TARGET_CYCLES = 3
V7_MULTISCOOP_EPISODE_BUDGET_S = 280.0
V7_MULTISCOOP_LOCAL_SCOOP_BUDGET_S = 22.0
V7_MULTISCOOP_HELD_OUT_SEED = 10000
V7_MULTISCOOP_DEFAULT_PARTICLES = 1600
V7_MULTISCOOP_MODES: tuple[PileMode, ...] = ALL_PILE_MODES

# Pre-locked per-cycle and total delivery gates (true unique rock IDs stably inside hopper).
V7_MIN_CYCLE_DELIVERED_MASS_KG = 200.0
V7_MIN_TOTAL_DELIVERED_MASS_KG_3CYC = 800.0
V7_MAX_CYCLE_RESIDUAL_MASS_KG = 60.0
V7_MAX_LOST_EARLIER_MASS_KG = 15.0

# Exact receiving hopper geometry derived from wide_yard_v7_layout.py (no magic numbers).
_HX, _HY = HOPPER_CENTER_XY
_HL, _HW = HOPPER_INNER_SIZE_XY
_HT = HOPPER_WALL_THICKNESS_M
HOPPER_INTERIOR_X_BOUNDS: tuple[float, float] = (_HX - 0.5 * _HL, _HX + 0.5 * _HL)
HOPPER_INTERIOR_Y_BOUNDS: tuple[float, float] = (_HY - 0.5 * _HW, _HY + 0.5 * _HW)
HOPPER_INTERIOR_Z_BOUNDS: tuple[float, float] = (0.02, 2.60)
HOPPER_OUTER_X_BOUNDS: tuple[float, float] = (
    _HX - 0.5 * _HL - _HT,
    _HX + 0.5 * _HL + _HT,
)
HOPPER_OUTER_Y_BOUNDS: tuple[float, float] = (
    _HY - 0.5 * _HW - _HT,
    _HY + 0.5 * _HW + _HT,
)
HOPPER_STABLE_MAX_SPEED_M_S = 0.45

# Wheel-loader physical chassis/tire footprint extents (from wheel_loader_two_scoop.urdf):
# Front tires centered at (+2.25, +-1.10) r=0.80 => front extent +3.05 m, half-width 1.25 m.
# Rear tires centered at (-2.25, +-1.10) r=0.80 => rear extent -3.05 m, half-width 1.25 m.
LOADER_FRONT_CORNERS_LOCAL: tuple[tuple[float, float], ...] = (
    (3.05, 1.25),
    (3.05, -1.25),
    (0.0, 1.25),
    (0.0, -1.25),
)
LOADER_REAR_CORNERS_LOCAL: tuple[tuple[float, float], ...] = (
    (0.0, 1.25),
    (0.0, -1.25),
    (-3.05, 1.25),
    (-3.05, -1.25),
)

# Workpad global safety bounds covering both the wide bay and the side receiving hopper.
V7_MULTISCOOP_YARD_X_BOUNDS: tuple[float, float] = (-11.0, 12.4)
V7_MULTISCOOP_YARD_Y_BOUNDS: tuple[float, float] = (-13.5, 11.5)
V7_MULTISCOOP_MIN_UPRIGHT_Z: float = 0.78
V7_MULTISCOOP_BAY_WALL_HARD_CLR_M: float = -0.04


@dataclass(frozen=True)
class V7MultiScoopContract:
    schema: str = V7_MULTISCOOP_CONTRACT_SCHEMA
    target_cycles: int = V7_MULTISCOOP_TARGET_CYCLES
    episode_budget_s: float = V7_MULTISCOOP_EPISODE_BUDGET_S
    local_scoop_budget_s: float = V7_MULTISCOOP_LOCAL_SCOOP_BUDGET_S
    held_out_seed: int = V7_MULTISCOOP_HELD_OUT_SEED
    min_cycle_delivered_mass_kg: float = V7_MIN_CYCLE_DELIVERED_MASS_KG
    min_total_delivered_mass_kg: float = V7_MIN_TOTAL_DELIVERED_MASS_KG_3CYC
    max_cycle_residual_mass_kg: float = V7_MAX_CYCLE_RESIDUAL_MASS_KG
    max_lost_earlier_mass_kg: float = V7_MAX_LOST_EARLIER_MASS_KG
    hopper_center_xy: tuple[float, float] = HOPPER_CENTER_XY
    hopper_inner_size_xy: tuple[float, float] = HOPPER_INNER_SIZE_XY
    hopper_wall_height_m: float = HOPPER_WALL_HEIGHT_M
    bay_inner_width_m: float = round(2.0 * BAY_INNER_HALF_WIDTH_M, 3)
    bay_x_bounds: tuple[float, float] = (BAY_FRONT_X_M, BAY_BACK_X_M)
    modes: tuple[str, ...] = V7_MULTISCOOP_MODES

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def sha256(self) -> str:
        encoded = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


DEFAULT_V7_MULTISCOOP_CONTRACT = V7MultiScoopContract()


def _signed_distance_point_to_box_2d(
    px: float,
    py: float,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
) -> float:
    """Signed Euclidean distance from 2D point to axis-aligned box (>0 outside, <=0 inside)."""
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    if dx > 0.0 or dy > 0.0:
        return math.hypot(dx, dy)
    # Inside box: negative distance to closest face.
    return -min(px - x0, x1 - px, py - y0, y1 - py)


def compute_hopper_chassis_clearance_m(
    root_x: float,
    root_y: float,
    rear_heading_rad: float,
    front_heading_rad: float,
) -> float:
    """Minimum signed 2D distance (m) from loader front/rear tire envelope to hopper outer walls."""
    cr, sr = math.cos(rear_heading_rad), math.sin(rear_heading_rad)
    cf, sf = math.cos(front_heading_rad), math.sin(front_heading_rad)

    min_clr = float("inf")
    for lx, ly in LOADER_FRONT_CORNERS_LOCAL:
        wx = root_x + lx * cf - ly * sf
        wy = root_y + lx * sf + ly * cf
        min_clr = min(
            min_clr,
            _signed_distance_point_to_box_2d(wx, wy, HOPPER_OUTER_X_BOUNDS, HOPPER_OUTER_Y_BOUNDS),
        )
    for lx, ly in LOADER_REAR_CORNERS_LOCAL:
        wx = root_x + lx * cr - ly * sr
        wy = root_y + lx * sr + ly * cr
        min_clr = min(
            min_clr,
            _signed_distance_point_to_box_2d(wx, wy, HOPPER_OUTER_X_BOUNDS, HOPPER_OUTER_Y_BOUNDS),
        )
    return float(min_clr)


def compute_bucket_center_world_xy(
    root_x: float,
    root_y: float,
    front_heading_rad: float,
    boom_rad: float,
    bucket_rad: float,
) -> tuple[float, float, float]:
    """Forward kinematics of bucket bowl center (x, y, z) from onboard sensors only.

    Uses exact URDF link offsets (boom pivot +2.50 m, z=1.62 m; boom length 2.80 m;
    bucket bowl center +1.10 m ahead of bucket tilt joint).
    """
    x_piv = 2.50 + 2.80 * math.cos(boom_rad)
    z_piv = 1.62 + 2.80 * math.sin(boom_rad)
    world_pitch = bucket_rad - boom_rad  # positive = pitched downward (dump)
    x_fwd = x_piv + 1.10 * math.cos(world_pitch)
    z_ctr = z_piv - 1.10 * math.sin(world_pitch)
    cf, sf = math.cos(front_heading_rad), math.sin(front_heading_rad)
    return (
        float(root_x + x_fwd * cf),
        float(root_y + x_fwd * sf),
        float(z_ctr),
    )


def compute_bucket_lip_z_m(boom_rad: float, bucket_rad: float) -> float:
    """Exact height z (m) of the bucket cutting lip above the ground plane."""
    z_piv = 1.62 + 2.80 * math.sin(boom_rad)
    world_pitch = bucket_rad - boom_rad
    return float(z_piv - 2.15 * math.sin(world_pitch) - 0.24 * math.cos(world_pitch))


def compute_hopper_delivered_rocks(
    rock_pos_local: np.ndarray,
    rock_lin_vel: np.ndarray,
    particle_masses: np.ndarray,
    *,
    exclude_mask: np.ndarray | None = None,
    max_speed_m_s: float = HOPPER_STABLE_MAX_SPEED_M_S,
) -> tuple[np.ndarray, int, float]:
    """Identify rocks resting stably inside the receiving hopper interior.

    Returns:
        stable_mask: (N,) bool mask of rocks stably inside the hopper.
        stable_count: int count of stable rocks inside hopper.
        stable_mass_kg: float total mass (kg) of stable rocks inside hopper.
    """
    pos = np.asarray(rock_pos_local, dtype=np.float32)
    vel = np.asarray(rock_lin_vel, dtype=np.float32)
    masses = np.asarray(particle_masses, dtype=np.float32)
    speed = np.linalg.norm(vel, axis=-1)

    x0, x1 = HOPPER_INTERIOR_X_BOUNDS
    y0, y1 = HOPPER_INTERIOR_Y_BOUNDS
    z0, z1 = HOPPER_INTERIOR_Z_BOUNDS
    mask = (
        (pos[:, 0] >= x0)
        & (pos[:, 0] <= x1)
        & (pos[:, 1] >= y0)
        & (pos[:, 1] <= y1)
        & (pos[:, 2] >= z0)
        & (pos[:, 2] <= z1)
        & (speed <= float(max_speed_m_s))
    )
    if exclude_mask is not None:
        mask = mask & (~np.asarray(exclude_mask, dtype=bool))
    count = int(np.sum(mask))
    mass_kg = float(np.sum(masses[mask])) if count > 0 else 0.0
    return mask, count, mass_kg


def evaluate_v7_multiscoop_episode(
    *,
    cycle_records: list[dict[str, Any]],
    safety_flags: dict[str, bool],
    elapsed_s: float,
    total_pile_mass_kg: float,
    contract: V7MultiScoopContract | None = None,
) -> dict[str, Any]:
    """Apply pre-locked V7 W4 multi-scoop acceptance rules to a completed episode."""
    c = DEFAULT_V7_MULTISCOOP_CONTRACT if contract is None else contract
    reasons: list[str] = []

    for key in ("loader_flipped", "loader_oob", "hopper_collision", "non_finite"):
        if bool(safety_flags.get(key, False)):
            reasons.append(f"safety_violation:{key}")
    if elapsed_s > c.episode_budget_s + 1.0e-6:
        reasons.append(f"episode_budget_exceeded:{elapsed_s:.1f}>{c.episode_budget_s:.1f}")

    if len(cycle_records) < c.target_cycles:
        reasons.append(f"incomplete_cycles:{len(cycle_records)}/{c.target_cycles}")

    total_delivered_kg = 0.0
    total_delivered_rocks = 0
    seen_delivered_ids: set[int] = set()
    cycle_verdicts: list[dict[str, Any]] = []
    min_wall_clr_ep = 5.0
    total_high_flung_steps = 0

    for cyc_idx in range(1, c.target_cycles + 1):
        rec = next((r for r in cycle_records if int(r.get("cycle", -1)) == cyc_idx), None)
        if rec is None:
            cycle_verdicts.append(
                {"cycle": cyc_idx, "passed": False, "reasons": ["missing_cycle"]}
            )
            continue

        new_ids = set(int(i) for i in rec.get("new_delivered_ids", ()))
        overlap = new_ids.intersection(seen_delivered_ids)
        seen_delivered_ids.update(new_ids)
        deliv_kg = float(rec.get("new_delivered_mass_kg", 0.0))
        resid_kg = float(rec.get("residual_mass_kg", 0.0))
        lost_kg = float(rec.get("lost_earlier_mass_kg", 0.0))
        wall_clr = float(rec.get("min_bay_wall_clearance_m", 5.0))
        min_wall_clr_ep = min(min_wall_clr_ep, wall_clr)
        rf = rec.get("rock_flight", {}) or {}
        total_high_flung_steps += int(rf.get("high_flung_rock_steps", 0))

        total_delivered_kg += deliv_kg
        total_delivered_rocks += len(new_ids)

        c_reasons: list[str] = []
        if deliv_kg < c.min_cycle_delivered_mass_kg:
            c_reasons.append(
                f"delivered_below_min:{deliv_kg:.1f}<{c.min_cycle_delivered_mass_kg:.1f}"
            )
        if resid_kg > c.max_cycle_residual_mass_kg:
            c_reasons.append(
                f"residual_above_max:{resid_kg:.1f}>{c.max_cycle_residual_mass_kg:.1f}"
            )
        if lost_kg > c.max_lost_earlier_mass_kg:
            c_reasons.append(
                f"lost_earlier_above_max:{lost_kg:.1f}>{c.max_lost_earlier_mass_kg:.1f}"
            )
        if overlap:
            c_reasons.append(f"duplicate_delivery_ids:{len(overlap)}")

        c_passed = not c_reasons
        if not c_passed:
            reasons.extend(f"cycle_{cyc_idx}:{r}" for r in c_reasons)
        cycle_verdicts.append(
            {
                "cycle": cyc_idx,
                "passed": c_passed,
                "scooped_mass_kg": round(float(rec.get("scooped_mass_kg", 0.0)), 1),
                "new_delivered_mass_kg": round(deliv_kg, 1),
                "new_delivered_rocks": len(new_ids),
                "residual_mass_kg": round(resid_kg, 1),
                "lost_earlier_mass_kg": round(lost_kg, 1),
                "cut_lip_y_m": round(float(rec.get("cut_lip_y_m", 0.0)), 3),
                "peak_abs_steer_deg": round(float(rec.get("peak_abs_steer_deg", 0.0)), 1),
                "min_bay_wall_clearance_m": round(wall_clr, 3),
                "wall_safe": bool(wall_clr >= 0.0),
                "reasons": c_reasons,
            }
        )

    min_total = c.min_total_delivered_mass_kg if c.target_cycles >= 3 else (
        c.target_cycles * c.min_cycle_delivered_mass_kg
    )
    if total_delivered_kg < min_total:
        reasons.append(f"total_delivered_below_min:{total_delivered_kg:.1f}<{min_total:.1f}")

    clearing_ratio = total_delivered_kg / max(total_pile_mass_kg, 1.0)
    return {
        "schema": "wheel_loader_wide_yard_v7_multiscoop_eval_v1",
        "contract_sha256": c.sha256(),
        "passed": not reasons,
        "elapsed_s": round(float(elapsed_s), 2),
        "completed_cycles": len(cycle_records),
        "target_cycles": int(c.target_cycles),
        "total_delivered_mass_kg": round(float(total_delivered_kg), 1),
        "total_delivered_rocks": int(total_delivered_rocks),
        "total_pile_mass_kg": round(float(total_pile_mass_kg), 1),
        "clearing_ratio": round(float(clearing_ratio), 4),
        "min_bay_wall_clearance_m": round(float(min_wall_clr_ep), 3),
        "all_cycles_wall_safe": bool(min_wall_clr_ep >= 0.0),
        "total_high_flung_rock_steps": int(total_high_flung_steps),
        "cycle_verdicts": cycle_verdicts,
        "reasons": reasons,
    }


__all__ = [
    "DEFAULT_V7_MULTISCOOP_CONTRACT",
    "HOPPER_INTERIOR_X_BOUNDS",
    "HOPPER_INTERIOR_Y_BOUNDS",
    "HOPPER_INTERIOR_Z_BOUNDS",
    "HOPPER_OUTER_X_BOUNDS",
    "HOPPER_OUTER_Y_BOUNDS",
    "HOPPER_STABLE_MAX_SPEED_M_S",
    "LOADER_FRONT_CORNERS_LOCAL",
    "LOADER_REAR_CORNERS_LOCAL",
    "V7MultiScoopContract",
    "V7_MAX_CYCLE_RESIDUAL_MASS_KG",
    "V7_MAX_LOST_EARLIER_MASS_KG",
    "V7_MIN_CYCLE_DELIVERED_MASS_KG",
    "V7_MIN_TOTAL_DELIVERED_MASS_KG_3CYC",
    "V7_MULTISCOOP_BAY_WALL_HARD_CLR_M",
    "V7_MULTISCOOP_CONTRACT_SCHEMA",
    "V7_MULTISCOOP_DEFAULT_PARTICLES",
    "V7_MULTISCOOP_EPISODE_BUDGET_S",
    "V7_MULTISCOOP_HELD_OUT_SEED",
    "V7_MULTISCOOP_LOCAL_SCOOP_BUDGET_S",
    "V7_MULTISCOOP_MIN_UPRIGHT_Z",
    "V7_MULTISCOOP_MODES",
    "V7_MULTISCOOP_TARGET_CYCLES",
    "V7_MULTISCOOP_YARD_X_BOUNDS",
    "V7_MULTISCOOP_YARD_Y_BOUNDS",
    "compute_bucket_center_world_xy",
    "compute_bucket_lip_z_m",
    "compute_hopper_chassis_clearance_m",
    "compute_hopper_delivered_rocks",
    "evaluate_v7_multiscoop_episode",
]
