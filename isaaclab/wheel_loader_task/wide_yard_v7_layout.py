"""Pure-Python geometry, procedural pile generator, and 2D heightmap encoder for V7 Wide Yard.

No Isaac Sim imports so layout invariants, non-overlapping multi-mode gravel
spawns, and fixed-size 2D heightmap observations are unit-tested offline.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Literal, Sequence

import numpy as np


WIDE_YARD_V7_SCHEMA = "wheel_loader_wide_yard_v7_layout_v1"

# Wide 3-sided quarry bay (~3.0x bucket width of 2.80 m) so the articulated
# wheel loader has full lateral offset (+/-2.5 m) and yaw cut (+/-25 deg) freedom.
BAY_FRONT_X_M = 5.40
BAY_BACK_X_M = 11.40
BAY_INNER_HALF_WIDTH_M = 4.20  # 8.40 m net inner bay width
BAY_WALL_THICKNESS_M = 0.36
BAY_WALL_HEIGHT_M = 2.25
BAY_FLOOR_THICKNESS_M = 0.08  # Top surface flush at z = 0.00 m

# Loader spawn reference on the open approach apron in front of the wide bay.
LOADER_DEFAULT_SPAWN_POS = (-1.60, 0.0, 0.82)

# Compact receiving hopper positioned to the right-front side of the open yard
# for a clean short V-cycle transfer outside the wide bay sweep envelope.
HOPPER_CENTER_XY = (1.60, -7.80)
HOPPER_INNER_SIZE_XY = (3.60, 3.20)
HOPPER_WALL_HEIGHT_M = 1.35
HOPPER_WALL_THICKNESS_M = 0.22

# Fixed-dimension 2D Pile Heightmap & Density Grid covering the active quarry bay
# (independent of particle count: works identically for 400, 600, 800, or 1000 rocks).
HEIGHTMAP_X_BOUNDS = (BAY_FRONT_X_M - 0.60, BAY_BACK_X_M)  # 4.80 .. 11.40 m (6.60 m)
HEIGHTMAP_Y_BOUNDS = (-BAY_INNER_HALF_WIDTH_M, BAY_INNER_HALF_WIDTH_M)  # -4.20 .. +4.20 m (8.40 m)
HEIGHTMAP_NX = 10
HEIGHTMAP_NY = 12
HEIGHTMAP_CELLS = HEIGHTMAP_NX * HEIGHTMAP_NY  # 120 cells

PileMode = Literal[
    "center_mound",
    "left_eccentric",
    "right_eccentric",
    "tall_steep",
    "flat_spread",
    "twin_peak_residual",
]

ALL_PILE_MODES: tuple[PileMode, ...] = (
    "center_mound",
    "left_eccentric",
    "right_eccentric",
    "tall_steep",
    "flat_spread",
    "twin_peak_residual",
)


@dataclass(frozen=True)
class PileSpec:
    mode: PileMode
    # Each lobe is (center_x, center_y, radius_x, radius_y, max_height_m, weight)
    lobes: tuple[tuple[float, float, float, float, float, float], ...]


def pile_spec_for_mode(mode: PileMode) -> PileSpec:
    """Return canonical wide-bay conical pile profiles engineered to force pile-adaptive strategy.

    Sized cleanly to support 400 through 2,000+ fine fractured quarry rocks per bay
    while banking realistically against the 2.25 m concrete retaining walls.
    """
    if mode == "center_mound":
        return PileSpec(mode=mode, lobes=((9.35, 0.0, 2.35, 2.35, 1.85, 1.0),))
    if mode == "left_eccentric":
        # Strongly shifted left (+Y), banked into rear-left bay walls.
        return PileSpec(mode=mode, lobes=((9.45, 2.15, 2.30, 2.05, 1.95, 1.0),))
    if mode == "right_eccentric":
        # Strongly shifted right (-Y): mirror of left_eccentric.
        return PileSpec(mode=mode, lobes=((9.45, -2.15, 2.30, 2.05, 1.95, 1.0),))
    if mode == "tall_steep":
        # Compact tall stockpile banked tightly against the rear concrete wall.
        return PileSpec(mode=mode, lobes=((10.15, 0.0, 2.20, 2.20, 2.35, 1.0),))
    if mode == "flat_spread":
        # Wide shallow blanket across ~7.5 m: rewards low-level extended sweep before curl.
        return PileSpec(mode=mode, lobes=((8.55, 0.0, 2.75, 3.85, 0.78, 1.0),))
    if mode == "twin_peak_residual":
        # Post-Scoop-1 residual state: empty center trough (|y| < 0.85 m), two substantial
        # conical peaks left (+2.50 m) and right (-2.50 m). Straight center cut gets ~0 rocks!
        return PileSpec(
            mode=mode,
            lobes=(
                (9.45, 2.50, 2.10, 1.65, 1.85, 0.5),
                (9.45, -2.50, 2.10, 1.65, 1.85, 0.5),
            ),
        )
    raise ValueError(f"Unknown V7 pile mode: {mode}")


def _bay_safe_bounds(margin_m: float = 0.20) -> tuple[float, float, float, float]:
    return (
        BAY_FRONT_X_M + margin_m,
        BAY_BACK_X_M - margin_m,
        -BAY_INNER_HALF_WIDTH_M + margin_m,
        BAY_INNER_HALF_WIDTH_M - margin_m,
    )


def generate_pile_positions(
    count: int,
    *,
    mode: PileMode = "center_mound",
    spacing_m: float = 0.190,
    base_z_m: float = 0.105,
    seed: int = 42,
    xy_shift: tuple[float, float] = (0.0, 0.0),
) -> list[tuple[float, float, float]]:
    """Generate deterministic, non-overlapping 3D spawn positions inside the wide bay.

    Particles are laid on a staggered close-packed lattice clipped by the
    requested lobe height envelope, so they settle fast (<1.5 s) with zero
    initial interpenetration and zero violent pops.
    """
    if count <= 0:
        raise ValueError("Particle count must be positive.")
    spec = pile_spec_for_mode(mode)
    rng = random.Random(seed)
    x_min, x_max, y_min, y_max = _bay_safe_bounds(margin_m=0.20)
    dx_shift, dy_shift = xy_shift

    layer_dz = spacing_m * 0.92
    # Build candidate lattice points ranked by relative lobe fill so any requested
    # count (400 / 600 / 800 / 1000) fills the exact target pile silhouette cleanly.
    candidates: list[tuple[float, float, float, float]] = []

    max_layers = 22
    for layer in range(max_layers):
        z = base_z_m + layer * layer_dz
        x_offset = 0.5 * spacing_m if (layer % 2 == 1) else 0.0
        y_offset = 0.5 * spacing_m if ((layer // 2) % 2 == 1) else 0.0

        nx = int(math.floor((x_max - x_min) / spacing_m))
        ny = int(math.floor((y_max - y_min) / spacing_m))
        for ix in range(nx + 1):
            px = x_min + ix * spacing_m + x_offset
            if px > x_max:
                continue
            for iy in range(ny + 1):
                py = y_min + iy * spacing_m + y_offset
                if py > y_max:
                    continue

                # Evaluate conical level-set u = r/R + (z - base_z)/H across all lobes.
                # Selecting the smallest-u slots fills a true 3D cone of exact target
                # aspect ratio H/R for any requested particle count (400 .. 2000).
                best_u = 999.0
                for cx, cy, rx, ry, max_h, _w in spec.lobes:
                    norm_r = math.hypot((px - (cx + dx_shift)) / rx, (py - (cy + dy_shift)) / ry)
                    if norm_r >= 1.0:
                        continue
                    u = norm_r + (z - base_z_m) / max(max_h, 0.15)
                    if u < best_u:
                        best_u = u
                if best_u <= 1.40:
                    jx = rng.uniform(-0.004, 0.004)
                    jy = rng.uniform(-0.004, 0.004)
                    candidates.append(
                        (
                            best_u,
                            min(max(px + jx, x_min), x_max),
                            min(max(py + jy, y_min), y_max),
                            z,
                        )
                    )

    if len(candidates) < count:
        raise ValueError(
            f"Pile mode '{mode}' produced only {len(candidates)} lattice slots "
            f"for requested count={count} at spacing_m={spacing_m:.3f}."
        )

    candidates.sort(key=lambda item: item[0])
    chosen = candidates[:count]
    return [(x, y, z) for (_s, x, y, z) in chosen]


def compute_pile_heightmap_np(
    positions_xyz: np.ndarray,
    *,
    x_bounds: tuple[float, float] = HEIGHTMAP_X_BOUNDS,
    y_bounds: tuple[float, float] = HEIGHTMAP_Y_BOUNDS,
    nx: int = HEIGHTMAP_NX,
    ny: int = HEIGHTMAP_NY,
    particle_radius_m: float = 0.065,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode arbitrary N-particle pile into fixed (nx, ny) max-height and count grids.

    Args:
        positions_xyz: shape (..., N, 3) particle centers in env-local coordinates.
    Returns:
        height_grid: shape (..., nx, ny) top surface height in meters (0 where empty).
        count_grid: shape (..., nx, ny) particle counts per cell (float32).
    """
    pts = np.asarray(positions_xyz, dtype=np.float32)
    single = pts.ndim == 2
    if single:
        pts = pts[None, ...]
    batch = pts.shape[0]
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    dx = (x1 - x0) / nx
    dy = (y1 - y0) / ny

    height_grid = np.zeros((batch, nx, ny), dtype=np.float32)
    count_grid = np.zeros((batch, nx, ny), dtype=np.float32)

    px = pts[..., 0]
    py = pts[..., 1]
    pz = pts[..., 2] + particle_radius_m

    ix = np.floor((px - x0) / dx).astype(np.int64)
    iy = np.floor((py - y0) / dy).astype(np.int64)
    valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (pz > 0.0)

    for b in range(batch):
        m = valid[b]
        if not np.any(m):
            continue
        bx = ix[b, m]
        by = iy[b, m]
        bz = pz[b, m]
        np.maximum.at(height_grid[b], (bx, by), bz)
        np.add.at(count_grid[b], (bx, by), 1.0)

    if single:
        return height_grid[0], count_grid[0]
    return height_grid, count_grid


def wide_bay_wall_specs() -> dict[str, dict]:
    """Static retaining walls & floor slab for the 8.40 m wide quarry bay."""
    t = BAY_WALL_THICKNESS_M
    h = BAY_WALL_HEIGHT_M
    bay_len = BAY_BACK_X_M - BAY_FRONT_X_M
    bay_mid_x = 0.5 * (BAY_FRONT_X_M + BAY_BACK_X_M)
    half_w = BAY_INNER_HALF_WIDTH_M
    return {
        "bay_floor": {
            "size": (bay_len + 1.20, 2.0 * half_w + 2.0 * t, BAY_FLOOR_THICKNESS_M),
            "pos": (bay_mid_x - 0.60, 0.0, -0.5 * BAY_FLOOR_THICKNESS_M),
        },
        "bay_back_wall": {
            "size": (t, 2.0 * half_w + 2.0 * t, h),
            "pos": (BAY_BACK_X_M + 0.5 * t, 0.0, 0.5 * h),
        },
        "bay_left_wall": {
            "size": (bay_len, t, h),
            "pos": (bay_mid_x, half_w + 0.5 * t, 0.5 * h),
        },
        "bay_right_wall": {
            "size": (bay_len, t, h),
            "pos": (bay_mid_x, -(half_w + 0.5 * t), 0.5 * h),
        },
    }


def wide_yard_summary(particle_counts: Sequence[int] = (400, 600, 800)) -> dict:
    return {
        "schema": WIDE_YARD_V7_SCHEMA,
        "bay_inner_width_m": round(2.0 * BAY_INNER_HALF_WIDTH_M, 3),
        "bay_depth_m": round(BAY_BACK_X_M - BAY_FRONT_X_M, 3),
        "heightmap_shape": [HEIGHTMAP_NX, HEIGHTMAP_NY],
        "pile_modes": list(ALL_PILE_MODES),
        "benchmark_counts": list(particle_counts),
    }
