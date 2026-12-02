"""Shared collision geometry and reset poses for the multi-trip pickup apron."""

import math
from functools import partial

from .granular_multicycle_layout import PARTICLE_COUNT, PARTICLE_SIDE_M


PROFILE = "wheel_loader_transfer_apron_v1"
STEEPER_PROFILE = "wheel_loader_transfer_apron_steeper_v1"
SIDE_CHEEK_PROFILE = "wheel_loader_transfer_apron_cheeked_v1"
GRAVITY_FUNNEL_PROFILE = "wheel_loader_gravity_funnel_apron_v1"
WORKING_WIDTH_M = 3.80
MOUTH_WIDTH_M = 4.30
# Moderate industrial wear-plate side cheeks (keep 4/14/24 deg longitudinal bed
# and 3.5 kg granules while returning side-wing spillage into the 3.10 m lane).
CHEEK_OUTER_WIDTH_M = 4.10
CHEEK_CHANNEL_WIDTH_M = 3.10
CHEEK_MOUTH_WIDTH_M = 4.50
CHEEK_SIDE_PITCH_DEG = 38.0
CHEEK_START_X_M = 6.22
CHEEK_WALL_THICKNESS_M = 0.16
CHEEK_CURB_START_X_M = 5.56
CHEEK_CURB_END_X_M = 6.24
FUNNEL_OUTER_WIDTH_M = 4.30
FUNNEL_CHANNEL_WIDTH_M = 3.10
FUNNEL_MOUTH_WIDTH_M = 4.70
FUNNEL_SIDE_PITCH_DEG = 55.0
FUNNEL_PARTICLE_MASS_KG = 5.25
DECK_START_M = 6.18
DECK_END_M = 7.93
FEED_START_M = 8.43
BACK_FACE_M = 10.94
WALL_THICKNESS_M = 0.14

def _points(pitches, entry_rise=0.03):
    coords = [(5.78, 0.0), (DECK_START_M, entry_rise)]
    for end_x, pitch in zip((DECK_END_M, FEED_START_M, BACK_FACE_M), pitches, strict=True):
        x, z = coords[-1]
        coords.append((end_x, z + math.tan(math.radians(pitch)) * (end_x - x)))
    return tuple(coords)


BASE_PITCHES_DEG = (2, 10, 18)
STEEPER_PITCHES_DEG = (4, 14, 24)
FUNNEL_PITCHES_DEG = (1, 32, 42)
SURFACE_POINTS = _points(BASE_PITCHES_DEG)
SURFACE_SEGMENTS = tuple(zip(SURFACE_POINTS, SURFACE_POINTS[1:]))
STEEPER_SURFACE_POINTS = _points(STEEPER_PITCHES_DEG)
STEEPER_SURFACE_SEGMENTS = tuple(zip(STEEPER_SURFACE_POINTS, STEEPER_SURFACE_POINTS[1:]))
FUNNEL_SURFACE_POINTS = _points(FUNNEL_PITCHES_DEG, entry_rise=0.005)
FUNNEL_SURFACE_SEGMENTS = tuple(zip(FUNNEL_SURFACE_POINTS, FUNNEL_SURFACE_POINTS[1:]))


def surface_segments(steeper=False, funnel=False):
    if funnel:
        return FUNNEL_SURFACE_SEGMENTS
    return STEEPER_SURFACE_SEGMENTS if steeper else SURFACE_SEGMENTS


def working_width(*, funnel=False, side_cheeks=False):
    if funnel:
        return FUNNEL_OUTER_WIDTH_M
    return CHEEK_OUTER_WIDTH_M if side_cheeks else WORKING_WIDTH_M


def support_height(x, y=0.0, *, steeper=False, funnel=False, side_cheeks=False):
    """Return the height of the same top faces authored into the scene."""
    eff_steeper = steeper or side_cheeks
    if abs(y) <= working_width(funnel=funnel, side_cheeks=side_cheeks) / 2:
        for (x0, z0), (x1, z1) in surface_segments(eff_steeper, funnel):
            if x0 <= x <= x1:
                z = z0 + (z1 - z0) * (x - x0) / (x1 - x0)
                if funnel:
                    lateral = max(0.0, abs(y) - FUNNEL_CHANNEL_WIDTH_M / 2)
                    z += math.tan(math.radians(FUNNEL_SIDE_PITCH_DEG)) * lateral
                elif side_cheeks and x >= CHEEK_START_X_M:
                    lateral = max(0.0, abs(y) - CHEEK_CHANNEL_WIDTH_M / 2)
                    z += math.tan(math.radians(CHEEK_SIDE_PITCH_DEG)) * lateral
                return z
    return 0.0


def support_for(cfg):
    return partial(
        support_height,
        steeper=getattr(cfg, "steeper_transfer_apron", False),
        funnel=getattr(cfg, "gravity_funnel_apron", False),
        side_cheeks=getattr(cfg, "side_cheek_apron", False),
    )


def slab_geometry(start, end, thickness=0.08, *, width=WORKING_WIDTH_M):
    """Build a rotated box from the two endpoints of its top face."""
    x0, z0 = start
    x1, z1 = end
    pitch = math.atan2(z1 - z0, x1 - x0)
    return {
        "size": (math.hypot(x1 - x0, z1 - z0), width, thickness),
        "position": ((x0 + x1) / 2 + thickness / 2 * math.sin(pitch), 0.0,
                     (z0 + z1) / 2 - thickness / 2 * math.cos(pitch)),
        "rotation_xyzw": (0.0, -math.sin(pitch / 2), 0.0, math.cos(pitch / 2)),
    }


def curb_geometry(sign, *, funnel=False, side_cheeks=False):
    """Open the working corridor over a flared approach mouth."""
    if side_cheeks and not funnel:
        start_x, end_x = CHEEK_CURB_START_X_M, CHEEK_CURB_END_X_M
        mouth = CHEEK_MOUTH_WIDTH_M
        width = CHEEK_OUTER_WIDTH_M
        wall_t = CHEEK_WALL_THICKNESS_M
        height = 0.56
    else:
        start_x, end_x = 5.80, 6.70
        mouth = FUNNEL_MOUTH_WIDTH_M if funnel else MOUTH_WIDTH_M
        width = working_width(funnel=funnel)
        wall_t = WALL_THICKNESS_M
        height = 0.38
    start_y = sign * (mouth + wall_t) / 2
    end_y = sign * (width + wall_t) / 2
    yaw = math.atan2(end_y - start_y, end_x - start_x)
    return {
        "size": (math.hypot(end_x - start_x, end_y - start_y), wall_t, height),
        "position": ((start_x + end_x) / 2, (start_y + end_y) / 2, height / 2),
        "rotation_xyzw": (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)),
    }


def _quaternion_xyzw(columns):
    """Convert a right-handed rotation matrix, given by columns, to XYZW."""
    matrix = tuple(zip(*columns))
    trace = matrix[0][0] + matrix[1][1] + matrix[2][2]
    if trace > 0:
        scale = math.sqrt(trace + 1.0) * 2
        return ((matrix[2][1] - matrix[1][2]) / scale,
            (matrix[0][2] - matrix[2][0]) / scale,
            (matrix[1][0] - matrix[0][1]) / scale, scale / 4)
    index = max(range(3), key=lambda i: matrix[i][i])
    if index == 0:
        scale = math.sqrt(1.0 + matrix[0][0] - matrix[1][1] - matrix[2][2]) * 2
        return (scale / 4, (matrix[0][1] + matrix[1][0]) / scale,
            (matrix[0][2] + matrix[2][0]) / scale, (matrix[2][1] - matrix[1][2]) / scale)
    if index == 1:
        scale = math.sqrt(1.0 + matrix[1][1] - matrix[0][0] - matrix[2][2]) * 2
        return ((matrix[0][1] + matrix[1][0]) / scale, scale / 4,
            (matrix[1][2] + matrix[2][1]) / scale, (matrix[0][2] - matrix[2][0]) / scale)
    scale = math.sqrt(1.0 + matrix[2][2] - matrix[0][0] - matrix[1][1]) * 2
    return ((matrix[0][2] + matrix[2][0]) / scale,
        (matrix[1][2] + matrix[2][1]) / scale, scale / 4,
        (matrix[1][0] - matrix[0][1]) / scale)


def _angled_side_plane_geometry(
    sign, start, end, *, inner_half_m, outer_half_m, side_pitch_deg, thickness=0.08
):
    """Build one compound-pitch side plane whose top face meets the central lane."""
    x0, z0 = start
    x1, z1 = end
    longitudinal = (z1 - z0) / (x1 - x0)
    lateral = sign * math.tan(math.radians(side_pitch_deg))
    u_scale = math.sqrt(1 + longitudinal**2)
    u = (1 / u_scale, 0.0, longitudinal / u_scale)
    n_scale = math.sqrt(1 + longitudinal**2 + lateral**2)
    n = (-longitudinal / n_scale, -lateral / n_scale, 1 / n_scale)
    v = (
        n[1] * u[2] - n[2] * u[1],
        n[2] * u[0] - n[0] * u[2],
        n[0] * u[1] - n[1] * u[0],
    )
    centre_y = sign * (inner_half_m + outer_half_m) / 2
    centre_z = (z0 + z1) / 2 + math.tan(math.radians(side_pitch_deg)) * (
        outer_half_m - inner_half_m
    ) / 2
    top = ((x0 + x1) / 2, centre_y, centre_z)
    return {
        "size": (
            (x1 - x0) * u_scale,
            (outer_half_m - inner_half_m) / abs(v[1]),
            thickness,
        ),
        "position": tuple(top[i] - n[i] * thickness / 2 for i in range(3)),
        "rotation_xyzw": _quaternion_xyzw((u, v, n)),
    }


def funnel_side_geometry(sign, start, end, thickness=0.08):
    """Build one compound-pitch side plane that drains into the central channel."""
    return _angled_side_plane_geometry(
        sign,
        start,
        end,
        inner_half_m=FUNNEL_CHANNEL_WIDTH_M / 2,
        outer_half_m=FUNNEL_OUTER_WIDTH_M / 2,
        side_pitch_deg=FUNNEL_SIDE_PITCH_DEG,
        thickness=thickness,
    )


def cheek_side_geometry(sign, start, end, thickness=0.14):
    """Build one 38-deg industrial wear-plate side cheek nested inside bunker walls."""
    geom = _angled_side_plane_geometry(
        sign,
        start,
        end,
        inner_half_m=CHEEK_CHANNEL_WIDTH_M / 2,
        outer_half_m=CHEEK_OUTER_WIDTH_M / 2 + 0.03,
        side_pitch_deg=CHEEK_SIDE_PITCH_DEG,
        thickness=thickness,
    )
    # Slight longitudinal overlap closes the tiny visual seam across the 4/14/24 deg knees.
    sx, sy, sz = geom["size"]
    geom["size"] = (sx + 0.06, sy, sz)
    return geom


def cheek_segments():
    """Return the three longitudinal (start, end) cheek spans from x=6.22 to back wall."""
    _, seg_deck, seg_trans, seg_feed = STEEPER_SURFACE_SEGMENTS
    (x0, z0), (x1, z1) = seg_deck
    z_start = z0 + (z1 - z0) * (CHEEK_START_X_M - x0) / (x1 - x0)
    return (((CHEEK_START_X_M, z_start), (x1, z1)), seg_trans, seg_feed)


def particle_positions(*, steeper=False, funnel=False, side_cheeks=False):
    """Reset once to 96 central apron particles and 64 higher on the feeder."""
    eff_steeper = steeper or side_cheeks
    positions = []
    for rows in (
        tuple(6.40 + 0.26 * i for i in range(6)),
        tuple(8.62 + 0.51 * i for i in range(4)),
    ):
        for level in range(2):
            for row in rows:
                x = row + 0.07 * level
                # Clear the uphill corner of the 25 cm nominal envelope.
                z = (
                    support_height(
                        x + PARTICLE_SIDE_M / 2,
                        steeper=eff_steeper,
                        funnel=funnel,
                        side_cheeks=side_cheeks,
                    )
                    + PARTICLE_SIDE_M * (0.5 + level)
                    + 0.012
                )
                for column in range(8):
                    y = (column - 3.5) * (0.46 if funnel else 0.27) + (
                        0.04 if funnel else 0.06
                    ) * level
                    if funnel:
                        z = (
                            support_height(x + PARTICLE_SIDE_M / 2, y, funnel=True)
                            + PARTICLE_SIDE_M * (0.5 + level)
                            + 0.012
                        )
                    positions.append((x, y, z))
    if len(positions) != PARTICLE_COUNT:
        raise ValueError("Transfer apron reset must preserve the 160-particle inventory.")
    return tuple(positions)
