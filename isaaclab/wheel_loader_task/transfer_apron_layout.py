"""Shared collision geometry and reset poses for the multi-trip pickup apron."""

import math
from functools import partial

from .granular_multicycle_layout import PARTICLE_COUNT, PARTICLE_SIDE_M


PROFILE = "wheel_loader_transfer_apron_v1"
STEEPER_PROFILE = "wheel_loader_transfer_apron_steeper_v1"
GRAVITY_FUNNEL_PROFILE = "wheel_loader_gravity_funnel_apron_v1"
WORKING_WIDTH_M = 3.80
MOUTH_WIDTH_M = 4.30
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


def working_width(*, funnel=False):
    return FUNNEL_OUTER_WIDTH_M if funnel else WORKING_WIDTH_M


def support_height(x, y=0.0, *, steeper=False, funnel=False):
    """Return the height of the same top faces authored into the scene."""
    if abs(y) <= working_width(funnel=funnel) / 2:
        for (x0, z0), (x1, z1) in surface_segments(steeper, funnel):
            if x0 <= x <= x1:
                z = z0 + (z1 - z0) * (x - x0) / (x1 - x0)
                if funnel:
                    lateral = max(0.0, abs(y) - FUNNEL_CHANNEL_WIDTH_M / 2)
                    z += math.tan(math.radians(FUNNEL_SIDE_PITCH_DEG)) * lateral
                return z
    return 0.0


def support_for(cfg):
    return partial(support_height, steeper=getattr(cfg, "steeper_transfer_apron", False),
        funnel=getattr(cfg, "gravity_funnel_apron", False))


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


def curb_geometry(sign, *, funnel=False):
    """Open the working corridor over a 0.90 m approach."""
    start_x, end_x = 5.80, 6.70
    mouth = FUNNEL_MOUTH_WIDTH_M if funnel else MOUTH_WIDTH_M
    width = working_width(funnel=funnel)
    start_y = sign * (mouth + WALL_THICKNESS_M) / 2
    end_y = sign * (width + WALL_THICKNESS_M) / 2
    yaw = math.atan2(end_y - start_y, end_x - start_x)
    return {
        "size": (math.hypot(end_x - start_x, end_y - start_y), WALL_THICKNESS_M, 0.38),
        "position": ((start_x + end_x) / 2, (start_y + end_y) / 2, 0.19),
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


def funnel_side_geometry(sign, start, end, thickness=0.08):
    """Build one compound-pitch side plane that drains into the central channel."""
    x0, z0 = start
    x1, z1 = end
    inner = FUNNEL_CHANNEL_WIDTH_M / 2
    outer = FUNNEL_OUTER_WIDTH_M / 2
    longitudinal = (z1 - z0) / (x1 - x0)
    lateral = sign * math.tan(math.radians(FUNNEL_SIDE_PITCH_DEG))
    u_scale = math.sqrt(1 + longitudinal**2)
    u = (1 / u_scale, 0.0, longitudinal / u_scale)
    n_scale = math.sqrt(1 + longitudinal**2 + lateral**2)
    n = (-longitudinal / n_scale, -lateral / n_scale, 1 / n_scale)
    v = (n[1] * u[2] - n[2] * u[1], n[2] * u[0] - n[0] * u[2],
        n[0] * u[1] - n[1] * u[0])
    centre_y = sign * (inner + outer) / 2
    centre_z = (z0 + z1) / 2 + math.tan(math.radians(FUNNEL_SIDE_PITCH_DEG)) * (outer - inner) / 2
    top = ((x0 + x1) / 2, centre_y, centre_z)
    return {
        "size": ((x1 - x0) * u_scale, (outer - inner) / abs(v[1]), thickness),
        "position": tuple(top[i] - n[i] * thickness / 2 for i in range(3)),
        "rotation_xyzw": _quaternion_xyzw((u, v, n)),
    }


def particle_positions(*, steeper=False, funnel=False):
    """Reset once to 96 central apron particles and 64 higher on the feeder."""
    positions = []
    for rows in (
        tuple(6.40 + 0.26 * i for i in range(6)),
        tuple(8.62 + 0.51 * i for i in range(4)),
    ):
        for level in range(2):
            for row in rows:
                x = row + 0.07 * level
                # Clear the uphill corner of the 25 cm nominal envelope.
                z = support_height(x + PARTICLE_SIDE_M / 2, steeper=steeper, funnel=funnel) + PARTICLE_SIDE_M * (0.5 + level) + .012
                for column in range(8):
                    y = ((column - 3.5) * (0.46 if funnel else 0.27)
                        + (0.04 if funnel else 0.06) * level)
                    if funnel:
                        z = support_height(x + PARTICLE_SIDE_M / 2, y, funnel=True) + PARTICLE_SIDE_M * (0.5 + level) + .012
                    positions.append((x, y, z))
    if len(positions) != PARTICLE_COUNT:
        raise ValueError("Transfer apron reset must preserve the 160-particle inventory.")
    return tuple(positions)
