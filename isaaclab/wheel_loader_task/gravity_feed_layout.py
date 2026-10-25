"""Pure-Python geometry contract for the gravity-fed loading bay.

The module deliberately has no Isaac Lab imports so the scene geometry can be
checked by the CPU-only test suite before launching the simulator.
"""

from __future__ import annotations

import math


GRAVITY_FEED_SCHEMA = "wheel_loader_gravity_feed_layout_v2"

# The loader approaches from -X.  The rear ramp rises toward +X so loose
# payloads settle toward the shallow pickup pocket in front of the ramp.
FEED_RAMP_CENTER = (9.35, 0.0, 0.355)
FEED_RAMP_PITCH_RAD = math.radians(10.5)
FEED_RAMP_SIZE = (3.20, 2.50, 0.10)

PICKUP_FLOOR_CENTER = (7.125, 0.0, 0.04)
PICKUP_FLOOR_SIZE = (1.25, 2.50, 0.08)
FRONT_LIP_CENTER = (6.49, 0.0, 0.05)
# Only 2 cm stands proud of the pickup floor.  This slows loose blocks without
# presenting a hard vertical obstacle to the bucket cutting edge.
FRONT_LIP_SIZE = (0.10, 2.50, 0.10)

PICKUP_ZONE_X_RANGE = (6.53, 8.05)
FEED_ZONE_X_RANGE = (8.05, 10.95)
CHANNEL_ABS_Y_MAX = 1.20

SIDE_WALL_CENTER_X = 9.35
SIDE_WALL_CENTER_ABS_Y = 1.31
SIDE_WALL_CENTER_Z = 0.55
SIDE_WALL_SIZE = (3.45, 0.14, 0.90)
POCKET_CURB_CENTER_X = 7.20
POCKET_CURB_CENTER_ABS_Y = 1.31
POCKET_CURB_CENTER_Z = 0.18
POCKET_CURB_SIZE = (1.75, 0.14, 0.36)
BACK_WALL_CENTER = (11.01, 0.0, 0.68)
BACK_WALL_SIZE = (0.14, 2.76, 1.36)

CUBE_SIDE_M = 0.50
CUBE_MASS_KG = 28.0
CUBE_COUNT = 20


def ramp_top_z(x_position: float) -> float:
    """Return the support-plane height at a world X coordinate."""
    return (
        FEED_RAMP_CENTER[2]
        + (x_position - FEED_RAMP_CENTER[0]) * math.sin(FEED_RAMP_PITCH_RAD)
        + 0.5 * FEED_RAMP_SIZE[2] * math.cos(FEED_RAMP_PITCH_RAD)
    )


# Five rows of four separated blocks make the direction of gravity feed
# visually legible.  The 3 cm clearance avoids initial penetration while
# keeping settling time short.
GRAVITY_FEED_CUBE_POSITIONS = tuple(
    (
        x_position,
        y_position,
        ramp_top_z(x_position) + 0.5 * 0.47 + 0.03,
    )
    for x_position in (8.12, 8.70, 9.28, 9.86, 10.44)
    for y_position in (-0.78, -0.26, 0.26, 0.78)
)


def validate_layout() -> None:
    """Raise when the versioned feeder dimensions are internally inconsistent."""
    if len(GRAVITY_FEED_CUBE_POSITIONS) != CUBE_COUNT:
        raise ValueError("Gravity feeder must contain exactly 20 payload cubes.")
    ramp_front_x = FEED_RAMP_CENTER[0] - 0.5 * FEED_RAMP_SIZE[0]
    ramp_rear_x = FEED_RAMP_CENTER[0] + 0.5 * FEED_RAMP_SIZE[0]
    floor_rear_x = PICKUP_FLOOR_CENTER[0] + 0.5 * PICKUP_FLOOR_SIZE[0]
    if abs(ramp_front_x - floor_rear_x) > 0.03:
        raise ValueError("Pickup floor and feed ramp do not meet continuously.")
    if ramp_top_z(ramp_rear_x) <= ramp_top_z(ramp_front_x) + 0.40:
        raise ValueError("Feed ramp does not provide enough gravitational head.")
    if not all(
        FEED_ZONE_X_RANGE[0] <= position[0] <= FEED_ZONE_X_RANGE[1]
        and abs(position[1]) <= CHANNEL_ABS_Y_MAX
        for position in GRAVITY_FEED_CUBE_POSITIONS
    ):
        raise ValueError("A payload spawn lies outside the feeder channel.")


validate_layout()


__all__ = [
    "BACK_WALL_CENTER",
    "BACK_WALL_SIZE",
    "CHANNEL_ABS_Y_MAX",
    "CUBE_COUNT",
    "CUBE_MASS_KG",
    "CUBE_SIDE_M",
    "FEED_RAMP_CENTER",
    "FEED_RAMP_PITCH_RAD",
    "FEED_RAMP_SIZE",
    "FEED_ZONE_X_RANGE",
    "FRONT_LIP_CENTER",
    "FRONT_LIP_SIZE",
    "GRAVITY_FEED_CUBE_POSITIONS",
    "GRAVITY_FEED_SCHEMA",
    "PICKUP_FLOOR_CENTER",
    "PICKUP_FLOOR_SIZE",
    "PICKUP_ZONE_X_RANGE",
    "POCKET_CURB_CENTER_ABS_Y",
    "POCKET_CURB_CENTER_X",
    "POCKET_CURB_CENTER_Z",
    "POCKET_CURB_SIZE",
    "SIDE_WALL_CENTER_ABS_Y",
    "SIDE_WALL_CENTER_X",
    "SIDE_WALL_CENTER_Z",
    "SIDE_WALL_SIZE",
    "ramp_top_z",
    "validate_layout",
]
