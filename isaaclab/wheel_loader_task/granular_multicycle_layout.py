"""Pure-Python geometry contract for the V5 granular multi-cycle task.

This module intentionally has no Isaac Lab imports so the particle inventory,
mass/volume preservation, and compact receiver geometry can be verified before
launching the simulator.
"""

from __future__ import annotations

import math


GRANULAR_MULTICYCLE_SCHEMA = "wheel_loader_granular_multicycle_layout_v2"

# V4 reference inventory.  V5 halves the nominal side length and therefore
# uses eight times as many particles while preserving total solid volume and
# total payload mass.
REFERENCE_PARTICLE_SIDE_M = 0.50
REFERENCE_PARTICLE_COUNT = 20
REFERENCE_PARTICLE_MASS_KG = 28.0
REFERENCE_TOTAL_VOLUME_M3 = (
    REFERENCE_PARTICLE_COUNT * REFERENCE_PARTICLE_SIDE_M**3
)
REFERENCE_TOTAL_MASS_KG = REFERENCE_PARTICLE_COUNT * REFERENCE_PARTICLE_MASS_KG

PARTICLE_SIDE_M = 0.25
PARTICLE_COUNT = 160
PARTICLE_MASS_KG = REFERENCE_TOTAL_MASS_KG / PARTICLE_COUNT
PARTICLE_TOTAL_VOLUME_M3 = PARTICLE_COUNT * PARTICLE_SIDE_M**3
PARTICLE_TOTAL_MASS_KG = PARTICLE_COUNT * PARTICLE_MASS_KG

# The research bucket must clear a swath wider than the tire envelope.  The
# original 1.80 m bucket sat inside the 2.50 m tire envelope, so loose material
# was guaranteed to enter the front-wheel paths after penetration.  V2 keeps a
# 10 cm overhang on each side and places all retaining hardware outside both
# the bucket and tire envelopes.
WHEEL_TRACK_M = 2.20
WHEEL_WIDTH_M = 0.30
WHEEL_OUTER_HALF_WIDTH_M = 0.5 * (WHEEL_TRACK_M + WHEEL_WIDTH_M)
RESEARCH_BUCKET_WIDTH_M = 2.80
RESEARCH_BUCKET_HALF_WIDTH_M = 0.5 * RESEARCH_BUCKET_WIDTH_M
BUCKET_TIRE_OVERHANG_M = RESEARCH_BUCKET_HALF_WIDTH_M - WHEEL_OUTER_HALF_WIDTH_M
SOURCE_HARDWARE_CLEARANCE_M = 0.35

# A shallow loading apron rises away from the loader.  The cutting plate can
# follow its surface under a depleted pile while gravity still returns loose
# material to the low front edge.  The 18-degree feeder meets the apron rear
# edge continuously.
PICKUP_APRON_CENTER = (7.125, 0.0, 0.0728202474)
PICKUP_APRON_PITCH_RAD = math.radians(8.5)
PICKUP_APRON_SIZE = (1.25, 3.50, 0.08)
# The sloped apron feeds a short, level recovery pocket.  Its front wear strip
# is flush with the pocket floor, leaving the bucket entry fully open.  The
# higher-friction apron provides longitudinal retention, while short curb
# extensions close the two front corners.
PICKUP_RECOVERY_FLOOR_CENTER = (6.34, 0.0, 0.0075)
PICKUP_RECOVERY_FLOOR_SIZE = (0.32, 3.50, 0.015)
PICKUP_APRON_FRONT_LIP_CENTER = (6.13, 0.0, 0.0075)
PICKUP_APRON_FRONT_LIP_SIZE = (0.10, 3.50, 0.015)
PICKUP_RECOVERY_CURB_CENTER_X = 6.31
PICKUP_RECOVERY_CURB_CENTER_ABS_Y = 1.82
PICKUP_RECOVERY_CURB_CENTER_Z = 0.18
PICKUP_RECOVERY_CURB_SIZE = (0.46, 0.14, 0.36)


def flared_pocket_curb_layout() -> dict:
    """Open the two front corners while joining the unchanged apron walls."""
    front_x = PICKUP_RECOVERY_CURB_CENTER_X - PICKUP_RECOVERY_CURB_SIZE[0] / 2
    rear_x = PICKUP_RECOVERY_CURB_CENTER_X + PICKUP_RECOVERY_CURB_SIZE[0] / 2
    front_y, rear_y = 2.20, PICKUP_RECOVERY_CURB_CENTER_ABS_Y
    length = math.hypot(rear_x - front_x, rear_y - front_y)
    sides = {}
    for name, sign in (("left_pocket_curb", 1), ("right_pocket_curb", -1)):
        yaw = math.atan2(sign * (rear_y - front_y), rear_x - front_x)
        sides[name] = {"size": (length, PICKUP_RECOVERY_CURB_SIZE[1], PICKUP_RECOVERY_CURB_SIZE[2]),
            "position": ((front_x + rear_x) / 2, sign * (front_y + rear_y) / 2, PICKUP_RECOVERY_CURB_CENTER_Z),
            "rotation_wxyz": (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))}
    return {"schema": "wheel_loader_flared_entry_v1", "front_x_m": front_x, "rear_x_m": rear_x,
        "front_centreline_half_width_m": front_y, "rear_centreline_half_width_m": rear_y, "sides": sides}

FEED_RAMP_CENTER = (9.35, 0.0, 0.6516361291)
FEED_RAMP_PITCH_RAD = math.radians(18.0)
FEED_RAMP_SIZE = (3.20, 3.50, 0.10)
FEED_SIDE_WALL_CENTER_X = 9.35
FEED_SIDE_WALL_CENTER_ABS_Y = 1.82
FEED_SIDE_WALL_CENTER_Z = 0.66
FEED_SIDE_WALL_SIZE = (3.45, 0.14, 1.12)
APRON_SIDE_WALL_CENTER_X = 7.08
APRON_SIDE_WALL_CENTER_ABS_Y = 1.82
APRON_SIDE_WALL_CENTER_Z = 0.28
APRON_SIDE_WALL_SIZE = (1.08, 0.14, 0.48)
FEED_BACK_WALL_CENTER = (11.01, 0.0, 0.76)
FEED_BACK_WALL_SIZE = (0.14, 3.78, 1.52)
# Experimental raised pickup deck. The feeder itself is left in place.
RAISED_PICKUP_FRONT_X = 5.65
RAISED_PICKUP_DECK_START_X = 6.64
RAISED_PICKUP_DECK_END_X = 7.817
RAISED_PICKUP_DECK_Z = 0.205
PICKUP_PILE_X_RANGE = (6.54, 8.05)
FEEDER_SPAWN_X_RANGE = (8.05, 10.95)
CHANNEL_ABS_Y_MAX = 1.60
PARTICLE_SPACING_M = 0.27
PARTICLE_ROWS_X = 4
PARTICLE_COLUMNS_Y = 8
PARTICLE_LAYERS = 5
PICKUP_BANK_LAYERS = 3
FEEDER_RESERVE_LAYERS = PARTICLE_LAYERS - PICKUP_BANK_LAYERS


def pickup_apron_top_z(x_position: float) -> float:
    """Return the support height of the sloped low-pile loading apron."""

    return (
        PICKUP_APRON_CENTER[2]
        + (x_position - PICKUP_APRON_CENTER[0])
        * math.sin(PICKUP_APRON_PITCH_RAD)
        + 0.5 * PICKUP_APRON_SIZE[2] * math.cos(PICKUP_APRON_PITCH_RAD)
    )


def ramp_top_z(x_position: float) -> float:
    """Return the feeder support height at one world X coordinate."""

    return (
        FEED_RAMP_CENTER[2]
        + (x_position - FEED_RAMP_CENTER[0]) * math.sin(FEED_RAMP_PITCH_RAD)
        + 0.5 * FEED_RAMP_SIZE[2] * math.cos(FEED_RAMP_PITCH_RAD)
    )


def _particle_positions() -> tuple[tuple[float, float, float], ...]:
    x0 = 6.68
    y0 = -0.945
    positions: list[tuple[float, float, float]] = []
    for layer in range(PARTICLE_LAYERS):
        for row in range(PARTICLE_ROWS_X):
            if layer < PICKUP_BANK_LAYERS:
                x_position = x0 + row * PARTICLE_SPACING_M
            else:
                x_position = 8.18 + row * 0.42
            for column in range(PARTICLE_COLUMNS_Y):
                y_position = y0 + column * PARTICLE_SPACING_M
                # Interleave odd layers without letting them leave the pocket.
                if layer % 2 == 1:
                    x_position_layer = x_position + 0.5 * PARTICLE_SPACING_M
                    y_position_layer = y_position + 0.5 * PARTICLE_SPACING_M
                else:
                    x_position_layer = x_position
                    y_position_layer = y_position
                if layer < PICKUP_BANK_LAYERS:
                    z_position = (
                        pickup_apron_top_z(x_position_layer)
                        + 0.5 * PARTICLE_SIDE_M
                        + layer * (PARTICLE_SIDE_M + 0.015)
                        + 0.015
                    )
                else:
                    z_position = (
                        ramp_top_z(x_position_layer)
                        + 0.5 * PARTICLE_SIDE_M
                        + (layer - PICKUP_BANK_LAYERS)
                        * (PARTICLE_SIDE_M + 0.015)
                        + 0.03
                    )
                positions.append((x_position_layer, y_position_layer, z_position))
    return tuple(positions)


GRANULAR_PARTICLE_POSITIONS = _particle_positions()
GRANULAR_PARTICLE_LEVELS = tuple(
    layer
    for layer in range(PARTICLE_LAYERS)
    for _ in range(PARTICLE_ROWS_X * PARTICLE_COLUMNS_Y)
)

# A low nearby receiver keeps unloading auxiliary to the scoop study.  It is
# far enough from the widened source hardware to leave a 3.3 m clean transfer
# lane, but cuts the source-to-receiver distance by roughly 45% from V4.
COMPACT_HOPPER_CENTER_XY = (7.80, -7.20)
COMPACT_HOPPER_FLOOR_CENTER = (*COMPACT_HOPPER_CENTER_XY, 0.10)
COMPACT_HOPPER_FLOOR_SIZE = (4.60, 3.00, 0.20)
COMPACT_HOPPER_WALL_HEIGHT = 0.75
COMPACT_HOPPER_WALL_THICKNESS = 0.16
COMPACT_HOPPER_WALL_CENTER_Z = 0.20 + 0.5 * COMPACT_HOPPER_WALL_HEIGHT
COMPACT_HOPPER_OUTER_X_RANGE = (5.50, 10.10)
COMPACT_HOPPER_OUTER_Y_RANGE = (-8.70, -5.70)
COMPACT_HOPPER_INTERIOR_X_RANGE = (5.68, 9.92)
COMPACT_HOPPER_INTERIOR_Y_RANGE = (-8.52, -5.88)
COMPACT_HOPPER_INTERIOR_Z_RANGE = (0.20, 1.60)
COMPACT_HOPPER_APPROACH_STANDOFF_M = 4.40
COMPACT_HOPPER_STOP_LINE_Y = (
    COMPACT_HOPPER_CENTER_XY[1] + COMPACT_HOPPER_APPROACH_STANDOFF_M
)
COMPACT_HOPPER_CHASSIS_CLEARANCE_M = 0.30

SOURCE_PICKUP_CENTER_XY = (7.125, 0.0)
SOURCE_TO_COMPACT_HOPPER_M = math.dist(
    SOURCE_PICKUP_CENTER_XY, COMPACT_HOPPER_CENTER_XY
)
SOURCE_TO_V4_HOPPER_M = math.dist(SOURCE_PICKUP_CENTER_XY, (7.80, -12.00))


def compact_hopper_layout() -> dict[str, tuple[float, ...] | float]:
    """Return the immutable task-space bounds for the compact receiver."""

    return {
        "center_xy": COMPACT_HOPPER_CENTER_XY,
        "outer_x_range": COMPACT_HOPPER_OUTER_X_RANGE,
        "outer_y_range": COMPACT_HOPPER_OUTER_Y_RANGE,
        "interior_x_range": COMPACT_HOPPER_INTERIOR_X_RANGE,
        "interior_y_range": COMPACT_HOPPER_INTERIOR_Y_RANGE,
        "interior_z_range": COMPACT_HOPPER_INTERIOR_Z_RANGE,
        "stop_line_y": COMPACT_HOPPER_STOP_LINE_Y,
    }


def validate_granular_multicycle_layout() -> None:
    """Raise when particle conservation or compact geometry drifts."""

    if len(GRANULAR_PARTICLE_POSITIONS) != PARTICLE_COUNT:
        raise ValueError("V5 granular layout must contain exactly 160 particles.")
    if len(set(GRANULAR_PARTICLE_POSITIONS)) != PARTICLE_COUNT:
        raise ValueError("V5 granular particle positions must be unique.")
    if not math.isclose(PARTICLE_TOTAL_VOLUME_M3, REFERENCE_TOTAL_VOLUME_M3):
        raise ValueError("V5 granular solid volume no longer matches V4.")
    if not math.isclose(PARTICLE_TOTAL_MASS_KG, REFERENCE_TOTAL_MASS_KG):
        raise ValueError("V5 granular total mass no longer matches V4.")
    pickup_positions = GRANULAR_PARTICLE_POSITIONS[
        : PICKUP_BANK_LAYERS * PARTICLE_ROWS_X * PARTICLE_COLUMNS_Y
    ]
    feeder_positions = GRANULAR_PARTICLE_POSITIONS[len(pickup_positions) :]
    if not all(
        PICKUP_PILE_X_RANGE[0] <= position[0] <= PICKUP_PILE_X_RANGE[1]
        and abs(position[1]) <= CHANNEL_ABS_Y_MAX
        for position in pickup_positions
    ):
        raise ValueError("A V5 bank particle lies outside the pickup pocket.")
    if not all(
        FEEDER_SPAWN_X_RANGE[0] <= position[0] <= FEEDER_SPAWN_X_RANGE[1]
        and abs(position[1]) <= CHANNEL_ABS_Y_MAX
        for position in feeder_positions
    ):
        raise ValueError("A V5 reserve particle lies outside the feeder ramp.")
    ramp_front_x = FEED_RAMP_CENTER[0] - 0.5 * FEED_RAMP_SIZE[0]
    ramp_rear_x = FEED_RAMP_CENTER[0] + 0.5 * FEED_RAMP_SIZE[0]
    apron_front_x = PICKUP_APRON_CENTER[0] - 0.5 * PICKUP_APRON_SIZE[0]
    apron_rear_x = PICKUP_APRON_CENTER[0] + 0.5 * PICKUP_APRON_SIZE[0]
    recovery_front_x = (
        PICKUP_RECOVERY_FLOOR_CENTER[0] - 0.5 * PICKUP_RECOVERY_FLOOR_SIZE[0]
    )
    recovery_rear_x = (
        PICKUP_RECOVERY_FLOOR_CENTER[0] + 0.5 * PICKUP_RECOVERY_FLOOR_SIZE[0]
    )
    lip_rear_x = (
        PICKUP_APRON_FRONT_LIP_CENTER[0] + 0.5 * PICKUP_APRON_FRONT_LIP_SIZE[0]
    )
    if abs(ramp_front_x - apron_rear_x) > 0.03:
        raise ValueError("V5 feeder ramp no longer meets the pickup apron in X.")
    if abs(ramp_top_z(ramp_front_x) - pickup_apron_top_z(apron_rear_x)) > 0.02:
        raise ValueError("V5 feeder ramp no longer meets the pickup apron in Z.")
    if pickup_apron_top_z(apron_rear_x) - pickup_apron_top_z(apron_front_x) < 0.16:
        raise ValueError("V5 pickup apron is too flat to guide a depleted pile.")
    if abs(recovery_rear_x - apron_front_x) > 0.03:
        raise ValueError("V5 recovery pocket no longer meets the pickup apron.")
    if abs(recovery_front_x - lip_rear_x) > 0.03:
        raise ValueError("V5 recovery pocket no longer meets its front sill.")
    recovery_top_z = (
        PICKUP_RECOVERY_FLOOR_CENTER[2] + 0.5 * PICKUP_RECOVERY_FLOOR_SIZE[2]
    )
    lip_top_z = (
        PICKUP_APRON_FRONT_LIP_CENTER[2] + 0.5 * PICKUP_APRON_FRONT_LIP_SIZE[2]
    )
    if abs(lip_top_z - recovery_top_z) > 0.01:
        raise ValueError("V5 front wear strip must remain flush with the pocket.")
    if ramp_top_z(ramp_rear_x) - ramp_top_z(ramp_front_x) < 0.90:
        raise ValueError("V5 feeder ramp lacks gravitational head for fine material.")
    if BUCKET_TIRE_OVERHANG_M < 0.09:
        raise ValueError("Research bucket no longer clears the tire envelope.")
    curb_inner_edge = (
        PICKUP_RECOVERY_CURB_CENTER_ABS_Y
        - 0.5 * PICKUP_RECOVERY_CURB_SIZE[1]
    )
    if curb_inner_edge - RESEARCH_BUCKET_HALF_WIDTH_M < SOURCE_HARDWARE_CLEARANCE_M:
        raise ValueError("Source curbs no longer clear the research bucket.")
    particle_outer_y = max(
        abs(position[1]) + 0.5 * PARTICLE_SIDE_M
        for position in GRANULAR_PARTICLE_POSITIONS
    )
    if particle_outer_y > RESEARCH_BUCKET_HALF_WIDTH_M - 0.10:
        raise ValueError("Initial material bank is wider than the bucket capture swath.")
    if COMPACT_HOPPER_OUTER_Y_RANGE[1] >= -5.0:
        raise ValueError("Compact receiver no longer leaves a safe feeder gap.")
    if SOURCE_TO_COMPACT_HOPPER_M >= 0.65 * SOURCE_TO_V4_HOPPER_M:
        raise ValueError("Compact receiver does not shorten the V4 transfer enough.")
    floor_min_x = COMPACT_HOPPER_FLOOR_CENTER[0] - 0.5 * COMPACT_HOPPER_FLOOR_SIZE[0]
    floor_max_x = COMPACT_HOPPER_FLOOR_CENTER[0] + 0.5 * COMPACT_HOPPER_FLOOR_SIZE[0]
    floor_min_y = COMPACT_HOPPER_FLOOR_CENTER[1] - 0.5 * COMPACT_HOPPER_FLOOR_SIZE[1]
    floor_max_y = COMPACT_HOPPER_FLOOR_CENTER[1] + 0.5 * COMPACT_HOPPER_FLOOR_SIZE[1]
    if not all(
        math.isclose(observed, expected)
        for observed, expected in zip(
            (floor_min_x, floor_max_x), COMPACT_HOPPER_OUTER_X_RANGE, strict=True
        )
    ):
        raise ValueError("Compact hopper X bounds disagree with its floor.")
    if not all(
        math.isclose(observed, expected)
        for observed, expected in zip(
            (floor_min_y, floor_max_y), COMPACT_HOPPER_OUTER_Y_RANGE, strict=True
        )
    ):
        raise ValueError("Compact hopper Y bounds disagree with its floor.")


validate_granular_multicycle_layout()


__all__ = [
    "COMPACT_HOPPER_APPROACH_STANDOFF_M",
    "COMPACT_HOPPER_CENTER_XY",
    "COMPACT_HOPPER_CHASSIS_CLEARANCE_M",
    "COMPACT_HOPPER_FLOOR_CENTER",
    "COMPACT_HOPPER_FLOOR_SIZE",
    "COMPACT_HOPPER_INTERIOR_X_RANGE",
    "COMPACT_HOPPER_INTERIOR_Y_RANGE",
    "COMPACT_HOPPER_INTERIOR_Z_RANGE",
    "COMPACT_HOPPER_OUTER_X_RANGE",
    "COMPACT_HOPPER_OUTER_Y_RANGE",
    "COMPACT_HOPPER_STOP_LINE_Y",
    "COMPACT_HOPPER_WALL_CENTER_Z",
    "COMPACT_HOPPER_WALL_HEIGHT",
    "COMPACT_HOPPER_WALL_THICKNESS",
    "APRON_SIDE_WALL_CENTER_ABS_Y",
    "APRON_SIDE_WALL_CENTER_X",
    "APRON_SIDE_WALL_CENTER_Z",
    "APRON_SIDE_WALL_SIZE",
    "BUCKET_TIRE_OVERHANG_M",
    "CHANNEL_ABS_Y_MAX",
    "GRANULAR_MULTICYCLE_SCHEMA",
    "GRANULAR_PARTICLE_LEVELS",
    "GRANULAR_PARTICLE_POSITIONS",
    "FEEDER_RESERVE_LAYERS",
    "FEED_BACK_WALL_CENTER",
    "FEED_BACK_WALL_SIZE",
    "FEED_RAMP_CENTER",
    "FEED_RAMP_PITCH_RAD",
    "FEED_RAMP_SIZE",
    "FEED_SIDE_WALL_CENTER_ABS_Y",
    "FEED_SIDE_WALL_CENTER_X",
    "FEED_SIDE_WALL_CENTER_Z",
    "FEED_SIDE_WALL_SIZE",
    "FEEDER_SPAWN_X_RANGE",
    "PARTICLE_COUNT",
    "PARTICLE_COLUMNS_Y",
    "PARTICLE_LAYERS",
    "PARTICLE_MASS_KG",
    "PICKUP_BANK_LAYERS",
    "PARTICLE_ROWS_X",
    "PARTICLE_SIDE_M",
    "PARTICLE_TOTAL_MASS_KG",
    "PARTICLE_TOTAL_VOLUME_M3",
    "PICKUP_APRON_CENTER",
    "PICKUP_APRON_FRONT_LIP_CENTER",
    "PICKUP_APRON_FRONT_LIP_SIZE",
    "PICKUP_APRON_PITCH_RAD",
    "PICKUP_APRON_SIZE",
    "PICKUP_RECOVERY_CURB_CENTER_ABS_Y",
    "PICKUP_RECOVERY_CURB_CENTER_X",
    "PICKUP_RECOVERY_CURB_CENTER_Z",
    "PICKUP_RECOVERY_CURB_SIZE",
    "PICKUP_RECOVERY_FLOOR_CENTER",
    "PICKUP_RECOVERY_FLOOR_SIZE",
    "RESEARCH_BUCKET_HALF_WIDTH_M",
    "RESEARCH_BUCKET_WIDTH_M",
    "SOURCE_HARDWARE_CLEARANCE_M",
    "SOURCE_TO_COMPACT_HOPPER_M",
    "SOURCE_TO_V4_HOPPER_M",
    "WHEEL_OUTER_HALF_WIDTH_M",
    "WHEEL_TRACK_M",
    "WHEEL_WIDTH_M",
    "pickup_apron_top_z",
    "PICKUP_PILE_X_RANGE",
    "compact_hopper_layout",
    "validate_granular_multicycle_layout",
]
