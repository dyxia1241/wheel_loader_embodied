"""Pure-Python geometry contract for the V4 receiving hopper."""

from __future__ import annotations


HOPPER_SCHEMA = "wheel_loader_fixed_hopper_layout_v4"
HOPPER_GEOMETRY_CANARY_SCHEMA = "wheel_loader_hopper_geometry_canary_v1"

# The loader scoops while facing +X, reverses clear of the feeder, and then
# follows one right-hand V turn toward this fixed hopper in the -Y yard lane.
# Its position follows the loader's physical turning radius: the bucket reaches
# the receiver while both chassis halves remain outside the exclusion zone.
HOPPER_CENTER_XY = (7.80, -12.00)
HOPPER_FLOOR_CENTER = (7.80, -12.00, 0.10)
HOPPER_FLOOR_SIZE = (5.00, 3.40, 0.20)
HOPPER_WALL_HEIGHT = 0.90
HOPPER_WALL_THICKNESS = 0.16
HOPPER_WALL_CENTER_Z = 0.20 + 0.5 * HOPPER_WALL_HEIGHT

HOPPER_OUTER_X_RANGE = (5.30, 10.30)
HOPPER_OUTER_Y_RANGE = (-13.70, -10.30)
HOPPER_INTERIOR_X_RANGE = (5.48, 10.12)
HOPPER_INTERIOR_Y_RANGE = (-13.52, -10.48)
HOPPER_INTERIOR_Z_RANGE = (0.20, 1.75)

# The base remains roughly one bucket reach away while the payload crosses the
# near wall.  This is not a collision body; it is a task-level safety target.
HOPPER_APPROACH_STANDOFF_M = 6.40
HOPPER_CHASSIS_CLEARANCE_M = 0.30
HOPPER_STOP_LINE_Y = HOPPER_CENTER_XY[1] + HOPPER_APPROACH_STANDOFF_M
HOPPER_MARKER_CENTER_Y = 0.5 * (HOPPER_STOP_LINE_Y + HOPPER_OUTER_Y_RANGE[1])
HOPPER_MARKER_LENGTH_Y = HOPPER_STOP_LINE_Y - HOPPER_OUTER_Y_RANGE[1]
HOPPER_LEFT_MARKER_X = HOPPER_OUTER_X_RANGE[0] - 0.45
HOPPER_RIGHT_MARKER_X = HOPPER_OUTER_X_RANGE[1] + 0.45

HOPPER_OFFSET_X_RANGE_M = (-0.30, 0.30)
HOPPER_OFFSET_Y_RANGE_M = (-0.25, 0.25)


def hopper_layout_with_offset(
    offset_xy: tuple[float, float] = (0.0, 0.0),
) -> dict[str, tuple[float, ...] | float]:
    """Return task-space hopper boundaries after one rigid XY translation."""
    offset_x, offset_y = (float(value) for value in offset_xy)
    if not HOPPER_OFFSET_X_RANGE_M[0] <= offset_x <= HOPPER_OFFSET_X_RANGE_M[1]:
        raise ValueError("Hopper X offset lies outside the geometry-canary envelope.")
    if not HOPPER_OFFSET_Y_RANGE_M[0] <= offset_y <= HOPPER_OFFSET_Y_RANGE_M[1]:
        raise ValueError("Hopper Y offset lies outside the geometry-canary envelope.")

    layout: dict[str, tuple[float, ...] | float] = {
        "offset_xy": (offset_x, offset_y),
        "center_xy": (
            HOPPER_CENTER_XY[0] + offset_x,
            HOPPER_CENTER_XY[1] + offset_y,
        ),
        "outer_x_range": tuple(value + offset_x for value in HOPPER_OUTER_X_RANGE),
        "outer_y_range": tuple(value + offset_y for value in HOPPER_OUTER_Y_RANGE),
        "interior_x_range": tuple(
            value + offset_x for value in HOPPER_INTERIOR_X_RANGE
        ),
        "interior_y_range": tuple(
            value + offset_y for value in HOPPER_INTERIOR_Y_RANGE
        ),
        "interior_z_range": HOPPER_INTERIOR_Z_RANGE,
        "stop_line_y": HOPPER_STOP_LINE_Y + offset_y,
    }
    outer_y_range = layout["outer_y_range"]
    if not isinstance(outer_y_range, tuple):
        raise TypeError("Shifted hopper outer Y range must be a tuple.")
    if outer_y_range[1] > -7.0:
        raise ValueError("Shifted hopper intrudes into the loading lane.")
    if float(layout["stop_line_y"]) >= -gravity_feed_lane_clearance_m():
        raise ValueError("Shifted hopper stop line intrudes into the loading lane.")
    return layout


def validate_hopper_layout() -> None:
    """Raise when the receiver geometry or task volume is inconsistent."""
    floor_min_x = HOPPER_FLOOR_CENTER[0] - 0.5 * HOPPER_FLOOR_SIZE[0]
    floor_max_x = HOPPER_FLOOR_CENTER[0] + 0.5 * HOPPER_FLOOR_SIZE[0]
    floor_min_y = HOPPER_FLOOR_CENTER[1] - 0.5 * HOPPER_FLOOR_SIZE[1]
    floor_max_y = HOPPER_FLOOR_CENTER[1] + 0.5 * HOPPER_FLOOR_SIZE[1]
    if (floor_min_x, floor_max_x) != HOPPER_OUTER_X_RANGE:
        raise ValueError("Hopper outer X bounds must match the floor footprint.")
    if (floor_min_y, floor_max_y) != HOPPER_OUTER_Y_RANGE:
        raise ValueError("Hopper outer Y bounds must match the floor footprint.")
    if not (
        HOPPER_OUTER_X_RANGE[0] < HOPPER_INTERIOR_X_RANGE[0]
        < HOPPER_INTERIOR_X_RANGE[1] < HOPPER_OUTER_X_RANGE[1]
    ):
        raise ValueError("Hopper interior X bounds must lie inside the walls.")
    if not (
        HOPPER_OUTER_Y_RANGE[0] < HOPPER_INTERIOR_Y_RANGE[0]
        < HOPPER_INTERIOR_Y_RANGE[1] < HOPPER_OUTER_Y_RANGE[1]
    ):
        raise ValueError("Hopper interior Y bounds must lie inside the walls.")
    if HOPPER_OUTER_Y_RANGE[1] > -7.0:
        raise ValueError("Hopper must remain separated from the loading lane.")
    if HOPPER_STOP_LINE_Y >= -gravity_feed_lane_clearance_m():
        raise ValueError("Hopper stop line must remain outside the loading lane.")
    hopper_layout_with_offset((0.0, 0.0))


def gravity_feed_lane_clearance_m() -> float:
    """Return the minimum side-lane offset reserved for V-turn clearance."""
    return 4.0


validate_hopper_layout()


__all__ = [
    "HOPPER_APPROACH_STANDOFF_M",
    "HOPPER_CENTER_XY",
    "HOPPER_CHASSIS_CLEARANCE_M",
    "HOPPER_FLOOR_CENTER",
    "HOPPER_FLOOR_SIZE",
    "HOPPER_GEOMETRY_CANARY_SCHEMA",
    "HOPPER_INTERIOR_X_RANGE",
    "HOPPER_INTERIOR_Y_RANGE",
    "HOPPER_INTERIOR_Z_RANGE",
    "HOPPER_LEFT_MARKER_X",
    "HOPPER_MARKER_CENTER_Y",
    "HOPPER_MARKER_LENGTH_Y",
    "HOPPER_OUTER_X_RANGE",
    "HOPPER_OUTER_Y_RANGE",
    "HOPPER_OFFSET_X_RANGE_M",
    "HOPPER_OFFSET_Y_RANGE_M",
    "HOPPER_RIGHT_MARKER_X",
    "HOPPER_SCHEMA",
    "HOPPER_STOP_LINE_Y",
    "HOPPER_WALL_CENTER_Z",
    "HOPPER_WALL_HEIGHT",
    "HOPPER_WALL_THICKNESS",
    "hopper_layout_with_offset",
    "validate_hopper_layout",
]
