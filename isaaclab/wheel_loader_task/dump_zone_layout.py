"""Pure-Python geometry contract for the minimal V3 unloading zone."""

from __future__ import annotations


DUMP_ZONE_SCHEMA = "wheel_loader_dump_zone_layout_v3"

# The zone sits behind the loading bay on the same straight travel line.  It is
# deliberately flush with the ground, so the loader can pass it on the way to
# the feeder without introducing a collision or requiring steering.
DUMP_PAD_CENTER = (3.90, 0.0, 0.0125)
DUMP_PAD_SIZE = (2.80, 3.20, 0.025)
DUMP_ZONE_X_RANGE = (2.50, 5.30)
DUMP_ZONE_ABS_Y_MAX = 1.50
DUMP_ZONE_MAX_Z = 0.90

BORDER_THICKNESS = 0.07
BORDER_HEIGHT = 0.014


def validate_dump_zone() -> None:
    """Raise when the unloading zone would overlap the gravity-feed source."""
    pad_min_x = DUMP_PAD_CENTER[0] - 0.5 * DUMP_PAD_SIZE[0]
    pad_max_x = DUMP_PAD_CENTER[0] + 0.5 * DUMP_PAD_SIZE[0]
    if abs(pad_min_x - DUMP_ZONE_X_RANGE[0]) > 1.0e-6:
        raise ValueError("Dump-zone lower X bound must match the visible pad.")
    if abs(pad_max_x - DUMP_ZONE_X_RANGE[1]) > 1.0e-6:
        raise ValueError("Dump-zone upper X bound must match the visible pad.")
    if DUMP_ZONE_ABS_Y_MAX >= 0.5 * DUMP_PAD_SIZE[1]:
        raise ValueError("Dump-zone Y bounds must remain inside the visible border.")
    if DUMP_ZONE_X_RANGE[1] >= 6.45:
        raise ValueError("Dump zone must remain separate from the pickup pocket.")


validate_dump_zone()


__all__ = [
    "BORDER_HEIGHT",
    "BORDER_THICKNESS",
    "DUMP_PAD_CENTER",
    "DUMP_PAD_SIZE",
    "DUMP_ZONE_ABS_Y_MAX",
    "DUMP_ZONE_MAX_Z",
    "DUMP_ZONE_SCHEMA",
    "DUMP_ZONE_X_RANGE",
    "validate_dump_zone",
]
