"""V4 yard scene with a fixed, colliding receiving hopper."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.utils import configclass

from .hopper_layout import (
    HOPPER_FLOOR_CENTER,
    HOPPER_FLOOR_SIZE,
    HOPPER_LEFT_MARKER_X,
    HOPPER_MARKER_CENTER_Y,
    HOPPER_MARKER_LENGTH_Y,
    HOPPER_RIGHT_MARKER_X,
    HOPPER_STOP_LINE_Y,
    HOPPER_WALL_CENTER_Z,
    HOPPER_WALL_HEIGHT,
    HOPPER_WALL_THICKNESS,
)
from .wheel_loader_gravity_feed_scene_cfg import (
    CONCRETE_MATERIAL,
    GravityFeedLoadingBaySceneCfg,
)


HOPPER_BLUE = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.025, 0.20, 0.52),
    metallic=0.18,
    roughness=0.62,
)
SAFETY_YELLOW = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.98, 0.70, 0.04),
    roughness=0.72,
)


def _colliding_hopper_part(
    name: str,
    size: tuple[float, float, float],
    position: tuple[float, float, float],
) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.CuboidCfg(
            size=size,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=CONCRETE_MATERIAL,
            visual_material=HOPPER_BLUE,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=position),
    )


def _visual_marker(
    name: str,
    size: tuple[float, float, float],
    position: tuple[float, float, float],
) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.CuboidCfg(
            size=size,
            visual_material=SAFETY_YELLOW,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=position),
    )


@configclass
class GravityFeedHopperSceneCfg(GravityFeedLoadingBaySceneCfg):
    """Gravity feeder plus one fixed low-sided industrial receiving hopper."""

    # Expand the visual work area for the side lane while retaining one global
    # physics ground plane from the V2 scene.
    work_pad = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/WorkPadVisual",
        spawn=sim_utils.CuboidCfg(
            size=(20.0, 24.0, 0.025),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.105, 0.115, 0.125),
                roughness=0.96,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(2.5, -3.0, 0.0125)),
    )

    hopper_floor = _colliding_hopper_part(
        "ReceivingHopperFloor",
        HOPPER_FLOOR_SIZE,
        HOPPER_FLOOR_CENTER,
    )
    hopper_left_wall = _colliding_hopper_part(
        "ReceivingHopperLeftWall",
        (
            HOPPER_WALL_THICKNESS,
            HOPPER_FLOOR_SIZE[1],
            HOPPER_WALL_HEIGHT,
        ),
        (
            HOPPER_FLOOR_CENTER[0] - 0.5 * HOPPER_FLOOR_SIZE[0]
            + 0.5 * HOPPER_WALL_THICKNESS,
            HOPPER_FLOOR_CENTER[1],
            HOPPER_WALL_CENTER_Z,
        ),
    )
    hopper_right_wall = _colliding_hopper_part(
        "ReceivingHopperRightWall",
        (
            HOPPER_WALL_THICKNESS,
            HOPPER_FLOOR_SIZE[1],
            HOPPER_WALL_HEIGHT,
        ),
        (
            HOPPER_FLOOR_CENTER[0] + 0.5 * HOPPER_FLOOR_SIZE[0]
            - 0.5 * HOPPER_WALL_THICKNESS,
            HOPPER_FLOOR_CENTER[1],
            HOPPER_WALL_CENTER_Z,
        ),
    )
    hopper_near_wall = _colliding_hopper_part(
        "ReceivingHopperNearWall",
        (
            HOPPER_FLOOR_SIZE[0],
            HOPPER_WALL_THICKNESS,
            HOPPER_WALL_HEIGHT,
        ),
        (
            HOPPER_FLOOR_CENTER[0],
            HOPPER_FLOOR_CENTER[1] + 0.5 * HOPPER_FLOOR_SIZE[1]
            - 0.5 * HOPPER_WALL_THICKNESS,
            HOPPER_WALL_CENTER_Z,
        ),
    )
    hopper_far_wall = _colliding_hopper_part(
        "ReceivingHopperFarWall",
        (
            HOPPER_FLOOR_SIZE[0],
            HOPPER_WALL_THICKNESS,
            HOPPER_WALL_HEIGHT,
        ),
        (
            HOPPER_FLOOR_CENTER[0],
            HOPPER_FLOOR_CENTER[1] - 0.5 * HOPPER_FLOOR_SIZE[1]
            + 0.5 * HOPPER_WALL_THICKNESS,
            HOPPER_WALL_CENTER_Z,
        ),
    )

    # Non-colliding approach markers communicate the receiver exclusion zone.
    hopper_stop_line = _visual_marker(
        "HopperStopLine",
        (HOPPER_FLOOR_SIZE[0] + 0.8, 0.09, 0.014),
        (HOPPER_FLOOR_CENTER[0], HOPPER_STOP_LINE_Y, 0.032),
    )
    hopper_left_marker = _visual_marker(
        "HopperLeftMarker",
        (0.09, HOPPER_MARKER_LENGTH_Y, 0.014),
        (HOPPER_LEFT_MARKER_X, HOPPER_MARKER_CENTER_Y, 0.032),
    )
    hopper_right_marker = _visual_marker(
        "HopperRightMarker",
        (0.09, HOPPER_MARKER_LENGTH_Y, 0.014),
        (HOPPER_RIGHT_MARKER_X, HOPPER_MARKER_CENTER_Y, 0.032),
    )


__all__ = ["GravityFeedHopperSceneCfg"]
