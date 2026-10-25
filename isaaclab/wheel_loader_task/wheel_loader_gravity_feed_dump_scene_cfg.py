"""V3 gravity-feed scene with a simple, non-obstructing unloading zone."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.utils import configclass

from .dump_zone_layout import (
    BORDER_HEIGHT,
    BORDER_THICKNESS,
    DUMP_PAD_CENTER,
    DUMP_PAD_SIZE,
)
from .wheel_loader_gravity_feed_scene_cfg import GravityFeedLoadingBaySceneCfg


DUMP_BLUE = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.035, 0.26, 0.62),
    roughness=0.78,
)
DUMP_BORDER = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.96, 0.80, 0.08),
    roughness=0.72,
)


def _visual_cuboid(
    name: str,
    size: tuple[float, float, float],
    position: tuple[float, float, float],
    material: sim_utils.PreviewSurfaceCfg,
) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.CuboidCfg(size=size, visual_material=material),
        init_state=AssetBaseCfg.InitialStateCfg(pos=position),
    )


@configclass
class GravityFeedDumpSceneCfg(GravityFeedLoadingBaySceneCfg):
    """Keep V2 physics and add a flush, visually explicit destination pad."""

    dump_pad = _visual_cuboid(
        "DumpPad",
        DUMP_PAD_SIZE,
        DUMP_PAD_CENTER,
        DUMP_BLUE,
    )
    dump_border_front = _visual_cuboid(
        "DumpBorderFront",
        (BORDER_THICKNESS, DUMP_PAD_SIZE[1], BORDER_HEIGHT),
        (
            DUMP_PAD_CENTER[0] - 0.5 * DUMP_PAD_SIZE[0],
            DUMP_PAD_CENTER[1],
            DUMP_PAD_CENTER[2] + 0.5 * BORDER_HEIGHT,
        ),
        DUMP_BORDER,
    )
    dump_border_rear = _visual_cuboid(
        "DumpBorderRear",
        (BORDER_THICKNESS, DUMP_PAD_SIZE[1], BORDER_HEIGHT),
        (
            DUMP_PAD_CENTER[0] + 0.5 * DUMP_PAD_SIZE[0],
            DUMP_PAD_CENTER[1],
            DUMP_PAD_CENTER[2] + 0.5 * BORDER_HEIGHT,
        ),
        DUMP_BORDER,
    )
    dump_border_left = _visual_cuboid(
        "DumpBorderLeft",
        (DUMP_PAD_SIZE[0], BORDER_THICKNESS, BORDER_HEIGHT),
        (
            DUMP_PAD_CENTER[0],
            DUMP_PAD_CENTER[1] + 0.5 * DUMP_PAD_SIZE[1],
            DUMP_PAD_CENTER[2] + 0.5 * BORDER_HEIGHT,
        ),
        DUMP_BORDER,
    )
    dump_border_right = _visual_cuboid(
        "DumpBorderRight",
        (DUMP_PAD_SIZE[0], BORDER_THICKNESS, BORDER_HEIGHT),
        (
            DUMP_PAD_CENTER[0],
            DUMP_PAD_CENTER[1] - 0.5 * DUMP_PAD_SIZE[1],
            DUMP_PAD_CENTER[2] + 0.5 * BORDER_HEIGHT,
        ),
        DUMP_BORDER,
    )


__all__ = ["GravityFeedDumpSceneCfg"]
