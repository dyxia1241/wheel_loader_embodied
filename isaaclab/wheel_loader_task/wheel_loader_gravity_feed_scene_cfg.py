"""Construction-yard scene with an open, gravity-fed loading bay."""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from .gravity_feed_layout import (
    BACK_WALL_CENTER,
    BACK_WALL_SIZE,
    FEED_RAMP_CENTER,
    FEED_RAMP_PITCH_RAD,
    FEED_RAMP_SIZE,
    FRONT_LIP_CENTER,
    FRONT_LIP_SIZE,
    GRAVITY_FEED_CUBE_POSITIONS,
    PICKUP_FLOOR_CENTER,
    PICKUP_FLOOR_SIZE,
    POCKET_CURB_CENTER_ABS_Y,
    POCKET_CURB_CENTER_X,
    POCKET_CURB_CENTER_Z,
    POCKET_CURB_SIZE,
    SIDE_WALL_CENTER_ABS_Y,
    SIDE_WALL_CENTER_X,
    SIDE_WALL_CENTER_Z,
    SIDE_WALL_SIZE,
)
from .wheel_loader_mobile_scene_cfg import (
    GROUND_MATERIAL,
    MOBILE_WHEEL_LOADER_CFG,
    PAYLOAD_SPAWN_CFG,
)


CONCRETE_MATERIAL = sim_utils.RigidBodyMaterialCfg(
    static_friction=0.82,
    dynamic_friction=0.68,
    restitution=0.0,
)
FEED_SURFACE_MATERIAL = sim_utils.RigidBodyMaterialCfg(
    static_friction=0.16,
    dynamic_friction=0.10,
    restitution=0.0,
)
CONCRETE_VISUAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.30, 0.32, 0.34),
    roughness=0.92,
)
FEED_SURFACE_VISUAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.42, 0.44, 0.45),
    roughness=0.88,
)
SAFETY_YELLOW_VISUAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.95, 0.56, 0.04),
    roughness=0.74,
)


def _static_cuboid(
    *,
    size: tuple[float, float, float],
    material: sim_utils.RigidBodyMaterialCfg,
    visual: sim_utils.PreviewSurfaceCfg,
) -> sim_utils.CuboidCfg:
    return sim_utils.CuboidCfg(
        size=size,
        collision_props=sim_utils.CollisionPropertiesCfg(),
        physics_material=material,
        visual_material=visual,
    )


def _payload_cfg(index: int, position: tuple[float, float, float]) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/FeedCube_{index:02d}",
        spawn=PAYLOAD_SPAWN_CFG,
        init_state=RigidObjectCfg.InitialStateCfg(pos=position),
    )


def _cone_cfg(name: str, x_position: float, y_position: float) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/SafetyCone_{name}",
        spawn=sim_utils.ConeCfg(
            radius=0.18,
            height=0.55,
            visual_material=SAFETY_YELLOW_VISUAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(x_position, y_position, 0.275)),
    )


@configclass
class GravityFeedLoadingBaySceneCfg(InteractiveSceneCfg):
    """One loader facing a shallow pickup pocket backed by a feed ramp."""

    ground = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.GroundPlaneCfg(
            size=(30.0, 20.0),
            color=(0.09, 0.10, 0.11),
            physics_material=GROUND_MATERIAL,
        ),
    )
    # A non-colliding solid-color slab hides the default checkerboard ground
    # without adding a second physics surface.
    work_pad = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/WorkPadVisual",
        spawn=sim_utils.CuboidCfg(
            size=(15.0, 8.0, 0.025),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.105, 0.115, 0.125),
                roughness=0.96,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(4.5, 0.0, 0.0125)),
    )
    pickup_floor = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PickupFloor",
        spawn=_static_cuboid(
            size=PICKUP_FLOOR_SIZE,
            material=FEED_SURFACE_MATERIAL,
            visual=FEED_SURFACE_VISUAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=PICKUP_FLOOR_CENTER),
    )
    feed_ramp = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/FeedRamp",
        spawn=_static_cuboid(
            size=FEED_RAMP_SIZE,
            material=FEED_SURFACE_MATERIAL,
            visual=FEED_SURFACE_VISUAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=FEED_RAMP_CENTER,
            rot=(
                math.cos(0.5 * FEED_RAMP_PITCH_RAD),
                0.0,
                math.sin(0.5 * FEED_RAMP_PITCH_RAD),
                0.0,
            ),
        ),
    )
    front_lip = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/FrontRetentionLip",
        spawn=_static_cuboid(
            size=FRONT_LIP_SIZE,
            material=CONCRETE_MATERIAL,
            visual=SAFETY_YELLOW_VISUAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=FRONT_LIP_CENTER),
    )
    left_feed_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/LeftFeedWall",
        spawn=_static_cuboid(
            size=SIDE_WALL_SIZE,
            material=CONCRETE_MATERIAL,
            visual=CONCRETE_VISUAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(SIDE_WALL_CENTER_X, SIDE_WALL_CENTER_ABS_Y, SIDE_WALL_CENTER_Z)
        ),
    )
    right_feed_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/RightFeedWall",
        spawn=_static_cuboid(
            size=SIDE_WALL_SIZE,
            material=CONCRETE_MATERIAL,
            visual=CONCRETE_VISUAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(SIDE_WALL_CENTER_X, -SIDE_WALL_CENTER_ABS_Y, SIDE_WALL_CENTER_Z)
        ),
    )
    left_pocket_curb = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/LeftPocketCurb",
        spawn=_static_cuboid(
            size=POCKET_CURB_SIZE,
            material=CONCRETE_MATERIAL,
            visual=CONCRETE_VISUAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(
                POCKET_CURB_CENTER_X,
                POCKET_CURB_CENTER_ABS_Y,
                POCKET_CURB_CENTER_Z,
            )
        ),
    )
    right_pocket_curb = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/RightPocketCurb",
        spawn=_static_cuboid(
            size=POCKET_CURB_SIZE,
            material=CONCRETE_MATERIAL,
            visual=CONCRETE_VISUAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(
                POCKET_CURB_CENTER_X,
                -POCKET_CURB_CENTER_ABS_Y,
                POCKET_CURB_CENTER_Z,
            )
        ),
    )
    back_wall = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/BackWall",
        spawn=_static_cuboid(
            size=BACK_WALL_SIZE,
            material=CONCRETE_MATERIAL,
            visual=CONCRETE_VISUAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=BACK_WALL_CENTER),
    )
    left_lane_marker = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/LeftLaneMarker",
        spawn=sim_utils.CuboidCfg(
            size=(8.2, 0.07, 0.012),
            visual_material=SAFETY_YELLOW_VISUAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(3.0, 2.15, 0.032)),
    )
    right_lane_marker = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/RightLaneMarker",
        spawn=sim_utils.CuboidCfg(
            size=(8.2, 0.07, 0.012),
            visual_material=SAFETY_YELLOW_VISUAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(3.0, -2.15, 0.032)),
    )
    left_cone = _cone_cfg("FrontLeft", 5.8, 2.55)
    right_cone = _cone_cfg("FrontRight", 5.8, -2.55)
    rear_left_cone = _cone_cfg("RearLeft", 10.9, 2.55)
    rear_right_cone = _cone_cfg("RearRight", 10.9, -2.55)
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=1350.0, color=(0.77, 0.84, 0.92)),
    )
    key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        spawn=sim_utils.DistantLightCfg(
            intensity=1150.0,
            color=(1.0, 0.83, 0.63),
            angle=2.1,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.8253, 0.0, 0.5646, 0.0)),
    )
    loader = MOBILE_WHEEL_LOADER_CFG
    payload_cubes = RigidObjectCollectionCfg(
        rigid_objects={
            f"cube_{index:02d}": _payload_cfg(index, position)
            for index, position in enumerate(GRAVITY_FEED_CUBE_POSITIONS)
        }
    )


__all__ = ["GravityFeedLoadingBaySceneCfg"]
