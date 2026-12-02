"""V5 scene: rounded granules and a compact physical receiver."""

from __future__ import annotations

from copy import deepcopy
import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.utils import configclass

from .granular_asset_paths import (
    require_granular_loader_asset,
    require_granule_asset,
)
from .granular_multicycle_layout import (
    APRON_SIDE_WALL_CENTER_ABS_Y,
    APRON_SIDE_WALL_CENTER_X,
    APRON_SIDE_WALL_CENTER_Z,
    APRON_SIDE_WALL_SIZE,
    COMPACT_HOPPER_FLOOR_CENTER,
    COMPACT_HOPPER_FLOOR_SIZE,
    COMPACT_HOPPER_STOP_LINE_Y,
    COMPACT_HOPPER_WALL_CENTER_Z,
    COMPACT_HOPPER_WALL_HEIGHT,
    COMPACT_HOPPER_WALL_THICKNESS,
    FEED_BACK_WALL_CENTER,
    FEED_BACK_WALL_SIZE,
    FEED_RAMP_CENTER,
    FEED_RAMP_PITCH_RAD,
    FEED_RAMP_SIZE,
    FEED_SIDE_WALL_CENTER_ABS_Y,
    FEED_SIDE_WALL_CENTER_X,
    FEED_SIDE_WALL_CENTER_Z,
    FEED_SIDE_WALL_SIZE,
    GRANULAR_PARTICLE_POSITIONS,
    PICKUP_APRON_CENTER,
    PICKUP_APRON_FRONT_LIP_CENTER,
    PICKUP_APRON_FRONT_LIP_SIZE,
    PICKUP_APRON_PITCH_RAD,
    PICKUP_APRON_SIZE,
    PICKUP_RECOVERY_CURB_CENTER_ABS_Y,
    PICKUP_RECOVERY_CURB_CENTER_X,
    PICKUP_RECOVERY_CURB_CENTER_Z,
    PICKUP_RECOVERY_CURB_SIZE,
    PICKUP_RECOVERY_FLOOR_CENTER,
    PICKUP_RECOVERY_FLOOR_SIZE,
    flared_pocket_curb_layout,
    RAISED_PICKUP_FRONT_X, RAISED_PICKUP_DECK_START_X,
    RAISED_PICKUP_DECK_END_X, RAISED_PICKUP_DECK_Z,
)
from .wheel_loader_gravity_feed_scene_cfg import (
    CONCRETE_MATERIAL,
    GravityFeedLoadingBaySceneCfg,
)
from .wheel_loader_mobile_scene_cfg import MOBILE_WHEEL_LOADER_CFG
from . import transfer_apron_layout as transfer_apron


GRANULE_USD_PATH = require_granule_asset()
GRANULAR_LOADER_USD_PATH = require_granular_loader_asset()
GRANULAR_WHEEL_LOADER_CFG = deepcopy(MOBILE_WHEEL_LOADER_CFG)
GRANULAR_WHEEL_LOADER_CFG.spawn.usd_path = str(GRANULAR_LOADER_USD_PATH)
# Keep the V5 cutting plate outside the retained pocket during initial settling.
# The expert raises the plate, drives over the sill, then lowers at a shallow
# first-cut pose.  V4 keeps its original zero-X spawn.
GRANULAR_WHEEL_LOADER_CFG.init_state.pos = (-0.90, 0.0, 0.82)
# The granular task can retain roughly 50 kg in the bucket after a deep scoop.
# Give only this isolated V5 asset enough wheel torque to turn that load on the
# high-friction yard; the V4 task keeps its original 25 kN m limit.
GRANULAR_WHEEL_LOADER_CFG.actuators["wheel_drive"].joint_effort_limit = 40000.0
GRANULAR_WHEEL_LOADER_CFG.actuators["wheel_drive"].damping = 16000.0
# V5 uses a faster dump circuit.  The expert keeps the original 0.4 rad/s
# target slew while scooping and unlocks this limit only for dump shaking.
GRANULAR_WHEEL_LOADER_CFG.actuators["bucket"].joint_velocity_limit = 0.40
GRANULAR_MATERIAL = sim_utils.RigidBodyMaterialCfg(
    static_friction=0.40,
    dynamic_friction=0.30,
    restitution=0.01,
)
GRANULAR_FEED_SURFACE_MATERIAL = sim_utils.RigidBodyMaterialCfg(
    static_friction=0.08,
    dynamic_friction=0.05,
    restitution=0.0,
)
GRANULAR_APRON_MATERIAL = sim_utils.RigidBodyMaterialCfg(
    static_friction=0.32,
    dynamic_friction=0.22,
    restitution=0.0,
)
GRANULAR_CHEEK_STEEL_MATERIAL = sim_utils.RigidBodyMaterialCfg(
    static_friction=0.14,
    dynamic_friction=0.10,
    restitution=0.0,
)
# The rigid-cylinder wheels do not model tire lateral slip or differentials.
# A slightly lower V5-only yard friction prevents non-physical scrub locking
# during a loaded articulated turn while retaining ample longitudinal grip.
GRANULAR_YARD_MATERIAL = sim_utils.RigidBodyMaterialCfg(
    static_friction=0.72,
    dynamic_friction=0.55,
    restitution=0.01,
)
GRANULAR_SPAWN_CFG = sim_utils.UsdFileCfg(
    usd_path=str(GRANULE_USD_PATH),
    rigid_props=sim_utils.RigidBodyPropertiesCfg(
        linear_damping=0.12,
        angular_damping=1.00,
        max_depenetration_velocity=0.75,
    ),
    collision_props=sim_utils.CollisionPropertiesCfg(),
    physics_material=GRANULAR_MATERIAL,
)
HEAVY_GRANULAR_SPAWN_CFG = deepcopy(GRANULAR_SPAWN_CFG)
HEAVY_GRANULAR_SPAWN_CFG.mass_props = sim_utils.MassPropertiesCfg(
    mass=transfer_apron.FUNNEL_PARTICLE_MASS_KG
)
HOPPER_BLUE = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.025, 0.20, 0.52), metallic=0.18, roughness=0.62
)
SAFETY_YELLOW = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.98, 0.70, 0.04), roughness=0.72
)
RECOVERY_GREY = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.34, 0.36, 0.38), roughness=0.90
)


def apply_flared_entry(scene_cfg) -> dict:
    """Repair the entry corners without changing the sloped bed or inventory."""
    layout = flared_pocket_curb_layout()
    for name, part in layout["sides"].items():
        asset = deepcopy(getattr(scene_cfg, name))
        asset.spawn.size = part["size"]
        asset.init_state.pos = part["position"]
        asset.init_state.rot = part["rotation_wxyz"]
        setattr(scene_cfg, name, asset)
    return layout


def apply_raised_pickup_apron(scene_cfg) -> dict:
    """Replace the lower apron with a raised deck and a smooth entry bevel."""
    thickness = 0.08
    for name, start, end, top_start, top_end in (
        ("pickup_recovery_floor", RAISED_PICKUP_FRONT_X, RAISED_PICKUP_DECK_START_X,
            0.0, RAISED_PICKUP_DECK_Z),
        ("pickup_floor", RAISED_PICKUP_DECK_START_X, RAISED_PICKUP_DECK_END_X,
            RAISED_PICKUP_DECK_Z, RAISED_PICKUP_DECK_Z),
    ):
        angle = math.atan2(top_end - top_start, end - start)
        asset = deepcopy(scene_cfg.pickup_floor)
        asset.prim_path = getattr(scene_cfg, name).prim_path
        asset.spawn.size = (math.hypot(end - start, top_end - top_start), PICKUP_APRON_SIZE[1], thickness)
        # The two endpoints are on the top face. The cuboid origin is below it.
        asset.init_state.pos = ((start + end) / 2 + thickness / 2 * math.sin(angle),
            0.0, (top_start + top_end) / 2 - thickness / 2 * math.cos(angle))
        asset.init_state.rot = (0.0, -math.sin(angle / 2), 0.0, math.cos(angle / 2))
        setattr(scene_cfg, name, asset)
    return {"schema": "wheel_loader_raised_pickup_apron_v1",
        "bevel_front_x_m": RAISED_PICKUP_FRONT_X, "deck_front_x_m": RAISED_PICKUP_DECK_START_X,
        "deck_rear_x_m": RAISED_PICKUP_DECK_END_X, "deck_top_z_m": RAISED_PICKUP_DECK_Z}


def _particle_cfg(index: int, position: tuple[float, float, float], *, heavy=False) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Granule_{index:03d}",
        spawn=HEAVY_GRANULAR_SPAWN_CFG if heavy else GRANULAR_SPAWN_CFG,
        init_state=RigidObjectCfg.InitialStateCfg(pos=position),
    )


def apply_transfer_apron(scene_cfg, *, steeper=False, funnel=False, side_cheeks=False) -> dict:
    """Install the new physical vat and initial pile while retaining loader/receiver."""
    if funnel:
        steeper = True
        side_cheeks = False
    elif side_cheeks:
        steeper = True
    template = scene_cfg.pickup_floor
    slabs = {}
    segments = transfer_apron.surface_segments(steeper, funnel)
    pitches = (transfer_apron.FUNNEL_PITCHES_DEG if funnel else
        transfer_apron.STEEPER_PITCHES_DEG if steeper else transfer_apron.BASE_PITCHES_DEG)
    width = transfer_apron.working_width(funnel=funnel, side_cheeks=side_cheeks)
    wall_t = (
        transfer_apron.CHEEK_WALL_THICKNESS_M
        if side_cheeks
        else transfer_apron.WALL_THICKNESS_M
    )
    cheek_rise = (
        math.tan(math.radians(transfer_apron.CHEEK_SIDE_PITCH_DEG))
        * (transfer_apron.CHEEK_OUTER_WIDTH_M - transfer_apron.CHEEK_CHANNEL_WIDTH_M)
        / 2
        if side_cheeks
        else 0.0
    )
    back_wall_height = max(FEED_BACK_WALL_SIZE[2], segments[-1][1][1] + cheek_rise + 0.28)
    feed_wall_height = (
        max(1.34, segments[-1][1][1] + cheek_rise + 0.28)
        if steeper
        else 1.34
    )
    for name, segment in zip(("pickup_recovery_floor", "pickup_floor", "pickup_transition", "feed_ramp"),
                             segments, strict=True):
        existing = getattr(scene_cfg, name)
        asset = deepcopy(template if existing is None else existing)
        if name == "pickup_transition":
            asset.prim_path = "{ENV_REGEX_NS}/PickupTransition"
        geometry = transfer_apron.slab_geometry(*segment, width=width)
        asset.spawn.size = geometry["size"]
        asset.init_state.pos = geometry["position"]
        asset.init_state.rot = geometry["rotation_xyzw"]
        setattr(scene_cfg, name, asset)
        slabs[name] = geometry
    cheek_specs = {}
    for side, sign in (("left", 1), ("right", -1)):
        if funnel:
            funnel_side_segments = ((segments[0][0], segments[1][1]), segments[2], segments[3])
            for name, segment in zip((f"{side}_pocket_curb", f"{side}_apron_wall",
                    f"{side}_feed_wall"), funnel_side_segments, strict=True):
                asset = deepcopy(getattr(scene_cfg, name))
                geometry = transfer_apron.funnel_side_geometry(sign, *segment)
                asset.spawn.size = geometry["size"]
                asset.spawn.physics_material = GRANULAR_FEED_SURFACE_MATERIAL
                asset.init_state.pos = geometry["position"]
                asset.init_state.rot = geometry["rotation_xyzw"]
                setattr(scene_cfg, name, asset)
            continue
        name = f"{side}_pocket_curb"
        asset = deepcopy(getattr(scene_cfg, name))
        geometry = transfer_apron.curb_geometry(sign, side_cheeks=side_cheeks)
        asset.spawn.size = geometry["size"]
        asset.init_state.pos = geometry["position"]
        asset.init_state.rot = geometry["rotation_xyzw"]
        setattr(scene_cfg, name, asset)
        wall_y = sign * (width + wall_t) / 2
        apron_front = transfer_apron.CHEEK_START_X_M if side_cheeks else 6.69
        apron_height = (
            feed_wall_height
            if side_cheeks
            else (0.48 if steeper else 0.42)
        )
        for section, front, rear, height in (
            ("apron", apron_front, transfer_apron.FEED_START_M, apron_height),
            ("feed", transfer_apron.FEED_START_M, 11.10 if side_cheeks else 11.08, feed_wall_height),
        ):
            name = f"{side}_{section}_wall"
            asset = deepcopy(getattr(scene_cfg, name))
            asset.spawn.size = (rear - front, wall_t, height)
            asset.init_state.pos = ((front + rear) / 2, wall_y, height / 2)
            setattr(scene_cfg, name, asset)
        if side_cheeks:
            for part_suffix, cheek_seg in zip(
                ("deck", "transition", "feeder"),
                transfer_apron.cheek_segments(),
                strict=True,
            ):
                field_name = f"{side}_cheek_{part_suffix}"
                geometry = transfer_apron.cheek_side_geometry(sign, *cheek_seg)
                cheek_asset = AssetBaseCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/{side.title()}Cheek{part_suffix.title()}",
                    spawn=sim_utils.CuboidCfg(
                        size=geometry["size"],
                        collision_props=sim_utils.CollisionPropertiesCfg(),
                        physics_material=GRANULAR_CHEEK_STEEL_MATERIAL,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.14, 0.15, 0.17),
                            metallic=0.58,
                            roughness=0.45,
                        ),
                    ),
                    init_state=AssetBaseCfg.InitialStateCfg(
                        pos=geometry["position"],
                        rot=geometry["rotation_xyzw"],
                    ),
                )
                setattr(scene_cfg, field_name, cheek_asset)
                cheek_specs[field_name] = geometry
            # Visual concrete backing plinth beneath the outer deck cheek so the
            # front face of the bunker has zero hollow underside gap.
            plinth_width = 0.28
            plinth_height = 0.24
            plinth_len = transfer_apron.DECK_END_M - transfer_apron.CHEEK_START_X_M
            setattr(
                scene_cfg,
                f"{side}_cheek_plinth",
                AssetBaseCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/{side.title()}CheekPlinth",
                    spawn=sim_utils.CuboidCfg(
                        size=(plinth_len, plinth_width, plinth_height),
                        visual_material=RECOVERY_GREY,
                    ),
                    init_state=AssetBaseCfg.InitialStateCfg(
                        pos=(
                            0.5 * (transfer_apron.CHEEK_START_X_M + transfer_apron.DECK_END_M),
                            sign * (width / 2 - plinth_width / 2),
                            0.5 * plinth_height + 0.03,
                        ),
                    ),
                ),
            )
    wall = deepcopy(scene_cfg.back_wall)
    wall.spawn.size = (FEED_BACK_WALL_SIZE[0],
                       width + 2 * wall_t,
                       back_wall_height)
    if steeper:
        wall.init_state.pos = (*FEED_BACK_WALL_CENTER[:2], back_wall_height / 2)
    scene_cfg.back_wall = wall
    scene_cfg.payload_cubes = RigidObjectCollectionCfg(rigid_objects={
        f"particle_{index:03d}": _particle_cfg(index, pos, heavy=funnel)
        for index, pos in enumerate(
            transfer_apron.particle_positions(
                steeper=steeper, funnel=funnel, side_cheeks=side_cheeks
            )
        )
    })
    schema = (
        transfer_apron.GRAVITY_FUNNEL_PROFILE
        if funnel
        else transfer_apron.SIDE_CHEEK_PROFILE
        if side_cheeks
        else transfer_apron.STEEPER_PROFILE
        if steeper
        else transfer_apron.PROFILE
    )
    return {
        "schema": schema,
        "slabs": slabs,
        "cheeks": cheek_specs,
        "mouth_width_m": (
            transfer_apron.FUNNEL_MOUTH_WIDTH_M
            if funnel
            else transfer_apron.CHEEK_MOUTH_WIDTH_M
            if side_cheeks
            else transfer_apron.MOUTH_WIDTH_M
        ),
        "working_width_m": width,
        "central_channel_width_m": (
            transfer_apron.FUNNEL_CHANNEL_WIDTH_M
            if funnel
            else transfer_apron.CHEEK_CHANNEL_WIDTH_M
            if side_cheeks
            else width
        ),
        "side_pitch_deg": (
            transfer_apron.FUNNEL_SIDE_PITCH_DEG
            if funnel
            else transfer_apron.CHEEK_SIDE_PITCH_DEG
            if side_cheeks
            else None
        ),
        "particle_mass_kg": transfer_apron.FUNNEL_PARTICLE_MASS_KG if funnel else 3.5,
        "initial_deck_particles": 96,
        "initial_feeder_particles": 64,
        "deck_pitch_deg": pitches[0],
        "transition_pitch_deg": pitches[1],
        "feeder_pitch_deg": pitches[2],
    }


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


def _colliding_source_part(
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
            visual_material=RECOVERY_GREY,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=position),
    )


@configclass
class GranularMultiCycleSceneCfg(GravityFeedLoadingBaySceneCfg):
    """Full 160-particle V5 scene."""

    ground = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.GroundPlaneCfg(
            size=(30.0, 20.0),
            color=(0.09, 0.10, 0.11),
            physics_material=GRANULAR_YARD_MATERIAL,
        ),
    )
    work_pad = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/WorkPadVisual",
        spawn=sim_utils.CuboidCfg(
            size=(20.0, 20.0, 0.025),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.105, 0.115, 0.125), roughness=0.96
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(3.0, -3.0, 0.0125)),
    )
    loader = GRANULAR_WHEEL_LOADER_CFG
    pickup_transition: AssetBaseCfg | None = None
    left_cheek_deck: AssetBaseCfg | None = None
    left_cheek_transition: AssetBaseCfg | None = None
    left_cheek_feeder: AssetBaseCfg | None = None
    right_cheek_deck: AssetBaseCfg | None = None
    right_cheek_transition: AssetBaseCfg | None = None
    right_cheek_feeder: AssetBaseCfg | None = None
    left_cheek_plinth: AssetBaseCfg | None = None
    right_cheek_plinth: AssetBaseCfg | None = None
    pickup_floor = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PickupFloor",
        spawn=sim_utils.CuboidCfg(
            size=PICKUP_APRON_SIZE,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=GRANULAR_APRON_MATERIAL,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.42, 0.44, 0.45), roughness=0.88
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=PICKUP_APRON_CENTER,
            rot=(
                math.cos(0.5 * PICKUP_APRON_PITCH_RAD),
                0.0,
                math.sin(0.5 * PICKUP_APRON_PITCH_RAD),
                0.0,
            ),
        ),
    )
    front_lip = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/FrontRetentionLip",
        spawn=sim_utils.CuboidCfg(
            size=PICKUP_APRON_FRONT_LIP_SIZE,
            visual_material=SAFETY_YELLOW,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=PICKUP_APRON_FRONT_LIP_CENTER
        ),
    )
    pickup_recovery_floor = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PickupRecoveryFloor",
        spawn=sim_utils.CuboidCfg(
            size=PICKUP_RECOVERY_FLOOR_SIZE,
            visual_material=RECOVERY_GREY,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=PICKUP_RECOVERY_FLOOR_CENTER),
    )
    # Override the inherited 2.50 m feeder hardware.  V2 leaves a clean
    # corridor around the 2.50 m tire envelope and the 2.70 m research bucket.
    left_feed_wall = _colliding_source_part(
        "LeftFeedWall",
        FEED_SIDE_WALL_SIZE,
        (
            FEED_SIDE_WALL_CENTER_X,
            FEED_SIDE_WALL_CENTER_ABS_Y,
            FEED_SIDE_WALL_CENTER_Z,
        ),
    )
    right_feed_wall = _colliding_source_part(
        "RightFeedWall",
        FEED_SIDE_WALL_SIZE,
        (
            FEED_SIDE_WALL_CENTER_X,
            -FEED_SIDE_WALL_CENTER_ABS_Y,
            FEED_SIDE_WALL_CENTER_Z,
        ),
    )
    left_pocket_curb = _colliding_source_part(
        "LeftPocketCurb",
        PICKUP_RECOVERY_CURB_SIZE,
        (
            PICKUP_RECOVERY_CURB_CENTER_X,
            PICKUP_RECOVERY_CURB_CENTER_ABS_Y,
            PICKUP_RECOVERY_CURB_CENTER_Z,
        ),
    )
    right_pocket_curb = _colliding_source_part(
        "RightPocketCurb",
        PICKUP_RECOVERY_CURB_SIZE,
        (
            PICKUP_RECOVERY_CURB_CENTER_X,
            -PICKUP_RECOVERY_CURB_CENTER_ABS_Y,
            PICKUP_RECOVERY_CURB_CENTER_Z,
        ),
    )
    left_apron_wall = _colliding_source_part(
        "LeftApronWall",
        APRON_SIDE_WALL_SIZE,
        (
            APRON_SIDE_WALL_CENTER_X,
            APRON_SIDE_WALL_CENTER_ABS_Y,
            APRON_SIDE_WALL_CENTER_Z,
        ),
    )
    right_apron_wall = _colliding_source_part(
        "RightApronWall",
        APRON_SIDE_WALL_SIZE,
        (
            APRON_SIDE_WALL_CENTER_X,
            -APRON_SIDE_WALL_CENTER_ABS_Y,
            APRON_SIDE_WALL_CENTER_Z,
        ),
    )
    back_wall = _colliding_source_part(
        "BackWall", FEED_BACK_WALL_SIZE, FEED_BACK_WALL_CENTER
    )
    payload_cubes = RigidObjectCollectionCfg(
        rigid_objects={
            f"particle_{index:03d}": _particle_cfg(index, position)
            for index, position in enumerate(GRANULAR_PARTICLE_POSITIONS)
        }
    )
    feed_ramp = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/FeedRamp",
        spawn=sim_utils.CuboidCfg(
            size=FEED_RAMP_SIZE,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=GRANULAR_FEED_SURFACE_MATERIAL,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.42, 0.44, 0.45), roughness=0.88
            ),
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
    hopper_floor = _colliding_hopper_part(
        "CompactReceiverFloor", COMPACT_HOPPER_FLOOR_SIZE, COMPACT_HOPPER_FLOOR_CENTER
    )
    hopper_left_wall = _colliding_hopper_part(
        "CompactReceiverLeftWall",
        (
            COMPACT_HOPPER_WALL_THICKNESS,
            COMPACT_HOPPER_FLOOR_SIZE[1],
            COMPACT_HOPPER_WALL_HEIGHT,
        ),
        (
            COMPACT_HOPPER_FLOOR_CENTER[0]
            - 0.5 * COMPACT_HOPPER_FLOOR_SIZE[0]
            + 0.5 * COMPACT_HOPPER_WALL_THICKNESS,
            COMPACT_HOPPER_FLOOR_CENTER[1],
            COMPACT_HOPPER_WALL_CENTER_Z,
        ),
    )
    hopper_right_wall = _colliding_hopper_part(
        "CompactReceiverRightWall",
        (
            COMPACT_HOPPER_WALL_THICKNESS,
            COMPACT_HOPPER_FLOOR_SIZE[1],
            COMPACT_HOPPER_WALL_HEIGHT,
        ),
        (
            COMPACT_HOPPER_FLOOR_CENTER[0]
            + 0.5 * COMPACT_HOPPER_FLOOR_SIZE[0]
            - 0.5 * COMPACT_HOPPER_WALL_THICKNESS,
            COMPACT_HOPPER_FLOOR_CENTER[1],
            COMPACT_HOPPER_WALL_CENTER_Z,
        ),
    )
    hopper_near_wall = _colliding_hopper_part(
        "CompactReceiverNearWall",
        (
            COMPACT_HOPPER_FLOOR_SIZE[0],
            COMPACT_HOPPER_WALL_THICKNESS,
            COMPACT_HOPPER_WALL_HEIGHT,
        ),
        (
            COMPACT_HOPPER_FLOOR_CENTER[0],
            COMPACT_HOPPER_FLOOR_CENTER[1]
            + 0.5 * COMPACT_HOPPER_FLOOR_SIZE[1]
            - 0.5 * COMPACT_HOPPER_WALL_THICKNESS,
            COMPACT_HOPPER_WALL_CENTER_Z,
        ),
    )
    hopper_far_wall = _colliding_hopper_part(
        "CompactReceiverFarWall",
        (
            COMPACT_HOPPER_FLOOR_SIZE[0],
            COMPACT_HOPPER_WALL_THICKNESS,
            COMPACT_HOPPER_WALL_HEIGHT,
        ),
        (
            COMPACT_HOPPER_FLOOR_CENTER[0],
            COMPACT_HOPPER_FLOOR_CENTER[1]
            - 0.5 * COMPACT_HOPPER_FLOOR_SIZE[1]
            + 0.5 * COMPACT_HOPPER_WALL_THICKNESS,
            COMPACT_HOPPER_WALL_CENTER_Z,
        ),
    )
    compact_stop_marker = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/CompactStopMarker",
        spawn=sim_utils.CuboidCfg(
            size=(4.8, 0.08, 0.015), visual_material=SAFETY_YELLOW
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(COMPACT_HOPPER_FLOOR_CENTER[0], COMPACT_HOPPER_STOP_LINE_Y, 0.035)
        ),
    )


@configclass
class GranularCanary80SceneCfg(GranularMultiCycleSceneCfg):
    """Half-inventory startup canary used before the full 160-body task."""

    payload_cubes = RigidObjectCollectionCfg(
        rigid_objects={
            f"particle_{index:03d}": _particle_cfg(index, position)
            for index, position in enumerate(GRANULAR_PARTICLE_POSITIONS[:80])
        }
    )


BUCKET_RETENTION_LOADER_CFG = deepcopy(GRANULAR_WHEEL_LOADER_CFG)
BUCKET_RETENTION_LOADER_CFG.spawn.fix_root_link = None
BUCKET_RETENTION_LOADER_CFG.spawn.articulation_props.fix_root_link = True


@configclass
class GranularBucketRetentionSceneCfg(GranularMultiCycleSceneCfg):
    """Twelve-particle scene for the fixed-loader bucket retention canary."""

    loader = BUCKET_RETENTION_LOADER_CFG
    payload_cubes = RigidObjectCollectionCfg(
        rigid_objects={
            f"particle_{index:03d}": _particle_cfg(index, position)
            for index, position in enumerate(GRANULAR_PARTICLE_POSITIONS[:12])
        }
    )


__all__ = [
    "GRANULAR_LOADER_USD_PATH",
    "GRANULE_USD_PATH",
    "GRANULAR_MATERIAL",
    "GRANULAR_YARD_MATERIAL",
    "GranularCanary80SceneCfg",
    "GranularBucketRetentionSceneCfg",
    "GranularMultiCycleSceneCfg",
]
