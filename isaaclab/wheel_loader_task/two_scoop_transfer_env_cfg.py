"""Canonical scene and environment configuration for the V6 two-scoop transfer task.

Single canonical scene:
- V6 thin-wedge bucket loader (1.8 cm tip, zero toe rib, zero inner floor lip, industrial PBR)
- V6 chamfered-cube granules (0.23 m convex hull, 3.2 cm 45-deg edge bevels, stone PBR)
- Balanced 4 / 14 / 24 deg transfer apron with 38 deg brushed-steel side cheeks outside a
  3.10 m flat center corridor + industrial slate-steel compact hopper + quarry yard visuals
- Strictly 2 trips, 300 s budget, no scene-variant feature flags.
"""

from __future__ import annotations

from copy import deepcopy
import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.utils import configclass

from .granular_multicycle_layout import (
    COMPACT_HOPPER_FLOOR_CENTER,
    COMPACT_HOPPER_FLOOR_SIZE,
    COMPACT_HOPPER_STOP_LINE_Y,
    COMPACT_HOPPER_WALL_HEIGHT,
    COMPACT_HOPPER_WALL_THICKNESS,
)
from .two_scoop_asset_paths import (
    require_two_scoop_granule_asset,
    require_two_scoop_loader_asset,
)
from .two_scoop_transfer_contract import (
    EPISODE_LENGTH_S,
    FROZEN_ASSET_PROFILE,
    FROZEN_SCENE_PROFILE,
    PARTICLE_COUNT,
    TARGET_CYCLES,
    frozen_contract_sha256,
)
from .wheel_loader_granular_multicycle_env_cfg import (
    WheelLoaderGranularFeasibility160EnvCfg,
)
from .wheel_loader_granular_multicycle_scene_cfg import (
    GRANULAR_WHEEL_LOADER_CFG,
    GRANULAR_YARD_MATERIAL,
    GranularMultiCycleSceneCfg,
    apply_transfer_apron,
)


# Industrial quarry visual palette (linear-space PreviewSurface PBR).
QUARRY_EARTH_VISUAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.155, 0.122, 0.088), roughness=0.95
)
QUARRY_BERM_VISUAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.125, 0.098, 0.072), roughness=0.96
)
QUARRY_ASPHALT_VISUAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.052, 0.056, 0.062), roughness=0.91
)
QUARRY_CURB_CONCRETE_VISUAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.24, 0.23, 0.21), roughness=0.92
)
BUNKER_CONCRETE_VISUAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.25, 0.24, 0.22), roughness=0.91
)
BUNKER_COPING_VISUAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.11, 0.115, 0.12), metallic=0.12, roughness=0.78
)
BUNKER_DECK_STEEL_VISUAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.11, 0.12, 0.135), metallic=0.52, roughness=0.48
)
BUNKER_CHEEK_STEEL_VISUAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.17, 0.185, 0.205), metallic=0.66, roughness=0.36
)
HOPPER_STEEL_VISUAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.065, 0.105, 0.155), metallic=0.62, roughness=0.40
)
HOPPER_FLOOR_LINER_VISUAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.032, 0.038, 0.045), metallic=0.58, roughness=0.52
)
HOPPER_RIB_VISUAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.032, 0.042, 0.055), metallic=0.68, roughness=0.44
)
SAFETY_AMBER_VISUAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.82, 0.46, 0.015), roughness=0.48
)
CONE_ORANGE_VISUAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.94, 0.20, 0.01), roughness=0.40
)
DARK_RUBBER_VISUAL = sim_utils.PreviewSurfaceCfg(
    diffuse_color=(0.02, 0.022, 0.025), roughness=0.92
)


def _visual_box(
    name: str,
    size: tuple[float, float, float],
    pos: tuple[float, float, float],
    visual: sim_utils.PreviewSurfaceCfg,
    rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.CuboidCfg(size=size, visual_material=visual),
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=rot),
    )


def _sun_quat_xyzw(azimuth_deg: float, elevation_deg: float) -> tuple[float, float, float, float]:
    """Compute XYZW quaternion rotating DistantLight local -Z toward the ground."""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    # Direction light rays travel (from sky sun toward origin).
    dx = -math.cos(el) * math.cos(az)
    dy = -math.cos(el) * math.sin(az)
    dz = -math.sin(el)
    # Map local -Z (0, 0, -1) to d = (dx, dy, dz).
    z_axis = (-dx, -dy, -dz)
    up = (0.0, 0.0, 1.0)
    # x_axis = normalize(up x z_axis)
    xx = up[1] * z_axis[2] - up[2] * z_axis[1]
    xy = up[2] * z_axis[0] - up[0] * z_axis[2]
    xz = up[0] * z_axis[1] - up[1] * z_axis[0]
    x_norm = math.sqrt(xx * xx + xy * xy + xz * xz)
    x_axis = (xx / x_norm, xy / x_norm, xz / x_norm)
    y_axis = (
        z_axis[1] * x_axis[2] - z_axis[2] * x_axis[1],
        z_axis[2] * x_axis[0] - z_axis[0] * x_axis[2],
        z_axis[0] * x_axis[1] - z_axis[1] * x_axis[0],
    )
    m = (
        (x_axis[0], y_axis[0], z_axis[0]),
        (x_axis[1], y_axis[1], z_axis[1]),
        (x_axis[2], y_axis[2], z_axis[2]),
    )
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return ((m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, 0.25 * s)
    idx = max(range(3), key=lambda i: m[i][i])
    if idx == 0:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        return (0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s)
    if idx == 1:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        return ((m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s)
    s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
    return ((m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s, (m[1][0] - m[0][1]) / s)


def _apply_quarry_visuals(scene_cfg: TwoScoopTransferSceneCfg) -> None:
    """Apply clean industrial quarry PBR styling without changing any physics collider."""
    # Source bunker: weathered cast concrete exterior + brushed Hardox steel wear liners.
    for name in (
        "left_pocket_curb",
        "right_pocket_curb",
        "left_apron_wall",
        "right_apron_wall",
        "left_feed_wall",
        "right_feed_wall",
        "back_wall",
        "left_cheek_plinth",
        "right_cheek_plinth",
    ):
        part = getattr(scene_cfg, name, None)
        if part is not None:
            part = deepcopy(part)
            part.spawn.visual_material = BUNKER_CONCRETE_VISUAL
            setattr(scene_cfg, name, part)

    for name in ("pickup_recovery_floor", "pickup_floor", "pickup_transition", "feed_ramp"):
        part = getattr(scene_cfg, name, None)
        if part is not None:
            part = deepcopy(part)
            part.spawn.visual_material = BUNKER_DECK_STEEL_VISUAL
            setattr(scene_cfg, name, part)

    for name in (
        "left_cheek_deck",
        "left_cheek_transition",
        "left_cheek_feeder",
        "right_cheek_deck",
        "right_cheek_transition",
        "right_cheek_feeder",
    ):
        part = getattr(scene_cfg, name, None)
        if part is not None:
            part = deepcopy(part)
            part.spawn.visual_material = BUNKER_CHEEK_STEEL_VISUAL
            setattr(scene_cfg, name, part)

    # Industrial slate-steel receiving hopper with dark worn Hardox floor liner.
    hopper_floor = deepcopy(scene_cfg.hopper_floor)
    hopper_floor.spawn.visual_material = HOPPER_FLOOR_LINER_VISUAL
    scene_cfg.hopper_floor = hopper_floor
    for name in (
        "hopper_left_wall",
        "hopper_right_wall",
        "hopper_near_wall",
        "hopper_far_wall",
    ):
        part = deepcopy(getattr(scene_cfg, name))
        part.spawn.visual_material = HOPPER_STEEL_VISUAL
        setattr(scene_cfg, name, part)

    # Widen lane markers cleanly outside the bunker mouth and stop at the entry line.
    for side, sign in (("left", 1.0), ("right", -1.0)):
        lane = deepcopy(getattr(scene_cfg, f"{side}_lane_marker"))
        lane.spawn.size = (6.6, 0.075, 0.012)
        lane.spawn.visual_material = SAFETY_AMBER_VISUAL
        lane.init_state.pos = (2.05, sign * 2.34, 0.032)
        setattr(scene_cfg, f"{side}_lane_marker", lane)

    for cone_name, cx, cy in (
        ("left_cone", 5.50, 3.05),
        ("right_cone", 10.65, -8.85),
        ("rear_left_cone", 11.35, 3.05),
        ("rear_right_cone", 11.35, -2.75),
    ):
        cone = deepcopy(getattr(scene_cfg, cone_name))
        cone.spawn.visual_material = CONE_ORANGE_VISUAL
        cone.init_state.pos = (cx, cy, cone.init_state.pos[2])
        setattr(scene_cfg, cone_name, cone)

    front_lip = deepcopy(scene_cfg.front_lip)
    front_lip.spawn.size = (0.06, 4.10, 0.014)
    front_lip.spawn.visual_material = SAFETY_AMBER_VISUAL
    front_lip.init_state.pos = (5.75, 0.0, 0.030)
    scene_cfg.front_lip = front_lip

    stop_marker = deepcopy(scene_cfg.compact_stop_marker)
    stop_marker.spawn.visual_material = SAFETY_AMBER_VISUAL
    scene_cfg.compact_stop_marker = stop_marker

    # Snap bunker coping caps cleanly onto the actual top of the concrete walls.
    wall_top_z = float(scene_cfg.left_feed_wall.spawn.size[2])
    for cap_name in ("bunker_cap_left", "bunker_cap_right", "bunker_cap_back"):
        cap = deepcopy(getattr(scene_cfg, cap_name))
        cx, cy, _ = cap.init_state.pos
        cap.init_state.pos = (cx, cy, wall_top_z + 0.04)
        setattr(scene_cfg, cap_name, cap)


def _bind_v6_assets(scene_cfg: TwoScoopTransferSceneCfg) -> dict:
    """Install the 4/14/24 deg side-cheeked bunker, V6 assets, and quarry visuals."""
    loader_usd = require_two_scoop_loader_asset()
    granule_usd = require_two_scoop_granule_asset()

    loader_cfg = deepcopy(GRANULAR_WHEEL_LOADER_CFG)
    loader_cfg.spawn.usd_path = str(loader_usd)
    scene_cfg.loader = loader_cfg

    apron_meta = apply_transfer_apron(
        scene_cfg, steeper=True, funnel=False, side_cheeks=True
    )
    for rigid_cfg in scene_cfg.payload_cubes.rigid_objects.values():
        rigid_cfg.spawn = deepcopy(rigid_cfg.spawn)
        rigid_cfg.spawn.usd_path = str(granule_usd)
    _apply_quarry_visuals(scene_cfg)
    return {
        "scene_profile": FROZEN_SCENE_PROFILE,
        "asset_profile": FROZEN_ASSET_PROFILE,
        "loader_usd": str(loader_usd),
        "granule_usd": str(granule_usd),
        "apron": apron_meta,
    }


_HX, _HY, _ = COMPACT_HOPPER_FLOOR_CENTER
_HL, _HW, _ = COMPACT_HOPPER_FLOOR_SIZE
_HH = COMPACT_HOPPER_WALL_HEIGHT
_HT = COMPACT_HOPPER_WALL_THICKNESS


@configclass
class TwoScoopTransferSceneCfg(GranularMultiCycleSceneCfg):
    """Canonical 160-particle two-scoop quarry scene with V6 modeling & 38-deg side cheeks."""

    # Continuous compacted-earth quarry ground covers the default checkerboard horizon
    # without altering GroundPlaneCfg's infinite physics ground plane at z=0.
    ground = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.GroundPlaneCfg(
            size=(180.0, 180.0),
            color=(0.17, 0.145, 0.12),
            physics_material=GRANULAR_YARD_MATERIAL,
        ),
    )
    quarry_earth_skirt = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/QuarryEarthSkirt",
        spawn=sim_utils.CuboidCfg(
            size=(220.0, 220.0, 0.010),
            visual_material=QUARRY_EARTH_VISUAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(2.8, -2.6, 0.005)),
    )
    work_pad = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/WorkPadVisual",
        spawn=sim_utils.CuboidCfg(
            size=(26.0, 24.0, 0.025),
            visual_material=QUARRY_ASPHALT_VISUAL,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(2.8, -2.6, 0.0125)),
    )
    # Balanced clear-day quarry lighting: soft sky dome + crisp warm sunlight.
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=680.0, color=(0.74, 0.84, 0.98)),
    )
    key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        spawn=sim_utils.DistantLightCfg(
            intensity=2650.0,
            color=(1.0, 0.93, 0.82),
            angle=1.5,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(rot=_sun_quat_xyzw(132.0, 44.0)),
    )

    # Purely visual concrete yard perimeter curbs & distant quarry Jersey barriers.
    pad_curb_north = _visual_box("PadCurbNorth", (26.3, 0.24, 0.07), (2.8, 9.52, 0.035), QUARRY_CURB_CONCRETE_VISUAL)
    pad_curb_south = _visual_box("PadCurbSouth", (26.3, 0.24, 0.07), (2.8, -14.72, 0.035), QUARRY_CURB_CONCRETE_VISUAL)
    pad_curb_west = _visual_box("PadCurbWest", (0.24, 24.48, 0.07), (-10.32, -2.6, 0.035), QUARRY_CURB_CONCRETE_VISUAL)
    pad_curb_east = _visual_box("PadCurbEast", (0.24, 24.48, 0.07), (15.92, -2.6, 0.035), QUARRY_CURB_CONCRETE_VISUAL)

    barrier_north_1 = _visual_box("BarrierNorth1", (3.6, 0.42, 0.78), (-4.0, 7.2, 0.39), BUNKER_CONCRETE_VISUAL)
    barrier_north_2 = _visual_box("BarrierNorth2", (3.6, 0.42, 0.78), (0.2, 7.2, 0.39), BUNKER_CONCRETE_VISUAL)
    barrier_north_3 = _visual_box("BarrierNorth3", (3.6, 0.42, 0.78), (4.4, 7.2, 0.39), BUNKER_CONCRETE_VISUAL)
    barrier_north_4 = _visual_box("BarrierNorth4", (3.6, 0.42, 0.78), (8.6, 7.2, 0.39), BUNKER_CONCRETE_VISUAL)
    barrier_east_1 = _visual_box("BarrierEast1", (0.42, 3.6, 0.78), (13.9, 3.6, 0.39), BUNKER_CONCRETE_VISUAL)
    barrier_east_2 = _visual_box("BarrierEast2", (0.42, 3.6, 0.78), (13.9, -0.6, 0.39), BUNKER_CONCRETE_VISUAL)
    barrier_east_3 = _visual_box("BarrierEast3", (0.42, 3.6, 0.78), (13.9, -4.8, 0.39), BUNKER_CONCRETE_VISUAL)

    # Distant visual quarry embankment berms & concrete bunker top coping caps.
    berm_north = _visual_box("QuarryBermNorth", (52.0, 6.5, 2.2), (6.0, 18.5, 1.1), QUARRY_BERM_VISUAL)
    berm_east = _visual_box("QuarryBermEast", (6.5, 44.0, 2.4), (24.5, -1.0, 1.2), QUARRY_BERM_VISUAL)
    bunker_cap_left = _visual_box("BunkerCapLeft", (4.94, 0.24, 0.08), (8.66, 2.13, 2.16), BUNKER_COPING_VISUAL)
    bunker_cap_right = _visual_box("BunkerCapRight", (4.94, 0.24, 0.08), (8.66, -2.13, 2.16), BUNKER_COPING_VISUAL)
    bunker_cap_back = _visual_box("BunkerCapBack", (0.28, 4.50, 0.08), (11.12, 0.0, 2.16), BUNKER_COPING_VISUAL)
    bunker_post_l = _visual_box("BunkerPostL", (0.14, 0.18, 0.72), (6.24, 2.13, 1.05), SAFETY_AMBER_VISUAL)
    bunker_post_r = _visual_box("BunkerPostR", (0.14, 0.18, 0.72), (6.24, -2.13, 1.05), SAFETY_AMBER_VISUAL)

    # Purely visual safety-cone dark rubber bases (matches updated cone XY positions outside haul corridor).
    cone_base_fl = _visual_box("ConeBaseFL", (0.46, 0.46, 0.045), (5.50, 3.05, 0.045), DARK_RUBBER_VISUAL)
    cone_base_fr = _visual_box("ConeBaseFR", (0.46, 0.46, 0.045), (10.65, -8.85, 0.045), DARK_RUBBER_VISUAL)
    cone_base_rl = _visual_box("ConeBaseRL", (0.46, 0.46, 0.045), (11.35, 3.05, 0.045), DARK_RUBBER_VISUAL)
    cone_base_rr = _visual_box("ConeBaseRR", (0.46, 0.46, 0.045), (11.35, -2.75, 0.045), DARK_RUBBER_VISUAL)

    # Purely visual exterior hopper safety-amber accent bands & full-height structural steel ribs.
    hopper_trim_near = _visual_box(
        "HopperTrimNear", (_HL + 0.04, 0.03, 0.14), (_HX, _HY + 0.5 * _HW + 0.015, 0.84), SAFETY_AMBER_VISUAL
    )
    hopper_trim_far = _visual_box(
        "HopperTrimFar", (_HL + 0.04, 0.03, 0.14), (_HX, _HY - 0.5 * _HW - 0.015, 0.84), SAFETY_AMBER_VISUAL
    )
    hopper_trim_left = _visual_box(
        "HopperTrimLeft", (0.03, _HW + 0.04, 0.14), (_HX - 0.5 * _HL - 0.015, _HY, 0.84), SAFETY_AMBER_VISUAL
    )
    hopper_trim_right = _visual_box(
        "HopperTrimRight", (0.03, _HW + 0.04, 0.14), (_HX + 0.5 * _HL + 0.015, _HY, 0.84), SAFETY_AMBER_VISUAL
    )
    hopper_rib_near_1 = _visual_box(
        "HopperRibNear1", (0.10, 0.07, 0.72), (_HX - 1.4, _HY + 0.5 * _HW + 0.03, 0.58), HOPPER_RIB_VISUAL
    )
    hopper_rib_near_2 = _visual_box(
        "HopperRibNear2", (0.10, 0.07, 0.72), (_HX, _HY + 0.5 * _HW + 0.03, 0.58), HOPPER_RIB_VISUAL
    )
    hopper_rib_near_3 = _visual_box(
        "HopperRibNear3", (0.10, 0.07, 0.72), (_HX + 1.4, _HY + 0.5 * _HW + 0.03, 0.58), HOPPER_RIB_VISUAL
    )
    hopper_rib_left_1 = _visual_box(
        "HopperRibLeft1", (0.07, 0.10, 0.72), (_HX - 0.5 * _HL - 0.03, _HY - 0.85, 0.58), HOPPER_RIB_VISUAL
    )
    hopper_rib_left_2 = _visual_box(
        "HopperRibLeft2", (0.07, 0.10, 0.72), (_HX - 0.5 * _HL - 0.03, _HY + 0.85, 0.58), HOPPER_RIB_VISUAL
    )
    # Yellow loading-bay stripes strictly between the hopper north face (y=-5.70) and stop line (y=-2.80).
    hopper_bay_left = _visual_box(
        "HopperBayLeft", (0.08, 2.75, 0.012), (_HX - 2.4, COMPACT_HOPPER_STOP_LINE_Y - 1.38, 0.032), SAFETY_AMBER_VISUAL
    )
    hopper_bay_right = _visual_box(
        "HopperBayRight", (0.08, 2.75, 0.012), (_HX + 2.4, COMPACT_HOPPER_STOP_LINE_Y - 1.38, 0.032), SAFETY_AMBER_VISUAL
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        _bind_v6_assets(self)


@configclass
class TwoScoopTransferEnvCfg(WheelLoaderGranularFeasibility160EnvCfg):
    """Canonical two-scoop transfer task configuration (single canonical profile)."""

    scene: TwoScoopTransferSceneCfg = TwoScoopTransferSceneCfg(
        num_envs=1, env_spacing=24.0, replicate_physics=True, clone_in_fabric=True
    )
    episode_length_s = EPISODE_LENGTH_S
    particle_count = PARTICLE_COUNT
    target_cycles = TARGET_CYCLES
    # Allow full high-dump boom clearance above the 0.95 m hopper rim and dumped pile
    # while staying well inside the physical boom_lift_joint limit [-0.175, 0.960].
    boom_target_range = (-0.17, 0.65)

    # Canonical apron profile: 4 / 14 / 24 deg bed + 38 deg steel side cheeks.
    transfer_apron_v1 = True
    steeper_transfer_apron = True
    side_cheek_apron = True
    raised_pickup_apron = False
    gravity_funnel_apron = False

    # Frozen two-trip acceptance thresholds (Trip 1: 6/5/4, Trip 2: 4/2/2).
    cycle_minimum_success_cubes = (6, 4)
    cycle_minimum_delivered_cubes = (5, 2)
    cycle_maximum_residual_particles = (4, 2)
    maximum_out_of_bounds_particles = 0

    # Provenance & contract lock.
    frozen_scene_profile = FROZEN_SCENE_PROFILE
    frozen_asset_profile = FROZEN_ASSET_PROFILE
    frozen_contract_sha256 = frozen_contract_sha256()


__all__ = [
    "TwoScoopTransferEnvCfg",
    "TwoScoopTransferSceneCfg",
]
