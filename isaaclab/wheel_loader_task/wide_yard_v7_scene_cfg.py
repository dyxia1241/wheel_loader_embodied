"""Isaac Lab scene configuration for V7 Wide-Yard Fine-Gravel Scooping.

Completely standalone from frozen V6 two_scoop_v6 scenes:
- 8.40 m wide 3-sided concrete quarry bay (~3x bucket width) with flat hardened floor
- Reuses V6 thin-wedge bucket loader USD (1.8 cm blade, industrial PBR, zero toe rib)
- Spawns N (400 / 600 / 800 / 1000) fine 3-variant quarry gravel convex hulls (11.5-14.5 cm)
- Includes compact side receiving hopper and realistic quarry PBR lighting
"""

from __future__ import annotations

from copy import deepcopy
import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics.physx_manager_cfg import PhysxCfg

from .two_scoop_asset_paths import require_two_scoop_loader_asset
from .two_scoop_transfer_env_cfg import (
    BUNKER_CONCRETE_VISUAL,
    BUNKER_COPING_VISUAL,
    BUNKER_DECK_STEEL_VISUAL,
    HOPPER_FLOOR_LINER_VISUAL,
    HOPPER_STEEL_VISUAL,
    QUARRY_ASPHALT_VISUAL,
    QUARRY_BERM_VISUAL,
    QUARRY_CURB_CONCRETE_VISUAL,
    QUARRY_EARTH_VISUAL,
    SAFETY_AMBER_VISUAL,
    _sun_quat_xyzw,
)
from .wheel_loader_granular_multicycle_scene_cfg import (
    GRANULAR_WHEEL_LOADER_CFG,
    GRANULAR_YARD_MATERIAL,
)
from .wide_yard_v7_assets import (
    GRAVEL_VARIANTS,
    ensure_v7_gravel_assets,
    ensure_v7_quarry_loader_asset,
)
from .wide_yard_v7_layout import (
    BAY_BACK_X_M,
    BAY_FRONT_X_M,
    BAY_INNER_HALF_WIDTH_M,
    BAY_WALL_HEIGHT_M,
    BAY_WALL_THICKNESS_M,
    HOPPER_CENTER_XY,
    HOPPER_INNER_SIZE_XY,
    HOPPER_WALL_HEIGHT_M,
    HOPPER_WALL_THICKNESS_M,
    LOADER_DEFAULT_SPAWN_POS,
    PileMode,
    generate_pile_positions,
    wide_bay_wall_specs,
)


V7_GRAVEL_PHYSICS_MATERIAL = sim_utils.RigidBodyMaterialCfg(
    static_friction=0.82,
    dynamic_friction=0.68,
    restitution=0.01,
)

V7_BAY_FLOOR_MATERIAL = sim_utils.RigidBodyMaterialCfg(
    static_friction=0.72,
    dynamic_friction=0.58,
    restitution=0.01,
)

V7_BAY_WALL_MATERIAL = sim_utils.RigidBodyMaterialCfg(
    static_friction=0.55,
    dynamic_friction=0.45,
    restitution=0.01,
)


def make_v7_sim_cfg(
    *,
    dt: float = 1.0 / 120.0,
    render_interval: int = 12,
    device: str = "cuda:0",
    high_particle_budget: bool = True,
) -> SimulationCfg:
    """Create tuned GPU PhysX SimulationCfg for 400-1000 fine rigid rocks x multi-env."""
    physx = PhysxCfg(
        solver_type=1,  # TGS solver for rock-solid dense pile stacking
        enable_stabilization=False,
        bounce_threshold_velocity=0.25,
        friction_offset_threshold=0.025,
        friction_correlation_distance=0.015,
        gpu_max_rigid_contact_count=2**23 if high_particle_budget else 2**22,
        gpu_max_rigid_patch_count=2**20 if high_particle_budget else 5 * 2**16,
        gpu_found_lost_pairs_capacity=2**22 if high_particle_budget else 2**21,
        gpu_found_lost_aggregate_pairs_capacity=2**25,
        gpu_total_aggregate_pairs_capacity=2**22 if high_particle_budget else 2**21,
        gpu_collision_stack_size=2**27 if high_particle_budget else 2**26,
    )
    return SimulationCfg(
        dt=dt,
        render_interval=render_interval,
        device=device,
        physics=physx,
        physics_material=GRANULAR_YARD_MATERIAL,
    )


def _static_box_cfg(
    prim_name: str,
    size: tuple[float, float, float],
    pos: tuple[float, float, float],
    visual: sim_utils.PreviewSurfaceCfg,
    physics_material: sim_utils.RigidBodyMaterialCfg | None = None,
) -> AssetBaseCfg:
    spawn_kwargs: dict = {
        "size": size,
        "visual_material": visual,
    }
    if physics_material is not None:
        spawn_kwargs["collision_props"] = sim_utils.CollisionPropertiesCfg()
        spawn_kwargs["physics_material"] = physics_material
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
        spawn=sim_utils.CuboidCfg(**spawn_kwargs),
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
    )


def build_gravel_collection_cfg(
    particle_count: int,
    *,
    pile_mode: PileMode = "center_mound",
    seed: int = 42,
) -> RigidObjectCollectionCfg:
    """Build a vectorized RigidObjectCollectionCfg with 3 natural quarry rock variants."""
    gravel_usds = ensure_v7_gravel_assets()
    positions = generate_pile_positions(
        particle_count,
        mode=pile_mode,
        seed=seed,
    )
    # Deterministic orientation & 3-variant gravel mix so the pile looks organically crushed.
    variant_spawns: list[sim_utils.UsdFileCfg] = []
    for spec in GRAVEL_VARIANTS:
        variant_spawns.append(
            sim_utils.UsdFileCfg(
                usd_path=str(gravel_usds[spec.name]),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    linear_damping=0.14,
                    angular_damping=1.10,
                    max_depenetration_velocity=0.65,
                    solver_position_iteration_count=4,
                    solver_velocity_iteration_count=0,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(
                    contact_offset=0.008,
                    rest_offset=0.0,
                ),
                physics_material=V7_GRAVEL_PHYSICS_MATERIAL,
            )
        )

    rigid_objects: dict[str, RigidObjectCfg] = {}
    # Deterministic uniform SO(3) orientation per rock (Shoemake method) to break grid stripes
    # and produce realistic granular interlocking / angle of repose.
    for idx, (px, py, pz) in enumerate(positions):
        # Mix ratio: 38% sandstone, 38% granite, 24% basalt.
        mod = idx % 25
        if mod < 10:
            v_idx = 0
        elif mod < 19:
            v_idx = 1
        else:
            v_idx = 2
        u1 = ((idx * 0.61803398875 + 0.13) % 1.0)
        u2 = ((idx * 0.75487766625 + 0.37) % 1.0) * (2.0 * math.pi)
        u3 = ((idx * 0.56984029099 + 0.71) % 1.0) * (2.0 * math.pi)
        s1 = math.sqrt(1.0 - u1)
        s2 = math.sqrt(u1)
        rot_wxyz = (
            s2 * math.cos(u3),
            s1 * math.sin(u2),
            s1 * math.cos(u2),
            s2 * math.sin(u3),
        )
        rigid_objects[f"rock_{idx:04d}"] = RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Gravel_{idx:04d}",
            spawn=deepcopy(variant_spawns[v_idx]),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(px, py, pz),
                rot=rot_wxyz,
            ),
        )
    return RigidObjectCollectionCfg(rigid_objects=rigid_objects)


def build_wide_yard_v7_scene_cfg(
    *,
    num_envs: int = 1,
    particle_count: int = 600,
    pile_mode: PileMode = "center_mound",
    seed: int = 42,
    env_spacing: float = 34.0,
    replicate_physics: bool = True,
    clone_in_fabric: bool = True,
    use_quarry_spill_guard_bucket: bool = False,
) -> WideYardV7SceneCfg:
    """Construct a complete V7 wide-yard InteractiveSceneCfg ready for SimulationContext."""
    loader_usd = (
        ensure_v7_quarry_loader_asset()
        if use_quarry_spill_guard_bucket
        else require_two_scoop_loader_asset()
    )
    loader_cfg = deepcopy(GRANULAR_WHEEL_LOADER_CFG)
    loader_cfg.spawn.usd_path = str(loader_usd)
    loader_cfg.init_state.pos = LOADER_DEFAULT_SPAWN_POS
    # V7 quarry bucket holds 600-1000 kg of fractured rock (~15x V5's 50 kg load).
    # Upgrade hydraulic breakout/lift limits on the isolated V7 copy only (V6 untouched).
    loader_cfg.actuators["bucket"].joint_effort_limit = 160000.0
    loader_cfg.actuators["bucket"].joint_velocity_limit = 0.65
    loader_cfg.actuators["boom"].joint_effort_limit = 140000.0
    loader_cfg.actuators["boom"].joint_velocity_limit = 0.40

    cfg = WideYardV7SceneCfg(
        num_envs=num_envs,
        env_spacing=env_spacing,
        replicate_physics=replicate_physics,
        clone_in_fabric=clone_in_fabric,
    )
    cfg.loader = loader_cfg
    cfg.gravel = build_gravel_collection_cfg(
        particle_count,
        pile_mode=pile_mode,
        seed=seed,
    )
    return cfg


_WALLS = wide_bay_wall_specs()
_HX, _HY = HOPPER_CENTER_XY
_HL, _HW = HOPPER_INNER_SIZE_XY
_HH = HOPPER_WALL_HEIGHT_M
_HT = HOPPER_WALL_THICKNESS_M


@configclass
class WideYardV7SceneCfg(InteractiveSceneCfg):
    """8.40 m wide industrial quarry bay + V6 loader + fine gravel collection + side hopper."""

    ground = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.GroundPlaneCfg(
            size=(240.0, 240.0),
            color=(0.16, 0.135, 0.11),
            physics_material=GRANULAR_YARD_MATERIAL,
        ),
    )
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=700.0, color=(0.76, 0.85, 0.98)),
    )
    key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        spawn=sim_utils.DistantLightCfg(
            intensity=2700.0,
            color=(1.0, 0.94, 0.84),
            angle=1.5,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(rot=_sun_quat_xyzw(135.0, 42.0)),
    )

    # Visual quarry workpad & earth surround (non-colliding visuals; GroundPlane owns z=0).
    # Placed +1.5 mm above z=0 so the industrial earth & asphalt cleanly cover the default
    # Isaac checker plane without interfering with PhysX ground contacts.
    quarry_earth = _static_box_cfg(
        "QuarryEarth", (180.0, 180.0, 0.003), (4.0, -2.0, 0.0015), QUARRY_EARTH_VISUAL
    )
    work_pad = _static_box_cfg(
        "WorkPad", (32.0, 32.0, 0.004), (5.0, -2.0, 0.004), QUARRY_ASPHALT_VISUAL
    )

    # 8.40 m wide 3-sided concrete quarry bay (physical retaining walls + steel wear pad).
    bay_floor_visual = _static_box_cfg(
        "BayFloorWearPad",
        (BAY_BACK_X_M - BAY_FRONT_X_M + 0.8, 2.0 * BAY_INNER_HALF_WIDTH_M, 0.010),
        (0.5 * (BAY_FRONT_X_M + BAY_BACK_X_M) - 0.4, 0.0, 0.005),
        BUNKER_DECK_STEEL_VISUAL,
    )
    bay_back_wall = _static_box_cfg(
        "BayBackWall",
        _WALLS["bay_back_wall"]["size"],
        _WALLS["bay_back_wall"]["pos"],
        BUNKER_CONCRETE_VISUAL,
        V7_BAY_WALL_MATERIAL,
    )
    bay_left_wall = _static_box_cfg(
        "BayLeftWall",
        _WALLS["bay_left_wall"]["size"],
        _WALLS["bay_left_wall"]["pos"],
        BUNKER_CONCRETE_VISUAL,
        V7_BAY_WALL_MATERIAL,
    )
    bay_right_wall = _static_box_cfg(
        "BayRightWall",
        _WALLS["bay_right_wall"]["size"],
        _WALLS["bay_right_wall"]["pos"],
        BUNKER_CONCRETE_VISUAL,
        V7_BAY_WALL_MATERIAL,
    )
    # Concrete coping caps + yellow entry guide posts on the wide bay entrance.
    bay_cap_back = _static_box_cfg(
        "BayCapBack",
        (BAY_WALL_THICKNESS_M + 0.08, 2.0 * BAY_INNER_HALF_WIDTH_M + 2.0 * BAY_WALL_THICKNESS_M + 0.08, 0.08),
        (BAY_BACK_X_M + 0.5 * BAY_WALL_THICKNESS_M, 0.0, BAY_WALL_HEIGHT_M + 0.04),
        BUNKER_COPING_VISUAL,
    )
    bay_cap_left = _static_box_cfg(
        "BayCapLeft",
        (BAY_BACK_X_M - BAY_FRONT_X_M + 0.08, BAY_WALL_THICKNESS_M + 0.08, 0.08),
        (0.5 * (BAY_FRONT_X_M + BAY_BACK_X_M), BAY_INNER_HALF_WIDTH_M + 0.5 * BAY_WALL_THICKNESS_M, BAY_WALL_HEIGHT_M + 0.04),
        BUNKER_COPING_VISUAL,
    )
    bay_cap_right = _static_box_cfg(
        "BayCapRight",
        (BAY_BACK_X_M - BAY_FRONT_X_M + 0.08, BAY_WALL_THICKNESS_M + 0.08, 0.08),
        (0.5 * (BAY_FRONT_X_M + BAY_BACK_X_M), -(BAY_INNER_HALF_WIDTH_M + 0.5 * BAY_WALL_THICKNESS_M), BAY_WALL_HEIGHT_M + 0.04),
        BUNKER_COPING_VISUAL,
    )
    bay_entry_line = _static_box_cfg(
        "BayEntryMarker",
        (0.14, 2.0 * BAY_INNER_HALF_WIDTH_M, 0.012),
        (BAY_FRONT_X_M - 0.10, 0.0, 0.006),
        SAFETY_AMBER_VISUAL,
    )
    bay_berm_back = _static_box_cfg(
        "QuarryBermBack", (6.0, 38.0, 2.6), (22.0, 0.0, 1.3), QUARRY_BERM_VISUAL
    )

    # Compact industrial slate-steel receiving hopper to the right-front side.
    hopper_floor = _static_box_cfg(
        "HopperFloor",
        (_HL, _HW, 0.08),
        (_HX, _HY, 0.04),
        HOPPER_FLOOR_LINER_VISUAL,
        V7_BAY_FLOOR_MATERIAL,
    )
    hopper_wall_pos_x = _static_box_cfg(
        "HopperWallPosX",
        (_HT, _HW + 2.0 * _HT, _HH),
        (_HX + 0.5 * (_HL + _HT), _HY, 0.5 * _HH),
        HOPPER_STEEL_VISUAL,
        V7_BAY_WALL_MATERIAL,
    )
    hopper_wall_neg_x = _static_box_cfg(
        "HopperWallNegX",
        (_HT, _HW + 2.0 * _HT, _HH),
        (_HX - 0.5 * (_HL + _HT), _HY, 0.5 * _HH),
        HOPPER_STEEL_VISUAL,
        V7_BAY_WALL_MATERIAL,
    )
    hopper_wall_pos_y = _static_box_cfg(
        "HopperWallPosY",
        (_HL, _HT, _HH),
        (_HX, _HY + 0.5 * (_HW + _HT), 0.5 * _HH),
        HOPPER_STEEL_VISUAL,
        V7_BAY_WALL_MATERIAL,
    )
    hopper_wall_neg_y = _static_box_cfg(
        "HopperWallNegY",
        (_HL, _HT, _HH),
        (_HX, _HY - 0.5 * (_HW + _HT), 0.5 * _HH),
        HOPPER_STEEL_VISUAL,
        V7_BAY_WALL_MATERIAL,
    )
    hopper_curb_stripe = _static_box_cfg(
        "HopperStopStripe",
        (_HL + 0.4, 0.14, 0.012),
        (_HX, _HY + 0.5 * _HW + 0.55, 0.006),
        SAFETY_AMBER_VISUAL,
    )

    loader = deepcopy(GRANULAR_WHEEL_LOADER_CFG)
    gravel: RigidObjectCollectionCfg = RigidObjectCollectionCfg(rigid_objects={})
