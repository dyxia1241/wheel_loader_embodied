"""Reusable scene configuration for mobile wheel-loader cube scooping."""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import (
    ArticulationCfg,
    AssetBaseCfg,
    RigidObjectCfg,
    RigidObjectCollectionCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from .mobile_asset_paths import (
    PAYLOAD_URDF,
    ROBOT_URDF,
    require_preconverted_assets,
)


MOBILE_USD_PATH, PAYLOAD_USD_PATH = require_preconverted_assets()

PILE_CUBE_SIDE_M = 0.50
PILE_CUBE_MASS_KG = 28.0
LOADING_RAMP_CENTER = (7.40, 0.0, 0.045)
LOADING_RAMP_PITCH_RAD = -0.05
LOADING_RAMP_SIZE = (3.40, 2.30, 0.08)


def _ramp_top_z(x_position: float) -> float:
    """Approximate the support height of the shallow loading ramp."""
    return (
        LOADING_RAMP_CENTER[2]
        - (x_position - LOADING_RAMP_CENTER[0]) * math.sin(LOADING_RAMP_PITCH_RAD)
        + 0.5 * LOADING_RAMP_SIZE[2] * math.cos(LOADING_RAMP_PITCH_RAD)
    )


def _pile_level_z(x_position: float, level: int) -> float:
    # The rounded proxy is 0.47 m tall. A 0.50 m level spacing preserves the
    # visible block layout while leaving a small settling allowance.
    return _ramp_top_z(x_position) + 0.235 + 0.50 * level

# A compact three-level pile. The nearest face is ahead of the lowered bucket,
# leaving room for a short drive-in phase before contact.
PILE_CUBE_POSITIONS = tuple(
    [(x, y, _pile_level_z(x, 0)) for x in (7.00, 7.52, 8.04) for y in (-0.78, -0.26, 0.26, 0.78)]
    + [(x, y, _pile_level_z(x, 1)) for x in (7.26, 7.78) for y in (-0.52, 0.0, 0.52)]
    + [(7.52, y, _pile_level_z(7.52, 2)) for y in (-0.26, 0.26)]
)
PILE_CUBE_COUNT = len(PILE_CUBE_POSITIONS)
PILE_CUBE_LEVELS = (0,) * 12 + (1,) * 6 + (2,) * 2

GROUND_MATERIAL = sim_utils.RigidBodyMaterialCfg(
    static_friction=0.95,
    dynamic_friction=0.80,
    restitution=0.01,
)
CUBE_MATERIAL = sim_utils.RigidBodyMaterialCfg(
    static_friction=0.12,
    dynamic_friction=0.08,
    restitution=0.02,
)
PAYLOAD_SPAWN_CFG = sim_utils.UsdFileCfg(
    usd_path=str(PAYLOAD_USD_PATH),
    make_uninstanceable=True,
    rigid_props=sim_utils.RigidBodyPropertiesCfg(
        linear_damping=0.08,
        angular_damping=0.12,
        max_depenetration_velocity=1.0,
    ),
    collision_props=sim_utils.CollisionPropertiesCfg(),
    physics_material=CUBE_MATERIAL,
)


def _cube_cfg(index: int, position: tuple[float, float, float]) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/PayloadCube_{index:02d}",
        spawn=PAYLOAD_SPAWN_CFG,
        init_state=RigidObjectCfg.InitialStateCfg(pos=position),
    )


MOBILE_WHEEL_LOADER_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/WheelLoader",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(MOBILE_USD_PATH),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=12,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.82),
        joint_pos={
            ".*_wheel_joint": 0.0,
            "articulation_joint": 0.0,
            "boom_lift_joint": -0.17,
            "bucket_tilt_joint": 0.58,
        },
    ),
    actuators={
        "wheel_drive": ImplicitActuatorCfg(
            joint_names_expr=[".*_wheel_joint"],
            joint_effort_limit=25000.0,
            joint_velocity_limit=12.0,
            stiffness=0.0,
            damping=8000.0,
        ),
        "articulated_steering": ImplicitActuatorCfg(
            joint_names_expr=["articulation_joint"],
            joint_effort_limit=50000.0,
            joint_velocity_limit=1.0,
            stiffness=100000.0,
            damping=10000.0,
        ),
        "boom": ImplicitActuatorCfg(
            joint_names_expr=["boom_lift_joint"],
            joint_effort_limit=80000.0,
            joint_velocity_limit=0.3,
            stiffness=1000000.0,
            damping=100000.0,
        ),
        "bucket": ImplicitActuatorCfg(
            joint_names_expr=["bucket_tilt_joint"],
            joint_effort_limit=40000.0,
            joint_velocity_limit=0.4,
            stiffness=500000.0,
            damping=50000.0,
        ),
    },
)


@configclass
class MobileCubeScoopSceneCfg(InteractiveSceneCfg):
    """One mobile loader facing a deterministic pile of large rigid cubes."""

    ground = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.GroundPlaneCfg(
            size=(24.0, 18.0),
            color=(0.18, 0.20, 0.23),
            physics_material=GROUND_MATERIAL,
        ),
    )
    loading_ramp = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/LoadingRamp",
        spawn=sim_utils.CuboidCfg(
            size=LOADING_RAMP_SIZE,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.55,
                dynamic_friction=0.45,
                restitution=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.16, 0.18, 0.20),
                roughness=0.84,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=LOADING_RAMP_CENTER,
            rot=(0.9996875, 0.0, -0.0249974, 0.0),
        ),
    )
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=1650.0, color=(0.82, 0.86, 0.92)),
    )
    key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        spawn=sim_utils.DistantLightCfg(
            intensity=900.0,
            color=(1.0, 0.88, 0.72),
            angle=2.5,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.8660, 0.0, 0.5, 0.0)),
    )
    loader = MOBILE_WHEEL_LOADER_CFG
    payload_cubes = RigidObjectCollectionCfg(
        rigid_objects={
            f"cube_{index:02d}": _cube_cfg(index, position)
            for index, position in enumerate(PILE_CUBE_POSITIONS)
        }
    )


__all__ = [
    "MOBILE_USD_PATH",
    "MOBILE_WHEEL_LOADER_CFG",
    "MobileCubeScoopSceneCfg",
    "PAYLOAD_URDF",
    "PAYLOAD_SPAWN_CFG",
    "PAYLOAD_USD_PATH",
    "PILE_CUBE_COUNT",
    "PILE_CUBE_LEVELS",
    "PILE_CUBE_MASS_KG",
    "PILE_CUBE_POSITIONS",
    "PILE_CUBE_SIDE_M",
    "ROBOT_URDF",
]
