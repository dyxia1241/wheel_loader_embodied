"""Configuration for the fixed-base wheel-loader scoop-and-lift task."""

from __future__ import annotations

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass


PROJECT_ROOT = Path(__file__).resolve().parents[2]
USD_ROOT = PROJECT_ROOT / "isaaclab" / "assets" / "usd"


def _find_robot_usd() -> str:
    candidates = sorted(USD_ROOT.rglob("wheel_loader.usd*"))
    if not candidates:
        raise FileNotFoundError(
            f"No wheel-loader USD was found under {USD_ROOT}. Run isaaclab/scripts/build_assets.sh first."
        )
    # Isaac Sim's URDF importer may create a suffixed directory when rebuilding.
    # Always load the most recently generated root layer.
    return str(max(candidates, key=lambda path: path.stat().st_mtime_ns))


MATERIAL = sim_utils.RigidBodyMaterialCfg(
    static_friction=0.8,
    dynamic_friction=0.7,
    restitution=0.02,
)


WHEEL_LOADER_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/WheelLoader",
    spawn=sim_utils.UsdFileCfg(
        usd_path=_find_robot_usd(),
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
            "boom_lift_joint": -0.15,
            "bucket_tilt_joint": 0.50,
        },
    ),
    actuators={
        "fixed_chassis": ImplicitActuatorCfg(
            joint_names_expr=[".*_wheel_joint", "articulation_joint"],
            joint_effort_limit=100000.0,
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
class WheelLoaderScoopSceneCfg(InteractiveSceneCfg):
    """Assets used by every cloned task environment."""

    ground = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.GroundPlaneCfg(
            size=(20.0, 20.0),
            color=(0.22, 0.24, 0.27),
            physics_material=MATERIAL,
        ),
    )
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=1800.0, color=(0.85, 0.85, 0.85)),
    )
    loader = WHEEL_LOADER_CFG
    block = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/MaterialBlock",
        spawn=sim_utils.CuboidCfg(
            size=(0.26, 0.26, 0.26),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                linear_damping=0.1,
                angular_damping=0.2,
                max_depenetration_velocity=1.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=12.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=MATERIAL,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.24, 0.08)),
        ),
        # Resting near the rear half of the lowered bucket floor. A fixed base cannot
        # advance the cutting edge, so the initial condition represents material at
        # the bucket mouth after approach.
        init_state=RigidObjectCfg.InitialStateCfg(pos=(5.48, -0.22, 0.73)),
    )
    sphere = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/MaterialSphere",
        spawn=sim_utils.SphereCfg(
            radius=0.14,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                linear_damping=0.1,
                # Represents rolling resistance of a small solid material proxy.
                angular_damping=2.0,
                max_depenetration_velocity=1.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=10.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=MATERIAL,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.16, 0.38, 0.72)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(5.36, 0.22, 0.83)),
    )


@configclass
class WheelLoaderScoopEnvCfg(DirectRLEnvCfg):
    """Direct-workflow task for scooping and lifting two rigid objects from a fixed pose."""

    seed = 42
    decimation = 4
    episode_length_s = 16.0
    is_finite_horizon = True
    action_space = 2
    observation_space = 28
    state_space = 0
    ui_window_class_type = None

    sim: SimulationCfg = SimulationCfg(dt=1.0 / 120.0, render_interval=decimation)
    scene: WheelLoaderScoopSceneCfg = WheelLoaderScoopSceneCfg(
        num_envs=1,
        env_spacing=14.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )

    boom_joint_name = "boom_lift_joint"
    bucket_joint_name = "bucket_tilt_joint"
    bucket_body_name = "bucket_link"

    boom_target_range = (-0.16, 0.72)
    bucket_target_range = (-0.85, 0.55)
    object_xy_jitter = 0.025

    success_height = 0.90
    success_hold_s = 0.40
    bucket_local_x_range = (0.00, 1.60)
    bucket_local_abs_y_max = 0.80
    bucket_local_z_range = (-0.56, 0.45)

    proximity_reward_scale = 1.0
    containment_reward_scale = 2.0
    lift_reward_scale = 5.0
    success_reward = 25.0
    action_rate_penalty_scale = -0.02
    joint_velocity_penalty_scale = -0.002
    invalid_state_penalty = -10.0
