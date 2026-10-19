#!/usr/bin/env python3
"""Headless smoke test for the fixed-base wheel-loader manipulation scene."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Run the fixed-base wheel-loader scene headlessly.")
parser.add_argument("--steps", type=int, default=2400, help="Number of physics steps before clean shutdown.")
parser.add_argument("--dt", type=float, default=1.0 / 120.0, help="Physics time step in seconds.")
parser.add_argument("--report", type=Path, default=None, help="Optional JSON report path.")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cuda:0", enable_cameras=False)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import psutil
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass


PROJECT_ROOT = Path(__file__).resolve().parents[2]
USD_ROOT = PROJECT_ROOT / "isaaclab" / "assets" / "usd"
REPORT_PATH = args_cli.report or PROJECT_ROOT / "isaaclab" / "logs" / "headless_smoke.json"


def find_robot_usd() -> Path:
    candidates = sorted(USD_ROOT.rglob("wheel_loader.usd*"))
    if not candidates:
        raise FileNotFoundError(f"No converted wheel_loader USD under {USD_ROOT}. Run build_assets.sh first.")
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)


ROBOT_USD = find_robot_usd()


WHEEL_LOADER_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/WheelLoader",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(ROBOT_USD),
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
            "boom_lift_joint": -0.12,
            "bucket_tilt_joint": -0.45,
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


MATERIAL = sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.7, restitution=0.05)


@configclass
class FixedOperationSceneCfg(InteractiveSceneCfg):
    """One fixed loader, a ground plane, and two low-cost rigid material proxies."""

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
            size=(0.35, 0.35, 0.35),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=20.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=MATERIAL,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.24, 0.08)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(5.85, -0.27, 0.19)),
    )
    sphere = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/MaterialSphere",
        spawn=sim_utils.SphereCfg(
            radius=0.19,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=18.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=MATERIAL,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.16, 0.38, 0.72)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(5.85, 0.27, 0.20)),
    )


def smoothstep(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def scripted_targets(progress: float) -> tuple[float, float]:
    """A conservative lower/curl/lift/dump/return cycle for smoke testing."""
    keyframes = (
        (0.00, -0.12, -0.45),
        (0.15, -0.12, -0.72),
        (0.45, 0.58, -0.72),
        (0.65, 0.58, 0.55),
        (0.90, -0.12, -0.45),
        (1.00, -0.12, -0.45),
    )
    for (t0, b0, k0), (t1, b1, k1) in zip(keyframes, keyframes[1:]):
        if progress <= t1:
            alpha = smoothstep((progress - t0) / (t1 - t0))
            return b0 + alpha * (b1 - b0), k0 + alpha * (k1 - k0)
    return keyframes[-1][1], keyframes[-1][2]


def reset_scene(scene: InteractiveScene) -> None:
    loader = scene["loader"]
    root_pose = loader.data.default_root_pose.torch.clone()
    root_pose[:, :3] += scene.env_origins
    loader.write_root_pose_to_sim_index(root_pose=root_pose)
    loader.write_root_velocity_to_sim_index(root_velocity=loader.data.default_root_vel.torch.clone())
    loader.write_joint_position_to_sim_index(position=loader.data.default_joint_pos.torch.clone())
    loader.write_joint_velocity_to_sim_index(velocity=loader.data.default_joint_vel.torch.clone())

    for name in ("block", "sphere"):
        obj = scene[name]
        pose = obj.data.default_root_pose.torch.clone()
        pose[:, :3] += scene.env_origins
        obj.write_root_pose_to_sim_index(root_pose=pose)
        obj.write_root_velocity_to_sim_index(root_velocity=obj.data.default_root_vel.torch.clone())
    scene.reset()


def main() -> None:
    if args_cli.steps < 1:
        raise ValueError("--steps must be positive")

    sim_cfg = sim_utils.SimulationCfg(dt=args_cli.dt, render_interval=4, device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    scene = InteractiveScene(FixedOperationSceneCfg(num_envs=1, env_spacing=12.0))
    sim.reset()
    reset_scene(scene)

    loader = scene["loader"]
    boom_ids, _ = loader.find_joints(["boom_lift_joint"])
    bucket_ids, _ = loader.find_joints(["bucket_tilt_joint"])
    targets = loader.data.default_joint_pos.torch.clone()
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    start = time.perf_counter()

    for step in range(args_cli.steps):
        if not simulation_app.is_running():
            break
        boom_target, bucket_target = scripted_targets(step / max(args_cli.steps - 1, 1))
        targets[:, boom_ids] = boom_target
        targets[:, bucket_ids] = bucket_target
        loader.set_joint_position_target_index(target=targets)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(args_cli.dt)
        peak_rss = max(peak_rss, process.memory_info().rss)

    elapsed = time.perf_counter() - start
    joint_pos = loader.data.joint_pos.torch[0]
    if not torch.isfinite(joint_pos).all():
        raise RuntimeError("Non-finite joint state detected")

    boom_error = abs(float(joint_pos[boom_ids[0]].item()) - float(targets[0, boom_ids[0]].item()))
    bucket_error = abs(float(joint_pos[bucket_ids[0]].item()) - float(targets[0, bucket_ids[0]].item()))
    if boom_error > 0.03 or bucket_error > 0.03:
        raise RuntimeError(
            f"Final tracking error too large: boom={boom_error:.4f} rad, bucket={bucket_error:.4f} rad"
        )

    object_positions = {
        name: [round(float(value), 6) for value in scene[name].data.root_pos_w.torch[0].cpu().tolist()]
        for name in ("block", "sphere")
    }

    report = {
        "status": "passed",
        "headless": bool(args_cli.headless),
        "device": args_cli.device,
        "steps": args_cli.steps,
        "physics_dt": args_cli.dt,
        "wall_seconds": round(elapsed, 3),
        "steps_per_second": round(args_cli.steps / max(elapsed, 1.0e-9), 2),
        "peak_process_rss_gib": round(peak_rss / (1024**3), 3),
        "robot_usd": str(ROBOT_USD),
        "joint_names": loader.joint_names,
        "final_joint_position": [round(float(value), 6) for value in joint_pos.cpu().tolist()],
        "final_tracking_error_rad": {
            "boom_lift_joint": round(boom_error, 6),
            "bucket_tilt_joint": round(bucket_error, 6),
        },
        "object_final_position": object_positions,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("HEADLESS_SMOKE_PASS " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
