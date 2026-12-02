#!/usr/bin/env python3
"""Build and audit the V6 two-scoop loader (thin wedge, no toe rib/inner lip)
and chamfered-cube granule assets on CPU without launching Isaac Sim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ISAACLAB_DIR = Path(__file__).resolve().parents[1]
if str(ISAACLAB_DIR) not in sys.path:
    sys.path.insert(0, str(ISAACLAB_DIR))

from scripts.audit_granular_asset_geometry import audit as audit_bucket_geometry
from wheel_loader_task import granular_asset_paths as v5_paths
from wheel_loader_task import two_scoop_asset_paths as v6_paths
from wheel_loader_task.chamfered_granule_mesh import (
    ConvexMeshData,
    build_chamfered_cube_mesh,
    build_thin_cutting_wedge_mesh,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _define_usd_mesh(
    stage: Usd.Stage,
    prim_path,
    mesh_data: ConvexMeshData,
    *,
    collision: bool,
    purpose: str | None = None,
    material_path: str | None = None,
) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr([Gf.Vec3f(*pt) for pt in mesh_data.vertices])
    mesh.CreateFaceVertexCountsAttr([len(face) for face in mesh_data.faces])
    mesh.CreateFaceVertexIndicesAttr(
        [index for face in mesh_data.faces for index in face]
    )
    mesh.CreateSubdivisionSchemeAttr("none")
    low, high = mesh_data.bounding_box()
    mesh.CreateExtentAttr([Gf.Vec3f(*low), Gf.Vec3f(*high)])
    if purpose is not None:
        mesh.CreatePurposeAttr(purpose)
    if collision:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(
            "convexHull"
        )
    if material_path is not None:
        material = UsdShade.Material.Get(stage, material_path)
        if material:
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def _write_chamfered_granule_urdf(
    path: Path,
    collision_mesh: ConvexMeshData,
) -> Path:
    ixx, iyy, izz = collision_mesh.diagonal_inertia(v6_paths.GRANULE_MASS_KG)
    xml = f"""<?xml version="1.0"?>
<robot name="payload_granule_chamfered">
  <material name="dry_earth">
    <color rgba="0.62 0.44 0.28 1.0"/>
  </material>
  <link name="payload_granule">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="{v6_paths.GRANULE_MASS_KG:.4f}"/>
      <inertia ixx="{ixx:.7f}" iyy="{iyy:.7f}" izz="{izz:.7f}"
               ixy="0.0" ixz="0.0" iyz="0.0"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="../meshes/two_scoop_v6/{v6_paths.GRANULE_VISUAL_MESH_OBJ.name}"/>
      </geometry>
      <material name="dry_earth"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="../meshes/two_scoop_v6/{v6_paths.GRANULE_COLLISION_MESH_OBJ.name}"/>
      </geometry>
    </collision>
  </link>
</robot>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml, encoding="utf-8")
    return path


def _find_xacro() -> str | None:
    candidate = shutil.which("xacro")
    if candidate:
        return candidate
    for ros_path in ("/opt/ros/humble/bin/xacro", "/opt/ros/jazzy/bin/xacro"):
        if Path(ros_path).is_file():
            return ros_path
    return None


def _generate_source_meshes_and_urdfs() -> dict:
    wedge_mesh = build_thin_cutting_wedge_mesh(
        width_m=v6_paths.BUCKET_WIDTH_M,
        rear_thickness_m=v6_paths.WEDGE_REAR_THICKNESS_M,
        tip_thickness_m=v6_paths.WEDGE_TIP_THICKNESS_M,
        rear_seam_overlap_m=v6_paths.WEDGE_REAR_SEAM_OVERLAP_M,
    )
    granule_visual = build_chamfered_cube_mesh(
        v6_paths.GRANULE_VISUAL_HALF_EXTENT_M,
        v6_paths.GRANULE_VISUAL_CHAMFER_M,
        name="chamfered_granule_visual",
    )
    granule_collision = build_chamfered_cube_mesh(
        v6_paths.GRANULE_COLLISION_HALF_EXTENT_M,
        v6_paths.GRANULE_COLLISION_CHAMFER_M,
        name="chamfered_granule_collision",
    )

    wedge_mesh.write_obj(v6_paths.THIN_WEDGE_MESH_OBJ)
    granule_visual.write_obj(v6_paths.GRANULE_VISUAL_MESH_OBJ)
    granule_collision.write_obj(v6_paths.GRANULE_COLLISION_MESH_OBJ)
    _write_chamfered_granule_urdf(v6_paths.TWO_SCOOP_GRANULE_URDF, granule_collision)

    xacro_bin = _find_xacro()
    xacro_source = (
        v6_paths.PROJECT_ROOT
        / "src"
        / "wheel_loader_description"
        / "urdf"
        / "wheel_loader.urdf.xacro"
    )
    if xacro_bin is not None:
        v6_paths.TWO_SCOOP_LOADER_URDF.parent.mkdir(parents=True, exist_ok=True)
        xacro_args = [
            str(xacro_source),
            f"bucket_width:={v6_paths.BUCKET_WIDTH_M:.2f}",
            "bucket_lip_height:=0.0",
            "bucket_lip_collision_height:=0.0",
            "bucket_cutting_edge_length:=0.80",
            "bucket_cutting_edge_pitch:=-0.55",
            "bucket_cutting_edge_z:=-0.23",
            f"bucket_cutting_edge_thickness:={v6_paths.WEDGE_REAR_THICKNESS_M:.3f}",
            "bucket_toe_lip_height:=0.0",
            "bucket_toe_lip_collision_height:=0.0",
            "bucket_tilt_upper:=1.30",
            f"bucket_cutting_edge_mesh:=../meshes/two_scoop_v6/{v6_paths.THIN_WEDGE_MESH_OBJ.name}",
            "-o",
            str(v6_paths.TWO_SCOOP_LOADER_URDF),
        ]
        ros_setup = Path(xacro_bin).parents[1] / "setup.bash"
        if ros_setup.is_file():
            import shlex
            cmd = (
                f"source {shlex.quote(str(ros_setup))} && "
                f"{shlex.quote(xacro_bin)} "
                + " ".join(shlex.quote(arg) for arg in xacro_args)
            )
            subprocess.run(["bash", "-c", cmd], check=True)
        else:
            subprocess.run([xacro_bin, *xacro_args], check=True)

    return {
        "wedge_mesh": wedge_mesh,
        "granule_visual": granule_visual,
        "granule_collision": granule_collision,
        "xacro_generated": xacro_bin is not None,
    }


# Linear-space PBR material recipes for the V6 industrial loader and granules.
_LOADER_PBR_MATERIALS: dict[str, dict[str, object]] = {
    "construction_yellow": {
        "diffuse": (0.78, 0.40, 0.009),
        "metallic": 0.18,
        "roughness": 0.28,
        "clearcoat": 0.45,
        "clearcoatRoughness": 0.14,
    },
    "yellow": {
        "diffuse": (0.85, 0.45, 0.013),
        "metallic": 0.16,
        "roughness": 0.30,
        "clearcoat": 0.38,
        "clearcoatRoughness": 0.16,
    },
    "dark_yellow": {
        "diffuse": (0.48, 0.22, 0.006),
        "metallic": 0.22,
        "roughness": 0.35,
        "clearcoat": 0.25,
        "clearcoatRoughness": 0.20,
    },
    "graphite": {
        "diffuse": (0.032, 0.036, 0.042),
        "metallic": 0.58,
        "roughness": 0.44,
    },
    "black": {
        "diffuse": (0.015, 0.016, 0.018),
        "metallic": 0.15,
        "roughness": 0.72,
    },
    "tire_black": {
        "diffuse": (0.017, 0.018, 0.020),
        "metallic": 0.0,
        "roughness": 0.92,
    },
    "wheel_rim": {
        "diffuse": (0.68, 0.34, 0.008),
        "metallic": 0.36,
        "roughness": 0.32,
        "clearcoat": 0.30,
        "clearcoatRoughness": 0.18,
    },
    "hydraulic_body": {
        "diffuse": (0.024, 0.028, 0.035),
        "metallic": 0.72,
        "roughness": 0.28,
    },
    "chrome": {
        "diffuse": (0.82, 0.85, 0.88),
        "metallic": 0.96,
        "roughness": 0.08,
    },
    "bucket_steel": {
        "diffuse": (0.068, 0.074, 0.082),
        "metallic": 0.72,
        "roughness": 0.40,
    },
    "wear_steel": {
        "diffuse": (0.14, 0.16, 0.18),
        "metallic": 0.84,
        "roughness": 0.30,
    },
    "smoked_glass": {
        "diffuse": (0.012, 0.028, 0.045),
        "metallic": 0.05,
        "roughness": 0.05,
        "opacity": 0.52,
        "ior": 1.52,
    },
    "lamp_white": {
        "diffuse": (0.95, 0.90, 0.74),
        "metallic": 0.05,
        "roughness": 0.12,
        "emissive": (1.25, 1.12, 0.78),
    },
    "amber": {
        "diffuse": (0.95, 0.30, 0.01),
        "metallic": 0.05,
        "roughness": 0.15,
        "emissive": (1.45, 0.42, 0.02),
    },
    "signal_red": {
        "diffuse": (0.75, 0.02, 0.01),
        "metallic": 0.05,
        "roughness": 0.15,
        "emissive": (0.85, 0.02, 0.01),
    },
}

_GRANULE_PBR_MATERIALS: dict[str, dict[str, object]] = {
    "dry_earth": {
        # Natural matte crushed quarry limestone / sandstone aggregate.
        "diffuse": (0.24, 0.185, 0.13),
        "metallic": 0.0,
        "roughness": 0.90,
    },
}


def _patch_materials_usda(
    materials_usda: Path, recipes: dict[str, dict[str, object]]
) -> None:
    if not materials_usda.is_file():
        return
    stage = Usd.Stage.Open(str(materials_usda))
    if stage is None:
        return
    for name, spec in recipes.items():
        mat_prim = stage.GetPrimAtPath(f"/Materials/{name}")
        if not mat_prim.IsValid():
            continue
        if "diffuse" in spec:
            r, g, b = spec["diffuse"]
            mat_prim.CreateAttribute("inputs:diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(r, g, b)
            )
        if "metallic" in spec:
            mat_prim.CreateAttribute("inputs:metallic", Sdf.ValueTypeNames.Float).Set(
                float(spec["metallic"])
            )
        if "roughness" in spec:
            mat_prim.CreateAttribute("inputs:roughness", Sdf.ValueTypeNames.Float).Set(
                float(spec["roughness"])
            )
        if "opacity" in spec:
            mat_prim.CreateAttribute("inputs:opacity", Sdf.ValueTypeNames.Float).Set(
                float(spec["opacity"])
            )
        shader_prim = stage.GetPrimAtPath(f"/Materials/{name}/PreviewSurface")
        if shader_prim.IsValid():
            if "clearcoat" in spec:
                shader_prim.CreateAttribute("inputs:clearcoat", Sdf.ValueTypeNames.Float).Set(
                    float(spec["clearcoat"])
                )
            if "clearcoatRoughness" in spec:
                shader_prim.CreateAttribute(
                    "inputs:clearcoatRoughness", Sdf.ValueTypeNames.Float
                ).Set(float(spec["clearcoatRoughness"]))
            if "ior" in spec:
                shader_prim.CreateAttribute("inputs:ior", Sdf.ValueTypeNames.Float).Set(
                    float(spec["ior"])
                )
            if "emissive" in spec:
                er, eg, eb = spec["emissive"]
                shader_prim.CreateAttribute(
                    "inputs:emissiveColor", Sdf.ValueTypeNames.Color3f
                ).Set(Gf.Vec3f(er, eg, eb))
    stage.GetRootLayer().Save()


def _bind_material(stage: Usd.Stage, prim: Usd.Prim, material_path: str) -> None:
    material = UsdShade.Material.Get(stage, material_path)
    if material:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def _define_visual_cube(
    stage: Usd.Stage,
    parent_path: Sdf.Path,
    name: str,
    size: tuple[float, float, float],
    pos: tuple[float, float, float],
    material_name: str,
    rot_wxyz: tuple[float, float, float, float] | None = None,
) -> UsdGeom.Cube:
    cube = UsdGeom.Cube.Define(stage, parent_path.AppendChild(name))
    cube.CreateSizeAttr(1.0)
    cube.CreateExtentAttr([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)])
    xform = UsdGeom.Xformable(cube)
    xform.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if rot_wxyz is not None:
        w, x, y, z = rot_wxyz
        xform.AddOrientOp().Set(Gf.Quatf(w, x, y, z))
    xform.AddScaleOp().Set(Gf.Vec3f(*size))
    _bind_material(stage, cube.GetPrim(), f"/wheel_loader/Materials/{material_name}")
    return cube


def _define_visual_cylinder(
    stage: Usd.Stage,
    parent_path: Sdf.Path,
    name: str,
    radius: float,
    height: float,
    pos: tuple[float, float, float],
    material_name: str,
    axis: str = "Z",
    rot_wxyz: tuple[float, float, float, float] | None = None,
) -> UsdGeom.Cylinder:
    cyl = UsdGeom.Cylinder.Define(stage, parent_path.AppendChild(name))
    cyl.CreateRadiusAttr(radius)
    cyl.CreateHeightAttr(height)
    cyl.CreateAxisAttr(axis)
    half_h = 0.5 * height
    if axis == "X":
        ext = (half_h, radius, radius)
    elif axis == "Y":
        ext = (radius, half_h, radius)
    else:
        ext = (radius, radius, half_h)
    cyl.CreateExtentAttr([Gf.Vec3f(-ext[0], -ext[1], -ext[2]), Gf.Vec3f(*ext)])
    xform = UsdGeom.Xformable(cyl)
    xform.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if rot_wxyz is not None:
        w, x, y, z = rot_wxyz
        xform.AddOrientOp().Set(Gf.Quatf(w, x, y, z))
    _bind_material(stage, cyl.GetPrim(), f"/wheel_loader/Materials/{material_name}")
    return cyl


def _define_visual_side_shroud(
    stage: Usd.Stage,
    parent_path: Sdf.Path,
    name: str,
    y_center: float,
    thickness: float,
    material_name: str,
) -> UsdGeom.Mesh:
    """Create a pure-visual tapered steel cheek shroud connecting bucket side to cutting wedge."""
    y0 = y_center - 0.5 * thickness
    y1 = y_center + 0.5 * thickness
    # Profile matches bucket side wall (x=1.45, z=-0.47..+0.02) tapered to wedge tip (x=2.21, z=-0.05..+0.03).
    profile = (
        (1.45, -0.47),
        (2.21, -0.055),
        (2.21, 0.025),
        (1.45, 0.04),
    )
    points = [Gf.Vec3f(x, y0, z) for x, z in profile] + [
        Gf.Vec3f(x, y1, z) for x, z in profile
    ]
    mesh = UsdGeom.Mesh.Define(stage, parent_path.AppendChild(name))
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
    mesh.CreateFaceVertexIndicesAttr(
        [
            0, 1, 2, 3,
            7, 6, 5, 4,
            0, 4, 5, 1,
            1, 5, 6, 2,
            2, 6, 7, 3,
            3, 7, 4, 0,
        ]
    )
    mesh.CreateSubdivisionSchemeAttr("none")
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    mesh.CreateExtentAttr(
        [Gf.Vec3f(min(xs), min(ys), min(zs)), Gf.Vec3f(max(xs), max(ys), max(zs))]
    )
    _bind_material(stage, mesh.GetPrim(), f"/wheel_loader/Materials/{material_name}")
    return mesh


def _apply_loader_visual_details(stage: Usd.Stage) -> None:
    """Add pure visual-only industrial loader details (zero physics/collision impact)."""
    base = stage.GetPrimAtPath("/wheel_loader/Geometry/base_link")
    front = stage.GetPrimAtPath("/wheel_loader/Geometry/base_link/front_chassis_link")
    boom = stage.GetPrimAtPath("/wheel_loader/Geometry/base_link/front_chassis_link/boom_link")
    bucket = stage.GetPrimAtPath(
        "/wheel_loader/Geometry/base_link/front_chassis_link/boom_link/bucket_link"
    )
    if not (base.IsValid() and front.IsValid() and boom.IsValid() and bucket.IsValid()):
        return

    # Hide stray tiny visual marker prims and inverted URDF boom cylinder visuals (zero collision).
    for stray_path in (
        front.GetPath().AppendChild("cylinder"),
        base.GetPath().AppendChild("box_24"),
        base.GetPath().AppendChild("cylinder_4"),
        boom.GetPath().AppendChild("cylinder_2"),
        boom.GetPath().AppendChild("cylinder_3"),
        boom.GetPath().AppendChild("cylinder_4"),
        boom.GetPath().AppendChild("cylinder_5"),
        boom.GetPath().AppendChild("box_4"),
    ):
        stray = stage.GetPrimAtPath(stray_path)
        if stray.IsValid() and not stray.HasAPI(UsdPhysics.CollisionAPI):
            stray.SetActive(False)

    # 1) Bucket: forged dark-steel side cheeks, tapered side shrouds, top rock-guard grille, and back ribs.
    for side_box in ("box_2", "box_3", "box_4", "box_5"):
        prim = stage.GetPrimAtPath(bucket.GetPath().AppendChild(side_box))
        if prim.IsValid() and not prim.HasAPI(UsdPhysics.CollisionAPI):
            _bind_material(stage, prim, "/wheel_loader/Materials/bucket_steel")
    bp = bucket.GetPath()
    _define_visual_cube(stage, bp, "vis_spill_guard_top", (0.08, 2.66, 0.065), (0.12, 0.0, 0.56), "bucket_steel")
    for idx, gy in enumerate((-1.22, -0.74, -0.25, 0.25, 0.74, 1.22)):
        _define_visual_cube(
            stage, bp, f"vis_spill_rib_{idx}", (0.055, 0.065, 0.22), (0.11, gy, 0.44), "graphite"
        )
    for idx, ry in enumerate((-1.05, -0.35, 0.35, 1.05)):
        _define_visual_cube(
            stage, bp, f"vis_back_rib_{idx}", (0.075, 0.09, 0.72), (-0.015, ry, -0.05), "graphite"
        )
    for tag, sign in (("l", 1.0), ("r", -1.0)):
        _define_visual_cube(
            stage, bp, f"vis_side_stripe_{tag}", (0.94, 0.018, 0.11), (0.74, sign * 1.408, -0.23), "dark_yellow"
        )
        _define_visual_side_shroud(
            stage, bp, f"vis_cheek_shroud_{tag}", sign * 1.35, 0.10, "bucket_steel"
        )

    # 2) Boom: chrome hinge pins, properly connected lift cylinders, Z-bar bellcrank rocker & tilt link.
    bmp = boom.GetPath()
    lift_pitch = math.radians(-11.0)
    lift_quat = (math.cos(0.5 * lift_pitch), 0.0, math.sin(0.5 * lift_pitch), 0.0)
    for tag, sign in (("l", 1.0), ("r", -1.0)):
        _define_visual_cylinder(stage, bmp, f"vis_boom_root_pin_{tag}", 0.11, 0.41, (0.06, sign * 0.68, 0.0), "chrome", axis="Y")
        _define_visual_cylinder(stage, bmp, f"vis_boom_tip_pin_{tag}", 0.10, 0.39, (2.75, sign * 0.68, 0.0), "chrome", axis="Y")
        _define_visual_cube(stage, bmp, f"vis_boom_hyd_rail_{tag}", (2.15, 0.055, 0.045), (1.42, sign * 0.68, 0.175), "hydraulic_body")
        # Under-boom lift hydraulic cylinder barrel + chrome piston rod anchored into a forged clevis lug.
        _define_visual_cylinder(
            stage, bmp, f"vis_lift_barrel_{tag}", 0.078, 0.88, (0.58, sign * 0.56, -0.29), "hydraulic_body", axis="X", rot_wxyz=lift_quat
        )
        _define_visual_cylinder(
            stage, bmp, f"vis_lift_rod_{tag}", 0.044, 0.54, (1.18, sign * 0.56, -0.17), "chrome", axis="X", rot_wxyz=lift_quat
        )
        _define_visual_cube(
            stage, bmp, f"vis_lift_clevis_{tag}", (0.24, 0.22, 0.22), (1.46, sign * 0.62, -0.14), "graphite"
        )
    # Compact Z-bar bellcrank tower + horizontal tilt cylinder & push-link into the bucket hinge.
    _define_visual_cube(stage, bmp, "vis_zbar_rocker", (0.24, 0.34, 0.44), (1.30, 0.0, 0.22), "graphite")
    _define_visual_cylinder(stage, bmp, "vis_zbar_pin", 0.075, 0.40, (1.30, 0.0, 0.36), "chrome", axis="Y")
    _define_visual_cylinder(stage, bmp, "vis_tilt_barrel", 0.082, 0.92, (0.68, 0.0, 0.34), "hydraulic_body", axis="X")
    _define_visual_cylinder(stage, bmp, "vis_tilt_rod", 0.046, 0.44, (1.16, 0.0, 0.34), "chrome", axis="X")
    _define_visual_cube(stage, bmp, "vis_zbar_pushlink", (1.32, 0.16, 0.11), (1.98, 0.0, 0.34), "graphite")
    _define_visual_cylinder(stage, bmp, "vis_zbar_bucket_pin", 0.06, 0.26, (2.62, 0.0, 0.34), "chrome", axis="Y")

    # 3) Front chassis: steel tower cheek plates, cross-brace, front bumper, lamp pods, steer cylinders.
    fp = front.GetPath()
    _define_visual_cube(stage, fp, "vis_tower_crossbrace", (0.36, 1.24, 0.28), (2.42, 0.0, 1.12), "dark_yellow")
    _define_visual_cube(stage, fp, "vis_front_bumper", (0.12, 2.38, 0.22), (3.02, 0.0, 0.24), "graphite")
    for tag, sign in (("l", 1.0), ("r", -1.0)):
        _define_visual_cube(stage, fp, f"vis_tower_cheek_{tag}", (0.56, 0.04, 0.78), (2.42, sign * 0.89, 1.18), "graphite")
        _define_visual_cube(stage, fp, f"vis_headlamp_pod_{tag}", (0.06, 0.36, 0.22), (2.985, sign * 0.72, 0.72), "graphite")
        _define_visual_cylinder(stage, fp, f"vis_steer_cyl_{tag}", 0.065, 0.80, (0.56, sign * 0.92, 0.36), "hydraulic_body", axis="X")
        _define_visual_cylinder(stage, fp, f"vis_steer_rod_{tag}", 0.035, 0.38, (0.10, sign * 0.92, 0.36), "chrome", axis="X")
    for idx, lx in enumerate((0.46, 0.63, 0.80, 0.97)):
        _define_visual_cube(stage, fp, f"vis_hood_louver_{idx}", (0.07, 1.48, 0.025), (lx, 0.0, 1.38), "black")

    # 4) Rear chassis & modern ROPS cab: counterweight bumper, engine louvers, roof visor, LEDs, wing mirrors.
    rp = base.GetPath()
    _define_visual_cube(stage, rp, "vis_rear_bumper", (0.18, 2.34, 0.28), (-3.00, 0.0, 0.22), "graphite")
    _define_visual_cube(stage, rp, "vis_engine_top_grille", (0.68, 1.54, 0.03), (-2.42, 0.0, 1.515), "graphite")
    _define_visual_cylinder(stage, rp, "vis_exhaust_shield", 0.095, 0.46, (-2.25, -0.76, 1.56), "chrome", axis="Z")
    for side_tag, sign in (("l", 1.0), ("r", -1.0)):
        for idx, lz in enumerate((1.01, 1.12, 1.23, 1.34)):
            _define_visual_cube(
                stage, rp, f"vis_eng_louver_{side_tag}_{idx}", (0.74, 0.025, 0.05), (-2.42, sign * 1.068, lz), "graphite"
            )
    # Cab boarding handrail on left side.
    _define_visual_cylinder(stage, rp, "vis_handrail_front", 0.022, 0.95, (-0.48, 1.32, 0.96), "graphite", axis="Z")
    _define_visual_cylinder(stage, rp, "vis_handrail_rear", 0.022, 0.95, (-0.96, 1.32, 0.96), "graphite", axis="Z")
    _define_visual_cube(stage, rp, "vis_handrail_top", (0.52, 0.04, 0.04), (-0.72, 1.32, 1.42), "graphite")

    # Cab roof visor, 4 front LED floodlights, 2 rear worklights, beacon base, wing mirrors.
    _define_visual_cube(stage, rp, "vis_cab_visor", (0.18, 1.98, 0.11), (0.12, 0.0, 2.755), "graphite")
    _define_visual_cylinder(stage, rp, "vis_beacon_base", 0.135, 0.07, (-1.38, 0.0, 2.885), "graphite", axis="Z")
    for idx, ly in enumerate((-0.72, -0.34, 0.34, 0.72)):
        _define_visual_cube(stage, rp, f"vis_roof_led_pod_{idx}", (0.09, 0.22, 0.10), (0.18, ly, 2.755), "graphite")
        _define_visual_cube(stage, rp, f"vis_roof_led_lens_{idx}", (0.02, 0.18, 0.075), (0.23, ly, 2.755), "lamp_white")
    for idx, ly in enumerate((-0.62, 0.62)):
        _define_visual_cube(stage, rp, f"vis_rear_led_pod_{idx}", (0.09, 0.20, 0.09), (-1.91, ly, 2.76), "graphite")
        _define_visual_cube(stage, rp, f"vis_rear_led_lens_{idx}", (0.02, 0.16, 0.065), (-1.96, ly, 2.76), "lamp_white")
    for tag, sign in (("l", 1.0), ("r", -1.0)):
        _define_visual_cube(stage, rp, f"vis_mirror_arm_{tag}", (0.035, 0.24, 0.035), (0.01, sign * 1.01, 2.28), "graphite")
        _define_visual_cube(stage, rp, f"vis_mirror_body_{tag}", (0.055, 0.11, 0.34), (0.02, sign * 1.13, 2.24), "graphite")
        _define_visual_cube(stage, rp, f"vis_mirror_glass_{tag}", (0.015, 0.09, 0.30), (-0.01, sign * 1.13, 2.24), "chrome")
    # Steering wheel & column visible inside tinted cab.
    _define_visual_cylinder(stage, rp, "vis_steer_col", 0.04, 0.42, (-0.42, 0.0, 1.76), "graphite", axis="Z")
    _define_visual_cylinder(stage, rp, "vis_steer_wheel", 0.19, 0.04, (-0.46, 0.0, 1.98), "black", axis="Z")

    # 5) All 4 earthmover wheels: dark rim lip, planetary hub cap, and 8 chrome lug bolts.
    wheel_paths = (
        "/wheel_loader/Geometry/base_link/front_chassis_link/front_left_wheel_link",
        "/wheel_loader/Geometry/base_link/front_chassis_link/front_right_wheel_link",
        "/wheel_loader/Geometry/base_link/rear_left_wheel_link",
        "/wheel_loader/Geometry/base_link/rear_right_wheel_link",
    )
    for wpath in wheel_paths:
        wprim = stage.GetPrimAtPath(wpath)
        if not wprim.IsValid():
            continue
        wp = wprim.GetPath()
        _define_visual_cylinder(stage, wp, "vis_rim_ring", 0.425, 0.312, (0.0, 0.0, 0.0), "graphite", axis="Y")
        _define_visual_cylinder(stage, wp, "vis_planetary_hub", 0.175, 0.385, (0.0, 0.0, 0.0), "graphite", axis="Y")
        outer_sign = 1.0 if "left" in wpath else -1.0
        for bolt_idx in range(8):
            angle = bolt_idx * (2.0 * math.pi / 8.0)
            bx = 0.265 * math.cos(angle)
            bz = 0.265 * math.sin(angle)
            _define_visual_cylinder(
                stage,
                wp,
                f"vis_lug_{bolt_idx}",
                0.025,
                0.028,
                (bx, outer_sign * 0.168, bz),
                "chrome",
                axis="Y",
            )


def _patch_loader_usd(
    loader_usda: Path,
    wedge_mesh: ConvexMeshData,
) -> None:
    _patch_materials_usda(loader_usda.parent / "payloads" / "materials.usda", _LOADER_PBR_MATERIALS)
    stage = Usd.Stage.Open(str(loader_usda))
    if stage is None:
        raise ValueError(f"Failed to open loader USD stage: {loader_usda}")
    buckets = [prim for prim in stage.Traverse() if prim.GetName() == "bucket_link"]
    if len(buckets) != 1:
        raise ValueError("Expected exactly one bucket_link prim in loader USD.")
    bucket = buckets[0]

    for required_name in ("box_10", "box_11", "box_12", "box_16"):
        prim = stage.GetPrimAtPath(bucket.GetPath().AppendChild(required_name))
        if not prim.IsValid() or not prim.HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError(
                f"Baseline bucket is missing expected collision prim {required_name}."
            )

    # Deactivate blunt plate, 6 cm front toe rib, and 6 cm inner floor step lip
    # (both visual and collision prims).
    for legacy_name in ("box_7", "box_8", "box_9", "box_11", "box_12", "box_16"):
        prim = stage.GetPrimAtPath(bucket.GetPath().AppendChild(legacy_name))
        if prim.IsValid():
            prim.SetActive(False)

    _define_usd_mesh(
        stage,
        bucket.GetPath().AppendChild("thin_cutting_wedge"),
        wedge_mesh,
        collision=True,
        material_path="/wheel_loader/Materials/wear_steel",
    )
    _apply_loader_visual_details(stage)
    stage.GetRootLayer().Save()


def _patch_granule_usd(
    granule_usda: Path,
    visual_mesh: ConvexMeshData,
    collision_mesh: ConvexMeshData,
) -> None:
    _patch_materials_usda(granule_usda.parent / "payloads" / "materials.usda", _GRANULE_PBR_MATERIALS)
    stage = Usd.Stage.Open(str(granule_usda))
    if stage is None:
        raise ValueError(f"Failed to open granule USD stage: {granule_usda}")
    links = [prim for prim in stage.Traverse() if prim.GetName() == "payload_granule"]
    if len(links) != 1:
        raise ValueError("Expected exactly one payload_granule prim in granule USD.")
    link = links[0]

    for legacy_name in ("box", "box_1"):
        prim = stage.GetPrimAtPath(link.GetPath().AppendChild(legacy_name))
        if not prim.IsValid():
            raise ValueError(f"Baseline granule is missing expected prim {legacy_name}.")
        prim.SetActive(False)

    _define_usd_mesh(
        stage,
        link.GetPath().AppendChild("chamfered_visual"),
        visual_mesh,
        collision=False,
        material_path="/payload_granule_rounded_collision/Materials/dry_earth",
    )
    _define_usd_mesh(
        stage,
        link.GetPath().AppendChild("chamfered_collision"),
        collision_mesh,
        collision=True,
        purpose="guide",
    )

    ixx, iyy, izz = collision_mesh.diagonal_inertia(v6_paths.GRANULE_MASS_KG)
    mass_api = UsdPhysics.MassAPI.Apply(link)
    mass_api.CreateMassAttr(v6_paths.GRANULE_MASS_KG)
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(ixx, iyy, izz))
    if link.HasAttribute("newton:inertia"):
        link.GetAttribute("newton:inertia").Set([ixx, iyy, izz, 0.0, 0.0, 0.0])

    stage.GetRootLayer().Save()


def audit_two_scoop_assets(loader_usd: Path, granule_usd: Path) -> dict:
    """Audit composed V6 loader and chamfered granule USDs on CPU."""
    bucket_audit = audit_bucket_geometry(loader_usd, v6_paths.BUCKET_WIDTH_M)
    collision_paths = {row["path"] for row in bucket_audit["bucket_collisions"]}
    has_thin_wedge = any(path.endswith("/thin_cutting_wedge") for path in collision_paths)
    legacy_obstructors = sorted(
        path
        for path in collision_paths
        if path.endswith(("/box_11", "/box_12", "/box_16"))
    )

    # Check exact lip coordinates on the composed thin_cutting_wedge mesh.
    loader_stage = Usd.Stage.Open(str(loader_usd.resolve()))
    bucket = next(p for p in loader_stage.Traverse() if p.GetName() == "bucket_link")
    wedge_prim = loader_stage.GetPrimAtPath(bucket.GetPath().AppendChild("thin_cutting_wedge"))
    wedge_points = list(UsdGeom.Mesh(wedge_prim).GetPointsAttr().Get())
    # Canonical V5 front lower cutting-lip coordinates (must stay calibrated).
    expected_lip_x = 1.86 + 0.40 * math.cos(0.55) + 0.04 * math.sin(0.55)
    expected_lip_z = -0.23 + 0.40 * math.sin(0.55) - 0.04 * math.cos(0.55)
    lip_error = min(
        math.hypot(float(pt[0]) - expected_lip_x, float(pt[2]) - expected_lip_z)
        for pt in wedge_points
    )
    wedge_approx = UsdPhysics.MeshCollisionAPI(wedge_prim).GetApproximationAttr().Get()

    # Audit chamfered granule USD.
    granule_stage = Usd.Stage.Open(str(granule_usd.resolve()))
    granule_colliders = []
    for prim in granule_stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        granule_colliders.append(prim)

    granule_ok = (
        len(granule_colliders) == 1
        and granule_colliders[0].GetName() == "chamfered_collision"
        and granule_colliders[0].IsA(UsdGeom.Mesh)
        and granule_colliders[0].HasAPI(UsdPhysics.MeshCollisionAPI)
        and UsdPhysics.MeshCollisionAPI(granule_colliders[0]).GetApproximationAttr().Get()
        == "convexHull"
    )
    granule_points = (
        list(UsdGeom.Mesh(granule_colliders[0]).GetPointsAttr().Get())
        if granule_ok
        else []
    )
    granule_low = [min(float(pt[i]) for pt in granule_points) for i in range(3)] if granule_points else []
    granule_high = [max(float(pt[i]) for pt in granule_points) for i in range(3)] if granule_points else []
    granule_extents = [hi - lo for lo, hi in zip(granule_low, granule_high)] if granule_points else []
    granule_size_ok = (
        len(granule_extents) == 3
        and all(abs(val - 2.0 * v6_paths.GRANULE_COLLISION_HALF_EXTENT_M) < 1e-5 for val in granule_extents)
    )
    granule_vertices_ok = len(granule_points) == 24

    passed = (
        bucket_audit["passed"]
        and has_thin_wedge
        and wedge_approx == "convexHull"
        and not legacy_obstructors
        and lip_error < 1e-5
        and granule_ok
        and granule_size_ok
        and granule_vertices_ok
    )
    return {
        "schema": "wheel_loader_two_scoop_v6_asset_audit_v1",
        "passed": passed,
        "bucket_audit": bucket_audit,
        "has_thin_cutting_wedge": has_thin_wedge,
        "wedge_approximation": wedge_approx,
        "legacy_obstructor_colliders": legacy_obstructors,
        "cutting_lip_calibration_error_m": lip_error,
        "granule_collider_name": granule_colliders[0].GetName() if granule_colliders else None,
        "granule_collider_count": len(granule_colliders),
        "granule_vertex_count": len(granule_points),
        "granule_extent_xyz_m": granule_extents,
        "granule_bevel_clears_wedge_tip": (
            v6_paths.GRANULE_COLLISION_CHAMFER_M > v6_paths.WEDGE_TIP_THICKNESS_M
        ),
    }


def build(*, force: bool = False) -> dict:
    baseline_loader_dir = v5_paths.require_granular_loader_asset().parent
    baseline_granule_dir = v5_paths.require_granule_asset().parent
    meshes = _generate_source_meshes_and_urdfs()

    v6_paths.GENERATED_ROOT.mkdir(parents=True, exist_ok=True)
    target = v6_paths.GENERATED_ROOT / v6_paths.asset_digest()
    if target.is_dir():
        if not force and v6_paths.two_scoop_manifest_path().is_file():
            audit_result = audit_two_scoop_assets(
                v6_paths.two_scoop_loader_usd_path(),
                v6_paths.two_scoop_granule_usd_path(),
            )
            if not audit_result["passed"]:
                raise ValueError("Existing V6 two-scoop asset failed geometry audit.")
            return json.loads(v6_paths.two_scoop_manifest_path().read_text(encoding="utf-8"))
        shutil.rmtree(target)

    with TemporaryDirectory(dir=v6_paths.GENERATED_ROOT, prefix=".two-scoop-v6-") as temp:
        staged = Path(temp) / target.name
        loader_dir = staged / "loader" / "wheel_loader_two_scoop"
        granule_dir = staged / "payload" / "payload_granule_chamfered"
        shutil.copytree(baseline_loader_dir, loader_dir)
        shutil.copytree(baseline_granule_dir, granule_dir)

        loader_usda = loader_dir / "wheel_loader_two_scoop.usda"
        (loader_dir / "wheel_loader_granular.usda").rename(loader_usda)
        granule_usda = granule_dir / "payload_granule_chamfered.usda"
        (granule_dir / "payload_granule_rounded_collision.usda").rename(granule_usda)

        _patch_loader_usd(loader_usda, meshes["wedge_mesh"])
        _patch_granule_usd(
            granule_usda,
            meshes["granule_visual"],
            meshes["granule_collision"],
        )

        audit_result = audit_two_scoop_assets(loader_usda, granule_usda)
        if not audit_result["passed"]:
            raise RuntimeError(
                f"Generated V6 assets failed geometry audit:\n{json.dumps(audit_result, indent=2)}"
            )

        manifest = {
            "schema": "wheel_loader_two_scoop_v6_manifest_v1",
            "digest": target.name,
            "baseline_v5_digest": v5_paths.asset_digest(),
            "modeling": v6_paths.modeling_spec(),
            "xacro_urdf_generated": meshes["xacro_generated"],
            "files": {
                "loader_usd": str(loader_usda.relative_to(staged)),
                "granule_usd": str(granule_usda.relative_to(staged)),
                "loader_usd_sha256": _sha256_file(loader_usda),
                "granule_usd_sha256": _sha256_file(granule_usda),
                "thin_wedge_obj_sha256": _sha256_file(v6_paths.THIN_WEDGE_MESH_OBJ),
                "granule_collision_obj_sha256": _sha256_file(v6_paths.GRANULE_COLLISION_MESH_OBJ),
            },
            "audit_summary": {
                "passed": audit_result["passed"],
                "actual_floor_width_m": audit_result["bucket_audit"]["actual_floor_width_m"],
                "has_thin_cutting_wedge": audit_result["has_thin_cutting_wedge"],
                "legacy_obstructor_colliders": audit_result["legacy_obstructor_colliders"],
                "cutting_lip_calibration_error_m": audit_result["cutting_lip_calibration_error_m"],
                "granule_collider_name": audit_result["granule_collider_name"],
                "granule_vertex_count": audit_result["granule_vertex_count"],
                "granule_extent_xyz_m": audit_result["granule_extent_xyz_m"],
                "granule_bevel_clears_wedge_tip": audit_result["granule_bevel_clears_wedge_tip"],
            },
        }
        (staged / "two_scoop_asset_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        staged.rename(target)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Rebuild even if digest exists.")
    args = parser.parse_args()
    manifest = build(force=args.force)
    print(json.dumps({"digest": manifest["digest"], **manifest["audit_summary"]}, indent=2))


if __name__ == "__main__":
    main()
