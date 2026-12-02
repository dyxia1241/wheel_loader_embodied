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

from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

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


def _patch_loader_usd(
    loader_usda: Path,
    wedge_mesh: ConvexMeshData,
) -> None:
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
    stage.GetRootLayer().Save()


def _patch_granule_usd(
    granule_usda: Path,
    visual_mesh: ConvexMeshData,
    collision_mesh: ConvexMeshData,
) -> None:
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
